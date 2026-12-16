"""Compose upstream defaults and reject accidental changes to the shared OPD algorithm."""

import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict

ROOT = Path(__file__).resolve().parents[2]
VERL_COMMIT = "7aed6b230776f963fa09509c10d9c3a767d1102c"
VERL_PATCH_SHA256 = "03fb13fcf1e30d7dcfa758a7291b8ac39772f5acc14f048fb16857c1f7f6ce1a"
INVARIANTS = {
    "distillation.enabled": True,
    "distillation.distillation_loss.loss_mode": "k1",
    "distillation.distillation_loss.use_policy_gradient": True,
    "distillation.distillation_loss.policy_loss_mode": "vanilla",
    "distillation.distillation_loss.use_task_rewards": False,
    "distillation.distillation_loss.topk": None,
    "distillation.distillation_loss.distillation_loss_coef": 1.0,
    "distillation.distillation_loss.loss_max_clamp": None,
    "distillation.distillation_loss.log_prob_min_clamp": None,
    "distillation.distillation_loss.clip_ratio": 0.2,
    "distillation.distillation_loss.clip_ratio_low": 0.2,
    "distillation.distillation_loss.clip_ratio_high": 0.2,
    "algorithm.adv_estimator": "grpo",
    "algorithm.use_kl_in_reward": False,
    "algorithm.rollout_correction.bypass_mode": False,
    "algorithm.rollout_correction.rollout_is": None,
    "algorithm.rollout_correction.rollout_rs": None,
    "actor_rollout_ref.actor.use_kl_loss": False,
    "actor_rollout_ref.actor.entropy_coeff": 0.0,
    "actor_rollout_ref.actor.ppo_epochs": 1,
    "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
    "actor_rollout_ref.rollout.n": 1,
    "actor_rollout_ref.rollout.temperature": 1.0,
    "actor_rollout_ref.rollout.top_p": 1.0,
    "actor_rollout_ref.rollout.top_k": -1,
    "actor_rollout_ref.rollout.do_sample": True,
    "actor_rollout_ref.rollout.multi_turn.enable": False,
    "reward.reward_model.enable": False,
    "reward.custom_reward_function.name": "zero_reward",
}


def upstream_config_dir() -> Path:
    """Use installed config resources, or the pinned source checkout for CPU-only checks."""
    try:
        dist = importlib.metadata.distribution("verl")
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        if direct.get("dir_info", {}).get("editable"):
            return Path(unquote(urlparse(direct["url"]).path)) / "verl/trainer/config"
        return Path(dist.locate_file("verl/trainer/config"))
    except importlib.metadata.PackageNotFoundError:
        return Path(os.environ.get("VERL_SOURCE", ROOT / ".deps/verl")) / "verl/trainer/config"


def load_config(
    *, model="qwen3_06b_4b", runtime="chpc_a100", paths=None, experiment=None, evaluation=None, overrides=()
) -> DictConfig:
    if not OmegaConf.has_resolver("opd_sum"):
        OmegaConf.register_new_resolver("opd_sum", lambda *args: sum(int(arg) for arg in args))
    with initialize_config_dir(config_dir=str(upstream_config_dir().resolve()), version_base=None):
        cfg = compose(config_name="ppo_trainer")
    # Introduce wrapper metadata, then enforce upstream key names while merging all layers.
    with open_dict(cfg):
        cfg.opd = OmegaConf.load(ROOT / "configs/opd_base.yaml").opd
        cfg.paths = OmegaConf.load(paths or ROOT / "configs/paths.yaml").paths
    # This native RolloutConfig field defaults to True but is absent from the
    # pinned YAML schema. Expose only that known field, keeping typo checks strict.
    for key in ("actor_rollout_ref.rollout", "distillation.teacher_models.teacher_model.inference"):
        inference = OmegaConf.select(cfg, key)
        with open_dict(inference):
            inference.setdefault("enable_sleep_mode", True)
    # FSDPEngineConfig supports this field, but the pinned YAML omits it.
    engine = cfg.actor_rollout_ref.actor.fsdp_config
    with open_dict(engine):
        engine.setdefault("mixed_precision", None)
    OmegaConf.set_struct(cfg, True)
    # Upstream extension dictionaries intentionally allow arbitrary backend/model options.
    for key in (
        "actor_rollout_ref.model.override_config",
        "actor_rollout_ref.rollout.engine_kwargs",
        "distillation.teacher_models.teacher_model.inference.engine_kwargs",
        "data.apply_chat_template_kwargs",
        "ray_kwargs.ray_init",
    ):
        OmegaConf.set_struct(OmegaConf.select(cfg, key), False)
    for file in (
        ROOT / "configs/opd_base.yaml",
        ROOT / f"configs/model/{model}.yaml",
        ROOT / f"configs/runtime/{runtime}.yaml",
    ):
        cfg = OmegaConf.merge(cfg, OmegaConf.load(file))
    if experiment:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(experiment))
    if evaluation:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(ROOT / f"configs/evaluation/{evaluation}.yaml"))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    cfg.opd.package_dir = str(Path(__file__).parent)
    for role in ("student", "teacher"):
        key = f"{role}_model"
        env_value = os.environ.get(f"OPD_{role.upper()}_MODEL")
        if env_value and OmegaConf.is_missing(cfg.paths, key):
            cfg.paths[key] = env_value
    # Asset manifest is read-only; HF snapshots already exist outside the code repository.
    manifest_path = Path(cfg.paths.asset_manifest)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for role in ("student", "teacher"):
            key = f"{role}_model"
            if OmegaConf.is_missing(cfg.paths, key):
                cfg.paths[key] = manifest[role]["path"]
    return cfg


def validate_config(cfg: DictConfig, *, check_assets=False) -> None:
    if cfg.opd.launcher not in ("slurm", "local"):
        raise ValueError("opd.launcher must be slurm or local")
    resources = cfg.opd.resources
    if resources.device_profile not in ("native", "v100_32gb"):
        raise ValueError("Unknown resources.device_profile")
    if resources.device_profile == "v100_32gb":
        from .v100_runtime import validate_v100_config

        validate_v100_config(cfg)
    if resources.gpu_layout not in ("separate", "shared"):
        raise ValueError("gpu_layout must be separate or shared")
    minimum = resources.min_gpu_memory_gib
    if (isinstance(minimum, bool) or not isinstance(minimum, (int, float))
            or not math.isfinite(minimum) or minimum < 0):
        raise ValueError("min_gpu_memory_gib must be finite and nonnegative")
    if resources.gpu_layout == "shared":
        validate_shared_gpu(cfg)
    replay = cfg.opd.replay
    if replay.enabled:
        actor = cfg.actor_rollout_ref.actor
        if replay.loss_type not in ("sft", "forward_kl"):
            raise ValueError("Replay loss_type must be sft or forward_kl")
        if replay.loss_type == "forward_kl":
            if resources.device_profile != "native" or actor.fsdp_config.dtype != "bfloat16":
                raise ValueError("General KL initially supports the native BF16 profiles, not V100 FP16")
            if actor.ppo_micro_batch_size_per_gpu != 1:
                raise ValueError("General KL initially requires microbatch size 1")
            if actor.use_torch_compile or actor.fsdp_config.use_torch_compile:
                raise ValueError("General KL requires eager actor execution")
            if cfg.actor_rollout_ref.model.get("use_liger", False):
                raise ValueError("General KL requires unfused full-vocabulary logits")
            if not isinstance(replay.reference_model, str) or not replay.reference_model:
                raise ValueError("General KL requires an explicit frozen original reference_model")
            if type(replay.kl_chunk_size) is not int or replay.kl_chunk_size < 1:
                raise ValueError("General KL kl_chunk_size must be a positive integer")
            if check_assets and not Path(replay.reference_model).is_dir():
                raise ValueError("General KL reference_model must be an existing local model directory")
        if (actor.strategy != "fsdp" or cfg.trainer.n_gpus_per_node != 1
                or actor.use_dynamic_bsz or cfg.actor_rollout_ref.model.use_remove_padding
                or actor.ulysses_sequence_parallel_size != 1):
            raise ValueError("Replay supports single-actor-GPU FSDP, padded SDPA, fixed microbatches only")
        if cfg.trainer.resume_mode != "disable":
            required = {"model", "optimizer", "extra"}
            checkpoint = actor.checkpoint
            if (replay.loss_type != "forward_kl"
                    or not required.issubset(checkpoint.save_contents)
                    or not required.issubset(checkpoint.load_contents)):
                raise ValueError("Replay resume requires General KL and full native checkpoint states")
            if cfg.trainer.resume_mode not in ("auto", "resume_path"):
                raise ValueError("Unsupported General KL resume_mode")
            if cfg.trainer.resume_mode == "resume_path" and not cfg.trainer.resume_from_path:
                raise ValueError("resume_path requires trainer.resume_from_path")
            if cfg.trainer.del_local_ckpt_after_load or checkpoint.get("async_save", False):
                raise ValueError("General KL resume requires synchronous, retained local checkpoints")
            if cfg.trainer.max_actor_ckpt_to_keep != 1:
                raise ValueError("General KL resume currently retains exactly one complete checkpoint")
            if type(cfg.trainer.save_freq) is not int or cfg.trainer.save_freq < 1:
                raise ValueError("General KL resume requires a positive checkpoint interval")
        if cfg.data.max_response_length != 2048:
            raise ValueError("General replay starts from Vanilla OPD with response length 2048")
        if cfg.actor_rollout_ref.model.get("use_fused_kernels", False):
            raise ValueError("Replay currently requires unfused logits")
        if (isinstance(replay.coefficient, bool) or not isinstance(replay.coefficient, (int, float))
                or not math.isfinite(replay.coefficient) or replay.coefficient < 0):
            raise ValueError("Replay coefficient must be finite and nonnegative")
        for key in ("batch_size", "max_length"):
            if type(replay[key]) is not int or replay[key] < 1:
                raise ValueError(f"Replay {key} must be a positive integer")
        if type(replay.seed) is not int:
            raise ValueError("Replay seed must be an integer")
        if type(actor.ppo_micro_batch_size_per_gpu) is not int or actor.ppo_micro_batch_size_per_gpu < 1:
            raise ValueError("Replay requires a positive per-GPU actor microbatch size")
        if replay.batch_size % actor.ppo_micro_batch_size_per_gpu:
            raise ValueError("Replay batch_size must be divisible by the actor microbatch size")
        if replay.max_length > cfg.actor_rollout_ref.rollout.max_model_len:
            raise ValueError("Replay max_length exceeds student context")
        if not isinstance(replay.file, str) or not replay.file:
            raise ValueError("Replay requires a fixed JSONL file")
        for key in ("file_sha256", "tokenizer_sha256"):
            if not isinstance(replay[key], str) or not re.fullmatch(r"[0-9a-f]{64}", replay[key]):
                raise ValueError(f"Replay requires {key}")
        if check_assets:
            from .replay import load_replay

            load_replay(replay.file, expected_sha256=replay.file_sha256, max_length=replay.max_length)
    for key, expected in INVARIANTS.items():
        value = OmegaConf.select(cfg, key)
        if value != expected:
            raise ValueError(f"OPD invariant {key} must be {expected!r}; got {value!r}")
    if cfg.reward.custom_reward_function.path != str(Path(__file__).parent / "rewards.py"):
        raise ValueError("Pure OPD requires the neutral reward-loop function")
    if list(cfg.distillation.teacher_models) != ["teacher_model"]:
        raise ValueError("Base OPD supports one frozen teacher; multi-teacher needs a separate recipe")
    # One update of a fresh rollout batch: no repeated PPO epochs or minibatch policy drift.
    if cfg.actor_rollout_ref.actor.ppo_mini_batch_size != cfg.data.train_batch_size:
        raise ValueError("ppo_mini_batch_size must equal train_batch_size for fresh-rollout OPD")
    for key in ("data.max_prompt_length", "data.max_response_length", "data.train_batch_size"):
        value = OmegaConf.select(cfg, key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    # Keep generation and response tensors on the same budget for both OPD recipes.
    if cfg.actor_rollout_ref.rollout.response_length != cfg.data.max_response_length:
        raise ValueError("rollout.response_length must equal data.max_response_length; set the latter")
    teacher = cfg.distillation.teacher_models.teacher_model
    for section in (cfg.trainer, cfg.distillation):
        if section.nnodes != 1 or section.n_gpus_per_node < 1:
            raise ValueError("Launcher supports one node and separate positive GPU pools")
    for inference, pool in (
        (cfg.actor_rollout_ref.rollout, cfg.trainer),
        (teacher.inference, cfg.distillation),
    ):
        if inference.name not in ("vllm", "sglang"):
            raise ValueError("Native teacher scoring requires a supported inference backend")
        tp = inference.tensor_model_parallel_size
        if tp < 1 or pool.n_gpus_per_node % tp:
            raise ValueError("Tensor parallel size must divide the GPU pool")
        # Prefix-only: this checks context capacity, not whether generation actually stops at L.
        # Trace the resolved rollout.response_length, then verify stopping with an actual rollout.
        # Length is already configurable; this experiment should not require relaxing baseline INVARIANTS.
        required = cfg.data.max_prompt_length + cfg.data.max_response_length + 1
        if inference.max_model_len is None or inference.max_model_len < required:
            raise ValueError(f"Student and teacher max_model_len must be at least {required}")
    output = Path(cfg.trainer.default_local_dir).expanduser().resolve()
    if output.is_relative_to(ROOT.resolve()):
        raise ValueError("Training outputs/checkpoints must live outside the code repository")
    if output in (Path(cfg.paths.asset_root).resolve(), Path(cfg.paths.output_root).resolve()):
        raise ValueError("Use a dedicated run directory inside output_root")
    if check_assets:
        models = [cfg.actor_rollout_ref.model.path, teacher.model_path]
        files = list(cfg.data.train_files) + list(cfg.data.val_files)
        for path in models + files:
            if not Path(path).exists():
                raise ValueError(f"Asset does not exist locally: {path}")
        for path in files:
            if Path(path).suffix not in (".jsonl", ".json", ".parquet"):
                raise ValueError(f"Native dataset requires JSON/JSONL/parquet: {path}")
        for model in models:
            if output.is_relative_to(Path(model).resolve()):
                raise ValueError("Output directory may not be inside a model snapshot")

    evaluation = cfg.opd.evaluation
    if evaluation.enabled:
        spec = json.loads((ROOT / "environment/gsm8k_validation.lock.json").read_text())
        for key in ("samples", "response_length", "concurrency"):
            value = evaluation[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"opd.evaluation.{key} must be a positive integer")
        if evaluation.samples > 256 or evaluation.file_sha256 != spec["file_sha256"]:
            raise ValueError("Evaluation must use the frozen GSM8K validation protocol")
        if len(cfg.data.val_files) != 1:
            raise ValueError("GSM8K evaluation requires one frozen validation file")
        if not cfg.trainer.val_before_train or cfg.trainer.test_freq < 1:
            raise ValueError("Enable initial and periodic validation for the accuracy baseline")
        if not cfg.trainer.validation_data_dir:
            raise ValueError("Evaluation requires a validation output directory")
        if cfg.actor_rollout_ref.rollout.name != "vllm":
            raise ValueError("The full-answer evaluation recipe currently supports vLLM only")
        required = cfg.data.max_prompt_length + evaluation.response_length + 1
        if cfg.actor_rollout_ref.rollout.max_model_len < required:
            raise ValueError(f"Student context must be at least {required} for full-answer evaluation")
        if check_assets:
            from .evaluation import load_validation, question_id

            rows = load_validation(cfg.data.val_files[0], expected_sha256=spec["file_sha256"])
            held_out = {question_id(row["question"]) for row in rows}
            for file in cfg.data.train_files:
                if Path(file).suffix != ".parquet":
                    raise ValueError("GSM8K evaluation requires the prepared OT3 Parquet train split")
                import pyarrow.parquet as pq

                training = pq.read_table(file, columns=["prompt"]).to_pylist()
                if any(question_id(message["content"]) in held_out
                       for row in training for message in row["prompt"] if message["role"] == "user"):
                    raise ValueError("OT3 training contains a GSM8K validation question")


def validate_shared_gpu(cfg: DictConfig) -> None:
    """Reject unsupported colocation without relaxing any OPD invariants."""
    actor = cfg.actor_rollout_ref.actor
    rollout = cfg.actor_rollout_ref.rollout
    teacher = cfg.distillation.teacher_models.teacher_model
    if (not cfg.opd.replay.enabled or actor.strategy != "fsdp"
            or cfg.trainer.nnodes != 1 or cfg.trainer.n_gpus_per_node != 1
            or cfg.distillation.nnodes != 1 or cfg.distillation.n_gpus_per_node != 1
            or len(cfg.distillation.teacher_models) != 1 or teacher.num_replicas != 1):
        raise ValueError("Shared GPU requires a Replay auxiliary recipe, one FSDP actor and one teacher")
    if not actor.fsdp_config.param_offload or not actor.fsdp_config.optimizer_offload:
        raise ValueError("Shared GPU requires explicit actor parameter and optimizer CPU offload")
    if rollout.checkpoint_engine.backend != "naive":
        raise ValueError("Shared GPU requires native naive weight synchronization")
    budgets = []
    for inference in (rollout, teacher.inference):
        if (inference.name != "vllm" or inference.get("mode", "async") != "async"
                or inference.tensor_model_parallel_size != 1 or inference.data_parallel_size != 1
                or inference.get("pipeline_model_parallel_size", 1) != 1 or not inference.enable_sleep_mode
                or not inference.free_cache_engine or not inference.enforce_eager
                or inference.get("disaggregation", {}).get("enabled", False)):
            raise ValueError("Shared GPU requires eager single-rank vLLM with sleep and free_cache_engine")
        value = inference.gpu_memory_utilization
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value < 1):
            raise ValueError("Shared GPU requires explicit finite vLLM memory budgets")
        budgets.append(value)
    if sum(budgets) > 0.8:
        raise ValueError("Shared GPU vLLM memory budgets must sum to at most 0.8")


def to_verl_config(cfg: DictConfig) -> DictConfig:
    # Unused manifest fields can remain missing when native model paths are explicitly overridden.
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)
    resolved.pop("opd")
    resolved.pop("paths")
    native = OmegaConf.create(resolved)
    OmegaConf.to_container(native, resolve=True, throw_on_missing=True)
    return native


def verify_runtime_pin() -> dict:
    dist = importlib.metadata.distribution("verl")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    source = ROOT / ".deps/verl"
    installed = Path(unquote(urlparse(direct.get("url", "")).path))
    if installed.resolve() != source.resolve() or not direct.get("dir_info", {}).get("editable"):
        raise ValueError(
            "Install the pinned checkout + recorded patches via scripts/setup/install_verl_patch.sh"
        )
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", str(source), "diff", "--no-ext-diff", "--binary", "HEAD"])
    patch_hash = hashlib.sha256(diff).hexdigest()
    if commit != VERL_COMMIT or patch_hash != VERL_PATCH_SHA256:
        raise ValueError(f"Unexpected verl checkout/patch: commit={commit}, patch={patch_hash}")
    return {"version": dist.version, "commit": commit, "patch_sha256": patch_hash}
