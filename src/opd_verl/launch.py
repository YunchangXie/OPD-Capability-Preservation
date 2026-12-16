"""Validate experiment configuration, then delegate execution to native verl."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from omegaconf import OmegaConf

from .adapters import get_adapter
from .config import load_config, to_verl_config, validate_config, verify_runtime_pin


def prepare_config(**kwargs):
    cfg = load_config(**kwargs)
    adapter = get_adapter(cfg.opd.adapter, cfg.opd.adapter_modules)
    readonly = OmegaConf.create(OmegaConf.to_container(cfg))
    OmegaConf.set_readonly(readonly, True)
    cfg = OmegaConf.merge(cfg, adapter.config_patch(readonly))
    readonly = OmegaConf.create(OmegaConf.to_container(cfg))
    OmegaConf.set_readonly(readonly, True)
    adapter.validate(readonly)
    validate_config(cfg)
    return cfg


def check_native_api(cfg):
    from .v100_runtime import configure_v100_environment

    configure_v100_environment(cfg)
    pin = verify_runtime_pin()
    import torch
    from verl.trainer.distillation import get_distillation_loss_settings
    from verl.utils.attention_utils import unpad_input
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.config import validate_config as verl_validate
    from verl.workers.config import DistillationConfig

    native = to_verl_config(cfg)
    settings = get_distillation_loss_settings("k1")
    if not settings.use_estimator or settings.use_topk:
        raise ValueError("Pinned API must score sampled tokens")
    omega_conf_to_dataclass(native.distillation, dataclass_type=DistillationConfig)
    verl_validate(native, use_reference_policy=False, use_critic=False)
    # Packing is used internally even with padded SDPA, so verify the binary dependency early.
    unpad_input(torch.ones(1, 2, 1), torch.ones(1, 2, dtype=torch.long))
    # vLLM probes FlashAttention's CuTe interface on worker startup.
    from vllm.vllm_flash_attn import flash_attn_interface  # noqa: F401

    return pin


def check_native_data(cfg):
    for file in list(cfg.data.train_files) + list(cfg.data.val_files):
        path = Path(file)
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            columns = pq.read_schema(path).names
        else:
            with path.open() as handle:
                row = json.loads(next(handle)) if path.suffix == ".jsonl" else json.load(handle)[0]
            columns = row.keys()
            prompt = row.get(cfg.data.prompt_key)
            if not isinstance(prompt, list) or not prompt:
                raise ValueError(f"{file}: expected prompt messages; raw question JSONL needs an adapter")
            if not all(isinstance(m, dict) and "role" in m and "content" in m for m in prompt):
                raise ValueError(f"{file}: invalid prompt messages")
        if cfg.data.prompt_key not in columns or "reward_model" not in columns:
            raise ValueError(f"{file}: native data requires prompt and reward_model.ground_truth columns")


def check_tokenizers(cfg):
    from transformers import AutoConfig, AutoTokenizer

    paths = [cfg.actor_rollout_ref.model.path, cfg.distillation.teacher_models.teacher_model.model_path]
    tokenizers = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in paths]
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("Student/teacher tokenizer token-to-ID vocabularies differ")
    for key in ("eos_token_id", "bos_token_id", "pad_token_id"):
        if getattr(tokenizers[0], key) != getattr(tokenizers[1], key):
            raise ValueError(f"Student/teacher tokenizer {key} differs")
    configs = [AutoConfig.from_pretrained(path, local_files_only=True) for path in paths]
    if configs[0].vocab_size != configs[1].vocab_size:
        raise ValueError("Student/teacher model vocab dimensions differ")
    if cfg.opd.replay.enabled:
        from .replay import load_replay, tokenizer_fingerprint

        if tokenizer_fingerprint(tokenizers[0]) != cfg.opd.replay.tokenizer_sha256:
            raise ValueError("Replay tokenizer/template differs from training student")
        load_replay(cfg.opd.replay.file, expected_sha256=cfg.opd.replay.file_sha256,
                    max_length=cfg.opd.replay.max_length, vocab_size=configs[0].vocab_size,
                    stop_token_ids={tokenizers[0].eos_token_id,
                                    tokenizers[0].get_vocab().get("<|endoftext|>")})
        if cfg.opd.replay.loss_type == "forward_kl":
            reference_path = cfg.opd.replay.reference_model
            reference_tokenizer = AutoTokenizer.from_pretrained(reference_path, local_files_only=True)
            reference_config = AutoConfig.from_pretrained(reference_path, local_files_only=True)
            if tokenizer_fingerprint(reference_tokenizer) != cfg.opd.replay.tokenizer_sha256:
                raise ValueError("General KL reference tokenizer/template differs from frozen prefixes")
            if reference_config.vocab_size != configs[0].vocab_size:
                raise ValueError("General KL reference/student model vocab dimensions differ")
            if reference_config.max_position_embeddings < cfg.opd.replay.max_length:
                raise ValueError("General KL prefixes exceed reference context length")


def check_execution_environment(cfg):
    """Require an active allocation on Slurm; local mode is explicit for standalone hosts."""
    launcher = cfg.opd.launcher
    if launcher == "local":
        if os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Use opd.launcher=slurm inside a Slurm allocation")
        return {"launcher": "local", "pid": os.getpid()}
    if launcher != "slurm":
        raise ValueError("opd.launcher must be slurm or local")
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Training must run inside an active Slurm allocation")
    job = subprocess.run(
        ["scontrol", "show", "job", os.environ["SLURM_JOB_ID"], "-o"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if "JobState=RUNNING" not in job:
        raise ValueError("The Slurm allocation is not RUNNING")
    return {"launcher": "slurm", "job_id": os.environ["SLURM_JOB_ID"], "slurm": job}


def check_gpu_resources(cfg, torch):
    from .single_gpu_runtime import required_gpus
    from .v100_runtime import check_v100_gpus, is_v100_profile

    if is_v100_profile(cfg):
        check_v100_gpus(torch, cfg.opd.resources.min_gpu_memory_gib)
        return

    count = required_gpus(cfg)
    if torch.cuda.device_count() < count:
        raise ValueError(
            f"{cfg.opd.resources.gpu_layout} actor/teacher layout requires {count} visible allocated GPUs"
        )
    if cfg.opd.resources.gpu_layout == "shared":
        if torch.cuda.device_count() != 1:
            raise ValueError("Shared GPU profile requires exactly one visible allocated GPU")
        gpu = torch.cuda.get_device_properties(0)
        if gpu.total_memory < cfg.opd.resources.min_gpu_memory_gib * 1024**3:
            raise ValueError("Visible GPU has less memory than the explicit shared-GPU profile minimum")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("The initial shared-GPU profile requires BF16 support")


def run(cfg):
    execution = check_execution_environment(cfg)
    if "wandb" in cfg.trainer.logger and os.environ.get("WANDB_MODE") == "disabled":
        raise ValueError("W&B logging is configured but WANDB_MODE=disabled; choose online or offline")
    validate_config(cfg, check_assets=True)
    check_native_data(cfg)
    pin = check_native_api(cfg)
    check_tokenizers(cfg)
    import torch

    check_gpu_resources(cfg, torch)
    from .v100_runtime import check_v100_packages, is_v100_profile, probe_v100_attention

    v100_checks = None
    if is_v100_profile(cfg):
        # Run tensor-only checks before Ray/model construction, even if preflight was skipped.
        v100_checks = {"packages": check_v100_packages(), "attention": probe_v100_attention()}
    output = Path(cfg.trainer.default_local_dir)
    if output.exists() and any(output.iterdir()) and cfg.trainer.resume_mode == "disable":
        raise ValueError(f"Refusing to overwrite existing run {output}; choose a fresh paths.run_name")
    attempt = output / "launches" / str(time.time_ns())
    attempt.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, attempt / "resolved.yaml", resolve=True)
    if v100_checks is not None:
        (attempt / "v100-preflight.json").write_text(json.dumps(v100_checks, indent=2))
    native = to_verl_config(cfg)
    native.ray_kwargs.ray_init.address = "local"
    native.ray_kwargs.ray_init._temp_dir = tempfile.mkdtemp(prefix="opdv-")
    if (cfg.opd.replay.enabled and cfg.opd.replay.loss_type == "forward_kl"
            and {"model", "optimizer", "extra"}.issubset(
                cfg.actor_rollout_ref.actor.checkpoint.save_contents)):
        from .replay_checkpoint import prepare_resume_logging

        prepare_resume_logging(native, output, attempt)
    OmegaConf.save(native, attempt / "verl.yaml", resolve=True)
    versions = {name: importlib.metadata.version(name) for name in ("torch", "vllm", "ray", "transformers")}
    (attempt / "provenance.json").write_text(json.dumps({"verl": pin, "packages": versions}, indent=2))
    import hashlib

    from .config import ROOT

    sources = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("src", "configs", "experiments", "scripts", "patches", "environment")
        for path in sorted((ROOT / folder).rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and not any(part.endswith(".egg-info") for part in path.parts)
    }
    for name in ("requirements-runtime.txt", "pyproject.toml", "verl.lock.json"):
        sources[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    (attempt / "source-sha256.json").write_text(json.dumps(sources, indent=2))
    (attempt / "execution.json").write_text(json.dumps(execution, indent=2))
    if execution["launcher"] == "slurm":
        (attempt / "slurm.txt").write_text(execution["slurm"])
    # CHPC Slurm exports AMD visibility variables even for NVIDIA allocations. verl rejects
    # conflicting vendor variables; keep the Slurm CUDA_VISIBLE_DEVICES restriction intact.
    if native.trainer.device == "cuda":
        os.environ.pop("ROCR_VISIBLE_DEVICES", None)
        os.environ.pop("HIP_VISIBLE_DEVICES", None)
    # vLLM 0.12 uses an environment variable; the attention_backend CLI flag is newer.
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
    from verl.trainer.main_ppo import run_ppo

    try:
        if cfg.opd.replay.enabled:
            from .replay_runtime import make_task_runner

            options = OmegaConf.to_container(cfg.opd.replay, resolve=True)
            evaluation = (OmegaConf.to_container(cfg.opd.evaluation, resolve=True)
                          if cfg.opd.evaluation.enabled else None)
            (attempt / "replay.json").write_text(json.dumps(options, indent=2))
            if options.get("loss_type", "sft") == "forward_kl":
                reference = Path(options["reference_model"])
                source = reference / ".opd-source.json"
                (attempt / "reference.json").write_text(json.dumps({
                    "model_path": str(reference),
                    "source": json.loads(source.read_text()) if source.is_file() else None,
                    "config_sha256": hashlib.sha256((reference / "config.json").read_bytes()).hexdigest(),
                    "tokenizer_sha256": options["tokenizer_sha256"],
                    "direction": "original||current", "temperature": 1.0,
                    "vocabulary": "full", "positions": "response", "normalization": "batch_response_tokens",
                }, indent=2))
            replay_manifest = Path(options["file"]).parent / "manifest.json"
            if replay_manifest.is_file():
                content = replay_manifest.read_bytes()
                metadata = json.loads(content)
                if (metadata.get("file_sha256") != options["file_sha256"]
                        or metadata.get("tokenizer_sha256") != options["tokenizer_sha256"]):
                    raise ValueError("Replay manifest differs from the configured frozen dataset")
                (attempt / "replay-manifest.json").write_bytes(content)
            resources = OmegaConf.to_container(cfg.opd.resources, resolve=True)
            (attempt / "resources.json").write_text(json.dumps(resources, indent=2))
            run_ppo(native, task_runner_class=make_task_runner(options, evaluation, resources))
        elif cfg.opd.evaluation.enabled:
            from .evaluation_runtime import make_task_runner

            options = OmegaConf.to_container(cfg.opd.evaluation, resolve=True)
            run_ppo(native, task_runner_class=make_task_runner(options))
        else:
            run_ppo(native)
    except BaseException:
        (attempt / "exit_code").write_text("1\n")
        raise
    else:
        (attempt / "exit_code").write_text("0\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3_06b_4b")
    parser.add_argument("--runtime", default="chpc_a100")
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--evaluation", help="Optional evaluation profile, e.g. gsm8k_256")
    parser.add_argument("--dry-run", action="store_true", help="Compose/validate/print; no Ray or optimizer")
    parser.add_argument("--check-assets", action="store_true")
    parser.add_argument("--check-api", action="store_true", help="Import and validate the pinned verl API")
    parser.add_argument("--write-config", type=Path)
    parser.add_argument("overrides", nargs="*", help="Existing config keys as key=value")
    args = parser.parse_args(argv)
    cfg = prepare_config(
        model=args.model,
        runtime=args.runtime,
        paths=args.paths,
        experiment=args.experiment,
        evaluation=args.evaluation,
        overrides=args.overrides,
    )
    validate_config(cfg, check_assets=args.check_assets)
    if args.check_assets:
        check_native_data(cfg)
    if args.check_api:
        check_native_api(cfg)
    if args.write_config:
        OmegaConf.save(cfg, args.write_config, resolve=True)
    if args.dry_run:
        if cfg.opd.replay.enabled:
            print("# opd.replay = " + json.dumps(OmegaConf.to_container(cfg.opd.replay, resolve=True)))
        print(OmegaConf.to_yaml(to_verl_config(cfg), resolve=True))
    else:
        run(cfg)


if __name__ == "__main__":
    main()
