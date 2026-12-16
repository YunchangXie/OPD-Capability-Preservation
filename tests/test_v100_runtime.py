"""CPU contract tests; these do not establish successful Volta GPU execution."""

import sys
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from opd_verl import v100_runtime as runtime
from opd_verl.config import ROOT, load_config, to_verl_config, validate_config
from opd_verl.launch import prepare_config


def config(configured, profile="autodl_v100", overrides=()):
    return prepare_config(
        model="qwen3_17b_8b",
        runtime=profile,
        paths=ROOT / "configs/paths_autodl.yaml",
        experiment=ROOT / "experiments/general_replay.yaml",
        overrides=[
            f"paths.asset_root={configured.paths.asset_root}",
            "opd.replay.file=/tmp/frozen.jsonl",
            "opd.replay.file_sha256=" + "a" * 64,
            "opd.replay.tokenizer_sha256=" + "b" * 64,
            *overrides,
        ],
    )


def test_v100_changes_precision_and_scheduling_without_changing_recipe(configured):
    v100, a100 = config(configured), config(configured, "autodl_a100")
    assert v100.actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype == "float16"
    assert v100.actor_rollout_ref.actor.fsdp_config.model_dtype == "fp32"
    assert a100.actor_rollout_ref.actor.fsdp_config.mixed_precision is None
    assert a100.actor_rollout_ref.actor.fsdp_config.dtype == "bfloat16"
    assert a100.actor_rollout_ref.rollout.dtype == "bfloat16"
    for key in (
        "data.train_batch_size",
        "data.max_prompt_length",
        "data.max_response_length",
        "opd.replay",
        "distillation.distillation_loss",
        "trainer.total_training_steps",
    ):
        assert OmegaConf.select(v100, key) == OmegaConf.select(a100, key)
    assert v100.trainer.n_gpus_per_node == v100.distillation.n_gpus_per_node == 1
    native = to_verl_config(v100)
    assert "opd" not in native
    assert native.actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype == "float16"
    assert native.ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ATTENTION_BACKEND == "TRITON_ATTN"


@pytest.mark.parametrize(
    "override",
    [
        "actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=bfloat16",
        "actor_rollout_ref.actor.fsdp_config.dtype=bfloat16",
        "actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=float16",
        "actor_rollout_ref.rollout.dtype=bfloat16",
        "distillation.teacher_models.teacher_model.inference.dtype=bfloat16",
        "actor_rollout_ref.actor.fsdp_config.param_offload=false",
        "actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ATTENTION_BACKEND=FLASH_ATTN",
        "opd.resources.gpu_layout=shared",
    ],
)
def test_incompatible_v100_overrides_fail_before_native_start(configured, override):
    with pytest.raises(ValueError, match="V100"):
        config(configured, overrides=[override])


def test_preflight_can_compose_without_frozen_replay_assets(monkeypatch):
    for key in ("OPD_REPLAY_FILE", "OPD_REPLAY_SHA256", "OPD_REPLAY_TOKENIZER_SHA256"):
        monkeypatch.delenv(key, raising=False)
    cfg = load_config(
        model="qwen3_17b_8b",
        runtime="autodl_v100",
        paths=ROOT / "configs/paths_autodl.yaml",
        experiment=ROOT / "experiments/general_replay.yaml",
    )
    runtime.validate_v100_config(cfg)
    with pytest.raises(ValueError, match="fixed JSONL"):
        validate_config(cfg)


def test_environment_is_explicit_and_a100_is_untouched(configured, monkeypatch):
    for key in runtime.V100_ENV:
        monkeypatch.delenv(key, raising=False)
    runtime.configure_v100_environment(config(configured))
    import os

    assert {k: os.environ[k] for k in runtime.V100_ENV} == runtime.V100_ENV
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
    runtime.configure_v100_environment(config(configured, "autodl_a100"))
    assert os.environ["VLLM_ATTENTION_BACKEND"] == "FLASH_ATTN"
    with pytest.raises(ValueError, match="conflicting"):
        runtime.configure_v100_environment(config(configured))


@pytest.mark.parametrize("failure", [None, "count", "memory", "arch", "driver", "bf16_gpu", "cuda"])
def test_v100_gpu_guards_preserve_visibility(monkeypatch, failure):
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1 if failure == "count" else 2,
        get_arch_list=lambda: ["sm_80"] if failure == "arch" else ["sm_70", "sm_80"],
        get_device_properties=lambda i: SimpleNamespace(
            name="A100" if failure == "bf16_gpu" else "Tesla V100-SXM2-32GB",
            major=7,
            minor=0,
            total_memory=(16 if failure == "memory" else 32) * 1024**3,
        ),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setattr(
        runtime.subprocess,
        "check_output",
        lambda *a, **kw: "550.90\n" if failure == "driver" else "570.124\n570.124\n",
    )
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="13.0" if failure == "cuda" else "12.8"))
    if failure:
        with pytest.raises(ValueError):
            runtime.check_v100_gpus(torch)
    else:
        assert len(runtime.check_v100_gpus(torch)["gpus"]) == 2
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,5"


def test_worker_disables_optional_kernels_before_model_initialization(monkeypatch):
    calls = []
    functional = SimpleNamespace(FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE=True)
    monkeypatch.setitem(sys.modules, "verl.utils", SimpleNamespace(torch_functional=functional))
    cuda = SimpleNamespace(
        **{
            f"enable_{name}_sdp": lambda value, name=name: calls.append((name, value))
            for name in ("flash", "mem_efficient", "cudnn", "math")
        }
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace(cuda=cuda)))
    runtime.apply_v100_worker_compatibility()
    assert not functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE
    assert calls == [("flash", False), ("mem_efficient", False), ("cudnn", False), ("math", True)]


def test_replay_gradients_share_one_scaler_and_one_optimizer_step():
    import torch

    from opd_verl.replay_runtime import ReplayBackward

    parameter = torch.nn.Parameter(torch.tensor([0.5, -0.2]))
    optimizer = torch.optim.SGD([parameter], lr=0.01)
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    math = {"loss_mask": torch.ones(1, 2)}
    replay = {
        "input_ids": torch.nested.nested_tensor([torch.tensor([1, 2])], layout=torch.jagged),
        "loss_mask": torch.ones(1, 2),
    }

    def native_backward(data, loss_fn, forward_only=False):
        loss = loss_fn(parameter)
        scaler.scale(loss).backward()
        return {"loss": [loss.detach()], "metrics": {}}

    # Same scale for both backward passes, before the native unscale/clip/step boundary.
    before = parameter.detach().clone()
    expected_grad = 2 * (before - 1) + 0.1 * 2 * (before + 2)
    wrapped = ReplayBackward(
        native_backward, lambda: replay, lambda p: 0.1 * (p + 2).square().sum(), coefficient=0.1
    )
    wrapped(math, lambda p: (p - 1).square().sum())
    scaler.unscale_(optimizer)
    torch.testing.assert_close(parameter.grad, expected_grad)
    scaler.step(optimizer)
    scaler.update()
    torch.testing.assert_close(parameter, before - 0.01 * expected_grad)
