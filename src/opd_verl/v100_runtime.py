"""Explicit Volta compatibility, isolated from the existing A100 runtime.

The pinned Triton backend is a candidate until checked on the actual GPUs.
Preflight exercises prefill, decode and KV writes without loading any model.
"""

import importlib.metadata
import os
import platform
import subprocess
import sys

from omegaconf import OmegaConf

V100_ENV = {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
V100_PACKAGES = {
    "torch": "2.9.0", "vllm": "0.12.0", "triton": "3.5.0", "transformers": "4.57.3",
    "ray": "2.49.2", "flash-attn": "2.8.3", "nvidia-cudnn-cu12": "9.10.2.21",
}


def is_v100_profile(cfg):
    return cfg.opd.resources.device_profile == "v100_32gb"


def validate_v100_config(cfg):
    expected = {
        "opd.launcher": "local", "opd.replay.enabled": True,
        "opd.resources.gpu_layout": "separate", "opd.resources.min_gpu_memory_gib": 31,
        "trainer.nnodes": 1, "trainer.n_gpus_per_node": 1,
        "distillation.nnodes": 1, "distillation.n_gpus_per_node": 1,
        "actor_rollout_ref.model.use_remove_padding": False,
        "actor_rollout_ref.model.override_config.attn_implementation": "sdpa",
        "actor_rollout_ref.model.use_liger": False,
        "actor_rollout_ref.actor.strategy": "fsdp",
        "actor_rollout_ref.actor.use_torch_compile": False,
        "actor_rollout_ref.actor.optim.override_optimizer_config.foreach": False,
        "actor_rollout_ref.actor.fsdp_config.use_torch_compile": False,
        "actor_rollout_ref.actor.fsdp_config.model_dtype": "fp32",
        "actor_rollout_ref.actor.fsdp_config.dtype": "float16",
        "actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype": "float16",
        "actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype": "float32",
        "actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype": "float32",
        "actor_rollout_ref.actor.fsdp_config.param_offload": True,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
        "actor_rollout_ref.rollout.mode": "async",
    }
    for role in ("actor_rollout_ref.rollout", "distillation.teacher_models.teacher_model.inference"):
        expected.update({f"{role}.{key}": value for key, value in {
            "name": "vllm", "dtype": "float16", "enforce_eager": True,
            "tensor_model_parallel_size": 1, "data_parallel_size": 1,
        }.items()})
        # Teacher YAML omits this native RolloutConfig field (dataclass default=1).
        if OmegaConf.select(cfg, f"{role}.pipeline_model_parallel_size", default=1) != 1:
            raise ValueError("V100 profile requires pipeline_model_parallel_size=1")
    expected.update({f"ray_kwargs.ray_init.runtime_env.env_vars.{k}": v for k, v in V100_ENV.items()})
    for key, value in expected.items():
        if OmegaConf.select(cfg, key) != value:
            raise ValueError(f"V100 profile requires {key}={value!r}")


def configure_v100_environment(cfg):
    if not is_v100_profile(cfg):
        return
    for key, value in V100_ENV.items():
        if key in os.environ and os.environ[key] != value:
            raise ValueError(f"V100 requires {key}={value}; remove the conflicting environment value")
        os.environ[key] = value


def apply_v100_worker_compatibility():
    """Called before native FSDP model construction, only by the V100 ReplayWorker."""
    import torch
    from verl.utils import torch_functional

    # Use ATen log-softmax/gather rather than the optional FlashAttention Triton CE.
    torch_functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def check_v100_packages():
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise ValueError("V100 runtime requires Linux x86_64 / Python 3.12")
    versions = {name: importlib.metadata.version(name) for name in V100_PACKAGES}
    for name, expected in V100_PACKAGES.items():
        if versions[name].split("+")[0] != expected:
            raise ValueError(f"V100 requires {name}=={expected}; got {versions[name]}")
    return versions


def check_v100_gpus(torch, minimum_gib=31):
    if torch.version.cuda != "12.8":
        raise ValueError("Use the pinned torch 2.9.0 CUDA 12.8 build")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise ValueError("V100 profile requires exactly two visible allocated GPUs")
    if "sm_70" not in torch.cuda.get_arch_list():
        raise ValueError("Installed PyTorch wheel does not contain sm_70 support")
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    # Triton JIT emits PTX for CUDA 12.8; avoid relying on older-driver minor compatibility.
    if not drivers or any(tuple(map(int, d.strip().split("."))) < (570, 26) for d in drivers):
        raise ValueError("CUDA 12.8 / Triton JIT profile requires NVIDIA driver >=570.26")
    devices = []
    for i in range(2):
        gpu = torch.cuda.get_device_properties(i)
        if ("V100" not in gpu.name or (gpu.major, gpu.minor) != (7, 0)
                or gpu.total_memory < minimum_gib * 1024**3):
            raise ValueError("Both allocated GPUs must be V100 32GB (SM70), with >=31 GiB visible")
        devices.append({"index": i, "name": gpu.name, "memory_bytes": gpu.total_memory})
    return {"gpus": devices, "driver_versions": drivers, "torch_arch_list": torch.cuda.get_arch_list()}


def probe_v100_attention():
    """Compare actual vLLM kernels with causal Torch SDPA on both GPUs.

    Tiny synthetic tensors only: no model, optimizer, dataset, Ray, or generation.
    FP16 with Qwen3's head_dim=128; covers student/teacher GQA ratios and both
    the 2D prefill and 3D decode kernels, including a KV block boundary.
    """
    import torch
    from torch.nn import functional as functional
    from vllm import _custom_ops
    from vllm.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash
    from vllm.attention.ops.triton_unified_attention import unified_attention

    results = []
    with torch.inference_mode():
        for device in range(2):
            with (torch.cuda.device(device),
                  torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)):
                generator = torch.Generator(device=f"cuda:{device}").manual_seed(42)
                # PyTorch's SM70 code alone does not prove vLLM's compiled wheel supports it.
                sample = torch.randn((3, 128), device=f"cuda:{device}", dtype=torch.float16,
                                     generator=generator)
                weight = torch.ones(128, device=sample.device, dtype=sample.dtype)
                norm = torch.empty_like(sample)
                _custom_ops.rms_norm(norm, sample, weight, 1e-6)
                norm_ref = sample.float() * torch.rsqrt(sample.float().square().mean(-1, keepdim=True) + 1e-6)
                torch.testing.assert_close(norm.float(), norm_ref, atol=0.01, rtol=0.01)
                for heads in (16, 32):
                    kv_heads, head_dim, length, block_size = 8, 128, 17, 16
                    shape = (length, kv_heads, head_dim)
                    key = torch.randn(shape, device=f"cuda:{device}", dtype=torch.float16,
                                      generator=generator)
                    value = torch.randn(shape, device=key.device, dtype=key.dtype, generator=generator)
                    # Same strides as native TritonAttentionImpl's unbind(1).
                    cache = torch.zeros(2, 2, block_size, kv_heads, head_dim,
                                        device=key.device, dtype=key.dtype)
                    key_cache, value_cache = cache.unbind(1)
                    scale = torch.ones((), device=key.device)
                    triton_reshape_and_cache_flash(
                        key, value, key_cache, value_cache,
                        torch.arange(length, device=key.device), "auto", scale, scale,
                    )
                    for original, stored in ((key, key_cache), (value, value_cache)):
                        torch.testing.assert_close(stored.reshape(-1, kv_heads, head_dim)[:length], original)
                    for query_length in (length, 1):
                        query = torch.randn((query_length, heads, head_dim), device=key.device,
                                            dtype=key.dtype, generator=generator)
                        output = torch.empty_like(query)
                        unified_attention(
                            q=query, k=key_cache, v=value_cache, out=output,
                            cu_seqlens_q=torch.tensor([0, query_length], device=key.device,
                                                     dtype=torch.int32),
                            max_seqlen_q=query_length,
                            seqused_k=torch.tensor([length], device=key.device, dtype=torch.int32),
                            max_seqlen_k=length, softmax_scale=head_dim ** -0.5, causal=True,
                            window_size=(-1, -1), block_table=torch.tensor([[0, 1]], device=key.device,
                                                                         dtype=torch.int32),
                            softcap=0, q_descale=None, k_descale=scale.reshape(1, 1).expand(1, kv_heads),
                            v_descale=scale.reshape(1, 1).expand(1, kv_heads),
                        )
                        # Decode query is at the final prefix position; all cached keys are visible.
                        expected = functional.scaled_dot_product_attention(
                            query.transpose(0, 1).unsqueeze(0).float(),
                            key.transpose(0, 1).unsqueeze(0).float(),
                            value.transpose(0, 1).unsqueeze(0).float(),
                            is_causal=query_length > 1, enable_gqa=True,
                        ).squeeze(0).transpose(0, 1)
                        torch.cuda.synchronize()
                        torch.testing.assert_close(output.float(), expected, atol=0.02, rtol=0.02)
                        # Also exercise the training-side FP16 math SDPA path.
                        sdpa = functional.scaled_dot_product_attention(
                            query.transpose(0, 1).unsqueeze(0), key.transpose(0, 1).unsqueeze(0),
                            value.transpose(0, 1).unsqueeze(0), is_causal=query_length > 1, enable_gqa=True,
                        ).squeeze(0).transpose(0, 1)
                        torch.testing.assert_close(sdpa.float(), expected, atol=0.02, rtol=0.02)
                        results.append({"gpu": device, "heads": heads,
                                        "stage": "prefill" if query_length > 1 else "decode",
                                        "max_abs_error": (output.float() - expected).abs().max().item()})
    return results
