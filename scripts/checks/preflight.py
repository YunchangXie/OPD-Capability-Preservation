"""Check a selected runtime and existing assets without loading model weights or training."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

from opd_verl.config import ROOT, load_config, validate_config, verify_runtime_pin
from opd_verl.launch import (
    check_execution_environment,
    check_gpu_resources,
    check_native_api,
    check_native_data,
    check_tokenizers,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--model", default="qwen3_17b_8b")
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths_autodl.yaml")
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--evaluation", help="Optional evaluation profile, e.g. gsm8k_256")
    parser.add_argument("--packages-only", action="store_true")
    parser.add_argument("--check-assets", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    if args.packages_only and args.check_assets:
        parser.error("--check-assets requires GPU preflight")
    report = {
        "success": False,
        "gpu_checks_performed": False,
        "model_weights_loaded": False,
        "training_started": False,
        "runtime": args.runtime,
    }
    try:
        if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
            raise ValueError("Runtime requires Linux x86_64 / Python 3.12")
        expected = {"torch": "2.9.0", "vllm": "0.12.0", "transformers": "4.57.3", "ray": "2.49.2"}
        versions = {name: importlib.metadata.version(name) for name in expected}
        for name, version in expected.items():
            if versions[name].split("+")[0] != version:
                raise ValueError(f"{name} must be {version}; got {versions[name]}")
        report.update(packages=versions, verl=verify_runtime_pin())
        if not args.packages_only:
            import psutil
            import torch

            cfg = load_config(
                model=args.model,
                runtime=args.runtime,
                paths=args.paths,
                experiment=args.experiment,
                evaluation=args.evaluation,
                overrides=args.overrides,
            )
            report["execution"] = check_execution_environment(cfg)
            if torch.version.cuda != "12.8":
                raise ValueError("Use the pinned CUDA 12.8 PyTorch build")
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable")
            check_gpu_resources(cfg, torch)
            from opd_verl.single_gpu_runtime import required_gpus

            count = required_gpus(cfg)
            if torch.cuda.device_count() != count:
                raise ValueError(f"Expose exactly {count} allocated GPUs for this runtime")
            visible = []
            for index in range(count):
                gpu = torch.cuda.get_device_properties(index)
                if args.runtime == "autodl_a100" and (
                    "A100" not in gpu.name or gpu.total_memory < 39 * 1024**3
                ):
                    raise ValueError("autodl_a100 requires two A100 GPUs with >=39 GiB visible per GPU")
                with torch.cuda.device(index):
                    if cfg.actor_rollout_ref.actor.fsdp_config.dtype == "bfloat16":
                        if not torch.cuda.is_bf16_supported():
                            raise ValueError("This runtime requires BF16 support")
                    value = torch.ones(2, device=f"cuda:{index}").sum()
                    if value.item() != 2:
                        raise ValueError("CUDA arithmetic check failed")
                visible.append({"index": index, "name": gpu.name, "memory_bytes": gpu.total_memory})
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            if cpus < cfg.ray_kwargs.ray_init.num_cpus:
                raise ValueError("Fewer visible CPUs than the configured Ray CPU budget")
            check_native_api(cfg)
            if cfg.opd.resources.device_profile == "v100_32gb":
                from opd_verl.v100_runtime import check_v100_packages, probe_v100_attention

                report["packages"] = check_v100_packages()
                report["attention"] = probe_v100_attention()
            if args.check_assets:
                validate_config(cfg, check_assets=True)
                check_native_data(cfg)
                check_tokenizers(cfg)
            report.update(
                gpus=visible,
                visible_cpus=cpus,
                gpu_checks_performed=True,
                assets_checked=args.check_assets,
                host_memory=dict(psutil.virtual_memory()._asdict()),
            )
        report["success"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
