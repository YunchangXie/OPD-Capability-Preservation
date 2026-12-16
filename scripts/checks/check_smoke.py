"""Validate native training metrics and sampled student weights without loading a model."""

import argparse
import json
import math
import struct
from pathlib import Path


def tensor_index(directory):
    result = {}
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(size))
        for name, info in header.items():
            if name != "__metadata__":
                result[name] = (path, 8 + size, info)
    if not result:
        raise ValueError(f"No safetensors weights found in {directory}")
    return result


def read_values(entry, limit=4096):
    path, base, info = entry
    dtype = info["dtype"]
    count = min(math.prod(info["shape"]), limit)
    widths = {"F32": 4, "F16": 2, "BF16": 2}
    if dtype not in widths:
        raise ValueError(f"Unsupported diagnostic weight dtype: {dtype}")
    with path.open("rb") as handle:
        handle.seek(base + info["data_offsets"][0])
        data = handle.read(count * widths[dtype])
    if dtype == "BF16":
        return [
            struct.unpack("<f", struct.pack("<I", item[0] << 16))[0]
            for item in struct.iter_unpack("<H", data)
        ]
    return list(struct.unpack(f"<{count}{'f' if dtype == 'F32' else 'e'}", data))


def check_weights(original, trained):
    before, after = tensor_index(original), tensor_index(trained)
    names = sorted(
        name
        for name in before.keys() & after.keys()
        if "norm" in name and math.prod(before[name][2]["shape"]) <= 8192
    )[:16]
    if not names:
        raise ValueError("No matching normalization parameters available for the weight-change probe")
    changed = []
    for name in names:
        if before[name][2]["shape"] != after[name][2]["shape"]:
            raise ValueError(f"Parameter shape changed: {name}")
        left, right = read_values(before[name]), read_values(after[name])
        if len(left) != len(right) or not all(math.isfinite(value) for value in right):
            raise ValueError(f"Invalid trained weights: {name}")
        difference = max(abs(a - b) for a, b in zip(left, right, strict=True))
        if difference > 0:
            changed.append({"name": name, "max_abs_delta": difference})
    if not changed:
        raise ValueError("Sampled student parameters did not change")
    return {"sampled_tensors": len(names), "changed": changed}


def check_metrics(path, response_cap, expected_updates=2):
    if expected_updates < 1:
        raise ValueError("Expected at least one training update")
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    steps = {int(entry["step"]): entry["data"] for entry in entries if int(entry["step"]) > 0}
    if set(steps) != set(range(1, expected_updates + 1)):
        raise ValueError(f"Expected native metrics for updates 1..{expected_updates}")
    maximum = 0
    positive_gradient = False
    for step, metrics in steps.items():
        for name in (
            "actor/distillation/loss",
            "actor/grad_norm",
            "response_length/max",
            "response_length/min",
            "timing_s/update_weights",
        ):
            value = metrics.get(name)
            # The native orjson logger serializes NaN/Inf as JSON null.
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Step {step}: missing/nonfinite metric {name}: {value!r}")
        if not 1 <= metrics["response_length/min"] <= metrics["response_length/max"] <= response_cap:
            raise ValueError(f"Step {step}: invalid actual response lengths")
        if metrics["actor/grad_norm"] < 0 or metrics["timing_s/update_weights"] <= 0:
            raise ValueError(f"Step {step}: invalid gradient or missing native weight synchronization")
        positive_gradient |= metrics["actor/grad_norm"] > 0
        maximum = max(maximum, metrics["response_length/max"])
    if not positive_gradient:
        raise ValueError("No nonzero gradient observed")
    # Sampled k1/PG loss can be negative; positivity and monotonic decrease are not requirements.
    return {
        "updates": expected_updates,
        "max_actual_response_tokens": maximum,
        "response_cap": response_cap,
        "cap_reached": maximum == response_cap,
        "native_weight_sync_calls_observed": True,
    }


def verify_smoke(run_dir, student=None, log_path=None, coefficient=None):
    """One verifier for separate/shared GPU runs and optional General Replay."""
    from omegaconf import OmegaConf

    run_dir = Path(run_dir)
    attempts = sorted((run_dir / "launches").glob("*"))
    if not attempts or (attempts[-1] / "exit_code").read_text().strip() != "0":
        raise ValueError("Require a successfully completed smoke process")
    attempt = attempts[-1]
    cfg = OmegaConf.load(attempt / "resolved.yaml")
    if cfg.trainer.total_training_steps != 2:
        raise ValueError("Smoke verification requires exactly two updates")
    if log_path is not None:
        log_path = Path(log_path)
        if log_path.with_suffix(log_path.suffix + ".exit_code").read_text().strip() != "0":
            raise ValueError("Require a successfully completed smoke process")
    metrics = check_metrics(run_dir / "metrics.jsonl", cfg.data.max_response_length)
    replay = cfg.opd.replay
    loss_type = replay.get("loss_type", "sft")
    result = {
        "metrics": metrics,
        "replay_checked": False,
        "teacher_lifecycle_calls_observed": False,
        "resume_verified": False,
        "limitations": [
            "Native sync calls observed; no tensor-by-tensor vLLM weight comparison",
            "Torch actor peak memory excludes separate teacher/vLLM processes",
        ],
    }
    if replay.enabled and replay.coefficient > 0:
        if coefficient is not None and not math.isclose(replay.coefficient, coefficient):
            raise ValueError("Smoke used a different Replay coefficient")
        if cfg.data.max_response_length != 2048:
            raise ValueError("General Replay smoke must keep the formal 2048-token response cap")
        rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line]
        for row in rows:
            if row["step"] <= 0:
                continue
            data = row["data"]
            keys = (
                ("actor/general_kl/loss", "actor/general_kl/weighted_loss",
                 "actor/general_kl/response_tokens")
                if loss_type == "forward_kl" else
                ("actor/replay/sft_loss", "actor/replay/weighted_sft_loss", "actor/replay/response_tokens")
            )
            for key in keys:
                value = data.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Missing/nonfinite replay metric: {key}")
            tolerance = 1e-6 if loss_type == "forward_kl" else 0
            if data[keys[0]] < -tolerance or data[keys[2]] <= 0:
                raise ValueError("Auxiliary loss/token counts are invalid")
            if not math.isclose(
                data[keys[1]], replay.coefficient * data[keys[0]], rel_tol=1e-5, abs_tol=1e-7
            ):
                raise ValueError("Weighted auxiliary loss differs from the configured objective")
            if loss_type == "forward_kl":
                for key in ("actor/general_kl/reference_input_tokens", "actor/general_kl/reference_seconds"):
                    value = data.get(key)
                    if (isinstance(value, bool) or not isinstance(value, (int, float))
                            or not math.isfinite(value) or value <= 0):
                        raise ValueError(f"Missing/invalid reference metric: {key}")
                if any(key.startswith("actor/replay/sft_loss") for key in data):
                    raise ValueError("General KL must not add Replay SFT")
        saved = json.loads((attempt / "replay.json").read_text())
        if saved["file_sha256"] != replay.file_sha256 or not math.isclose(
            saved["coefficient"], replay.coefficient
        ) or saved.get("loss_type", "sft") != loss_type:
            raise ValueError("Replay launch receipt differs from the resolved experiment")
        result.update(replay_checked=True, replay_file_sha256=saved["file_sha256"])
        if loss_type == "forward_kl":
            if (saved["reference_model"] != replay.reference_model
                    or saved["kl_chunk_size"] != replay.kl_chunk_size):
                raise ValueError("General KL reference settings differ from the resolved experiment")
            reference = json.loads((attempt / "reference.json").read_text())
            expected = {
                "model_path": replay.reference_model, "tokenizer_sha256": replay.tokenizer_sha256,
                "direction": "original||current", "temperature": 1.0, "vocabulary": "full",
                "positions": "response", "normalization": "batch_response_tokens",
            }
            if any(reference.get(key) != value for key, value in expected.items()):
                raise ValueError("General KL reference provenance differs from the objective")
            if log_path is None:
                raise ValueError("General KL verification requires the runtime log")
            log = log_path.read_text()
            if (log.count("[opd general_kl] reference=awake") < 2
                    or log.count("[opd general_kl] reference=cpu") < 2):
                raise ValueError("Missing reference GPU/CPU lifecycle evidence")
            result["general_kl_checked"] = True
            result["reference"] = reference
            result["limitations"].append("Native MFU excludes the frozen reference forward")
    if cfg.opd.resources.gpu_layout == "shared":
        if log_path is None:
            raise ValueError("Shared-GPU verification requires the runtime log")
        log = log_path.read_text()
        if (
            "[opd shared_gpu] placement=" not in log
            or log.count("teacher=sleep") < 4
            or log.count("teacher=awake") < 3
        ):
            raise ValueError("Missing shared-GPU placement or teacher sleep/wake evidence")
        result["teacher_lifecycle_calls_observed"] = True
    rollout_dir = cfg.trainer.get("rollout_data_dir")
    if rollout_dir:
        expected = cfg.data.train_batch_size * cfg.actor_rollout_ref.rollout.n
        for step in (1, 2):
            file = Path(rollout_dir) / f"{step}.jsonl"
            if not file.is_file() or len(file.read_text().splitlines()) != expected:
                raise ValueError(f"Missing/incomplete saved rollout for step {step}")
    result["student_weight_probe"] = check_weights(
        Path(student or cfg.actor_rollout_ref.model.path), run_dir / "global_step_2/actor/huggingface"
    )
    if OmegaConf.select(cfg, "opd.evaluation.enabled", default=False):
        from opd_verl.evaluation import check_evaluation

        result["evaluation"] = check_evaluation(
            run_dir,
            cfg.trainer.total_training_steps,
            samples=cfg.opd.evaluation.samples,
            cadence=cfg.trainer.test_freq,
        )
    (run_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--student-model", type=Path)
    parser.add_argument("--log-path", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_smoke(args.run_dir, args.student_model, args.log_path), indent=2))


if __name__ == "__main__":
    main()
