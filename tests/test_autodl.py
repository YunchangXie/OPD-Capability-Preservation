"""CPU checks for standalone launch, prepared recipes, and smoke evidence validation."""

import json
import struct
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

from opd_verl import launch
from opd_verl.config import ROOT, to_verl_config, validate_config
from scripts.checks.check_smoke import check_metrics, check_weights
from scripts.data.prepare_assets import check_revision, reserve_destination


def autodl_config(configured, experiment="prefix_only", overrides=()):
    return launch.prepare_config(
        model="qwen3_17b_8b",
        runtime="autodl_a100",
        paths=ROOT / "configs/paths_autodl.yaml",
        experiment=ROOT / f"experiments/{experiment}.yaml",
        overrides=[
            f"paths.asset_root={configured.paths.asset_root}",
            f"paths.output_root={configured.paths.output_root}",
            *overrides,
        ],
    )


@pytest.mark.parametrize(
    "experiment,length,batch", [("vanilla_opd", 2048, 8), ("prefix_only", 256, 8), ("autodl_smoke", 16, 2)]
)
def test_autodl_recipes_select_new_assets_and_preserve_opd(configured, experiment, length, batch):
    cfg = autodl_config(configured, experiment)
    assert cfg.opd.launcher == "local"
    assert cfg.actor_rollout_ref.model.path.endswith("/models/Qwen3-1.7B")
    assert cfg.distillation.teacher_models.teacher_model.model_path.endswith("/models/Qwen3-8B")
    assert cfg.data.max_response_length == cfg.actor_rollout_ref.rollout.response_length == length
    assert cfg.data.max_prompt_length == 1024
    assert cfg.data.train_batch_size == cfg.actor_rollout_ref.actor.ppo_mini_batch_size == batch
    assert cfg.trainer.n_gpus_per_node == cfg.distillation.n_gpus_per_node == 1
    assert cfg.distillation.teacher_models.teacher_model.inference.gpu_memory_utilization == 0.7
    assert cfg.actor_rollout_ref.actor.fsdp_config.model_dtype == "fp32"
    validate_config(cfg)
    native = to_verl_config(cfg)
    assert "opd" not in native
    if experiment == "autodl_smoke":
        assert cfg.trainer.total_training_steps == 2
        assert cfg.actor_rollout_ref.actor.checkpoint.save_contents == ["hf_model"]


@pytest.mark.parametrize("length", [16, 256, 2048])
def test_smoke_resolves_both_contexts(configured, length):
    cfg = autodl_config(
        configured, "autodl_smoke", [f"data.max_response_length={length}", "data.max_prompt_length=1024"]
    )
    assert cfg.actor_rollout_ref.rollout.max_model_len == 1024 + length + 1
    assert cfg.distillation.teacher_models.teacher_model.inference.max_model_len == 1024 + length + 1
    assert cfg.trainer.total_training_steps == 2


def test_smoke_requires_ot3_before_loading_models(monkeypatch, tmp_path):
    missing = tmp_path / "missing.parquet"
    prepared = tmp_path / "diagnostic"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/checks/prepare_smoke.py"),
            "--train-file",
            str(missing),
            "--output-dir",
            str(prepared),
            "--student-model",
            str(tmp_path / "model"),
            "--max-prompt-tokens",
            "1024",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "OT3 training file is missing" in result.stderr
    assert not prepared.exists()
    monkeypatch.setenv("OPD_TRAIN_FILE", str(missing))
    monkeypatch.setenv("OPD_ASSET_ROOT", str(tmp_path / "assets"))
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/checks/smoke.sh"), "--runtime", "autodl_a100"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "OT3 training file is missing" in result.stderr
    assert not (tmp_path / "assets").exists()


@pytest.mark.parametrize("mode", ["disabled", "offline", "online"])
def test_smoke_wires_explicit_wandb_mode_into_native_launch(monkeypatch, tmp_path, mode):
    trace = tmp_path / "commands.jsonl"
    executor = tmp_path / "fake-python"
    executor.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"with open({str(trace)!r}, 'a') as handle:\n"
        "    handle.write(json.dumps({'args': sys.argv[1:], 'mode': os.environ['WANDB_MODE']}) + '\\n')\n"
    )
    executor.chmod(0o755)
    train = tmp_path / "train.parquet"
    train.touch()
    for key, value in {
        "WANDB_MODE": mode,
        "OPD_PYTHON": str(executor),
        "OPD_ASSET_ROOT": str(tmp_path / "assets"),
        "OPD_TRAIN_FILE": str(train),
        "OPD_RUN_NAME": "wiring-test",
    }.items():
        monkeypatch.setenv(key, value)
    subprocess.run(
        ["bash", str(ROOT / "scripts/checks/smoke.sh"), "--runtime", "autodl_a100"],
        check=True,
        capture_output=True,
        text=True,
    )
    commands = [json.loads(line) for line in trace.read_text().splitlines()]
    native = [item for item in commands if "opd_verl.launch" in item["args"]]
    assert len(native) == 2
    assert all(item["mode"] == mode for item in commands)
    assert all(
        ("trainer.logger=[console,file,wandb]" in item["args"]) == (mode != "disabled") for item in native
    )


def test_local_execution_needs_no_slurm(configured, monkeypatch):
    cfg = autodl_config(configured)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **kw: pytest.fail("Local launch called Slurm"))
    assert launch.check_execution_environment(cfg)["launcher"] == "local"
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    with pytest.raises(ValueError, match="inside a Slurm allocation"):
        launch.check_execution_environment(cfg)


@pytest.mark.parametrize("state", ["RUNNING", "PENDING"])
def test_slurm_allocation_guard_is_preserved(configured, monkeypatch, state):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(
        launch.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=f"JobId=123 JobState={state}")
    )
    if state == "RUNNING":
        assert launch.check_execution_environment(configured)["job_id"] == "123"
    else:
        with pytest.raises(ValueError, match="not RUNNING"):
            launch.check_execution_environment(configured)


def test_unknown_launcher_is_rejected(configured):
    configured.opd.launcher = "automatic"
    with pytest.raises(ValueError, match="slurm or local"):
        validate_config(configured)


@pytest.mark.parametrize("fail", [False, True])
def test_local_launch_reaches_native_backend_and_records_exit(configured, monkeypatch, tmp_path, fail):
    model = configured.actor_rollout_ref.model.path
    cfg = autodl_config(
        configured, overrides=[f"paths.student_model={model}", f"paths.teacher_model={model}"]
    )
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setattr(launch, "check_native_api", lambda cfg: {"commit": "unit-test"})
    monkeypatch.setattr(launch, "check_tokenizers", lambda cfg: None)
    monkeypatch.setattr(launch.importlib.metadata, "version", lambda name: "unit-test")
    monkeypatch.setattr(launch.tempfile, "mkdtemp", lambda **kw: str(tmp_path / "ray"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2)))
    backend = ModuleType("verl.trainer.main_ppo")
    captured = []

    def run_ppo(native):
        captured.append(native)
        if fail:
            raise RuntimeError("simulated native failure")

    backend.run_ppo = run_ppo
    monkeypatch.setitem(sys.modules, "verl.trainer.main_ppo", backend)
    if fail:
        with pytest.raises(RuntimeError, match="simulated"):
            launch.run(cfg)
    else:
        launch.run(cfg)
    (attempt,) = (Path(cfg.trainer.default_local_dir) / "launches").iterdir()
    assert json.loads((attempt / "execution.json").read_text())["launcher"] == "local"
    assert (attempt / "exit_code").read_text() == ("1\n" if fail else "0\n")
    assert not (attempt / "slurm.txt").exists()
    assert captured[0].ray_kwargs.ray_init._temp_dir == str(tmp_path / "ray")
    assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == "3,7"


def test_wandb_disabled_fails_before_native_launch(configured, monkeypatch):
    cfg = autodl_config(configured)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(launch, "check_native_api", lambda cfg: pytest.fail("Native backend reached"))
    with pytest.raises(ValueError, match="WANDB_MODE=disabled"):
        launch.run(cfg)


def write_metrics(path, maximum=16):
    data = {
        "actor/distillation/loss": -0.5,
        "actor/grad_norm": 0.1,
        "response_length/min": 1,
        "response_length/max": maximum,
        "timing_s/update_weights": 0.2,
    }
    entries = [{"step": step, "data": data.copy()} for step in (1, 2)]
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    return entries


def test_smoke_accepts_negative_loss_and_reports_incomplete_cap_coverage(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write_metrics(path, 12)
    report = check_metrics(path, 16)
    assert report["updates"] == 2 and not report["cap_reached"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("actor/distillation/loss", float("nan")),
        ("actor/distillation/loss", None),
        ("actor/grad_norm", None),
        ("actor/grad_norm", "nan"),
        ("actor/grad_norm", True),
        ("actor/grad_norm", float("inf")),
        ("response_length/max", 17),
        ("timing_s/update_weights", 0),
    ],
)
def test_smoke_rejects_invalid_training_evidence(tmp_path, key, value):
    path = tmp_path / "metrics.jsonl"
    entries = write_metrics(path)
    entries[1]["data"][key] = value
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    with pytest.raises(ValueError):
        check_metrics(path, 16)


def write_tensor(path, dtype, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    if dtype == "BF16":
        data = b"".join(
            struct.pack("<H", struct.unpack("<I", struct.pack("<f", value))[0] >> 16) for value in values
        )
    else:
        data = struct.pack(f"<{len(values)}f", *values)
    header = json.dumps(
        {"model.norm.weight": {"dtype": dtype, "shape": [len(values)], "data_offsets": [0, len(data)]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def test_weight_probe_compares_values_across_bf16_and_fp32(tmp_path):
    original, trained = tmp_path / "original", tmp_path / "trained"
    write_tensor(original / "model.safetensors", "BF16", [1.0, 2.0])
    write_tensor(trained / "model.safetensors", "F32", [1.0, 2.0])
    with pytest.raises(ValueError, match="did not change"):
        check_weights(original, trained)
    write_tensor(trained / "model.safetensors", "F32", [1.001, 2.0])
    assert check_weights(original, trained)["changed"][0]["max_abs_delta"] > 0
    write_tensor(trained / "model.safetensors", "F32", [float("nan"), 2.0])
    with pytest.raises(ValueError, match="Invalid trained"):
        check_weights(original, trained)


def test_asset_guards_preserve_existing_files(tmp_path):
    target = tmp_path / "model"
    target.mkdir()
    keep = target / "keep.txt"
    keep.write_text("existing")
    with pytest.raises(ValueError, match="untracked nonempty"):
        reserve_destination(target, {"revision": "1" * 40})
    assert keep.read_text() == "existing"
    with pytest.raises(ValueError, match="immutable"):
        check_revision("main")


def test_setup_plan_and_real_shell_config_entrypoint(configured, monkeypatch, tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/setup/setup_runtime.sh"), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--torch-backend cu128" in result.stdout
    monkeypatch.setenv("OPD_PYTHON", sys.executable)
    monkeypatch.setenv("OPD_ASSET_ROOT", str(tmp_path))
    monkeypatch.setenv("OPD_OUTPUT_ROOT", str(tmp_path / "outputs"))
    output = tmp_path / "resolved.yaml"
    subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/train/train.sh"),
            "--runtime",
            "autodl_a100",
            "--experiment",
            "experiments/prefix_only.yaml",
            "--dry-run",
            "--write-config",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cfg = OmegaConf.load(output)
    assert cfg.opd.launcher == "local"
    assert cfg.actor_rollout_ref.rollout.response_length == 256
    assert cfg.actor_rollout_ref.model.path.endswith("Qwen3-1.7B")
