"""CPU coverage of reorganized entrypoints; no downloads or GPU execution."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

from opd_verl.config import ROOT
from scripts.checks import preflight
from scripts.data.prepare_assets import download


@pytest.mark.parametrize(
    "runtime,layout", [("single_80gb", "shared"), ("autodl_a100", "separate"), ("autodl_v100", "separate")]
)
def test_smoke_dry_run_preserves_replay_recipe(configured, monkeypatch, tmp_path, runtime, layout):
    monkeypatch.setenv("OPD_PYTHON", sys.executable)
    monkeypatch.setenv("OPD_ASSET_ROOT", str(tmp_path / "assets"))
    for key, value in {
        "OPD_REPLAY_FILE": str(tmp_path / "frozen.jsonl"),
        "OPD_REPLAY_SHA256": "a" * 64,
        "OPD_REPLAY_TOKENIZER_SHA256": "b" * 64,
    }.items():
        monkeypatch.setenv(key, value)
    resolved = tmp_path / "resolved.yaml"
    subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/checks/smoke.sh"),
            "--runtime",
            runtime,
            "--dry-run",
            "--write-config",
            str(resolved),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    cfg = OmegaConf.load(resolved)
    assert cfg.opd.resources.gpu_layout == layout
    assert cfg.data.train_batch_size == cfg.actor_rollout_ref.actor.ppo_mini_batch_size == 8
    assert cfg.data.max_prompt_length == 1024 and cfg.data.max_response_length == 2048
    assert cfg.opd.replay.batch_size == 2 and cfg.opd.replay.coefficient == 0.1
    assert cfg.trainer.total_training_steps == cfg.trainer.save_freq == 2
    assert not (tmp_path / "assets").exists()


def test_preflight_failure_records_no_model_or_training(monkeypatch, tmp_path):
    monkeypatch.setattr(preflight.platform, "system", lambda: "Darwin")
    output = tmp_path / "preflight.json"
    with pytest.raises(ValueError, match="Linux"):
        preflight.main(["--runtime", "single_80gb", "--output", str(output)])
    report = json.loads(output.read_text())
    assert not report["success"] and not report["training_started"] and not report["model_weights_loaded"]


@pytest.mark.parametrize("entrypoint,updates", [("train/train.sh", 1250), ("checks/smoke.sh", 2)])
def test_a800_replay_with_online_gsm8k_evaluation(configured, monkeypatch, tmp_path, entrypoint, updates):
    monkeypatch.setenv("OPD_PYTHON", sys.executable)
    monkeypatch.setenv("OPD_ASSET_ROOT", str(tmp_path / "assets"))
    monkeypatch.delenv("OPD_VAL_FILE")
    monkeypatch.setenv("WANDB_MODE", "online")
    for key, value in {
        "OPD_REPLAY_FILE": str(tmp_path / "frozen.jsonl"),
        "OPD_REPLAY_SHA256": "a" * 64,
        "OPD_REPLAY_TOKENIZER_SHA256": "b" * 64,
    }.items():
        monkeypatch.setenv(key, value)
    resolved = tmp_path / "resolved.yaml"
    subprocess.run(
        [
            "bash",
            str(ROOT / "scripts" / entrypoint),
            "--runtime",
            "single_80gb",
            "--experiment",
            str(ROOT / "experiments/general_replay.yaml"),
            "--evaluation",
            "gsm8k_256",
            "--dry-run",
            "--write-config",
            str(resolved),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    cfg = OmegaConf.load(resolved)
    spec = json.loads((ROOT / "environment/gsm8k_validation.lock.json").read_text())
    assert cfg.opd.resources.gpu_layout == "shared"
    assert cfg.opd.evaluation.enabled and cfg.opd.evaluation.samples == 256
    assert cfg.opd.evaluation.file_sha256 == spec["file_sha256"]
    assert cfg.opd.evaluation.response_length == 2048 and cfg.opd.evaluation.concurrency == 8
    assert cfg.data.val_files == [str(tmp_path / "assets/datasets/GSM8K_validation/validation.jsonl")]
    assert cfg.data.val_max_samples == 256 and cfg.data.val_batch_size == 8
    assert cfg.trainer.val_before_train and cfg.trainer.test_freq == 25
    assert cfg.trainer.total_training_steps == updates
    assert cfg.trainer.log_val_generations == 5
    assert cfg.trainer.validation_data_dir == cfg.trainer.default_local_dir + "/validation"
    assert "wandb" in cfg.trainer.logger
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_MODE == "online"
    assert cfg.data.train_batch_size == 8 and cfg.data.max_response_length == 2048
    assert cfg.opd.replay.batch_size == 2 and cfg.opd.replay.coefficient == 0.1
    assert not (tmp_path / "assets").exists()


@pytest.mark.parametrize("tamper", [False, True])
def test_frozen_hf_replay_download_checks_content_and_preserves_model_receipts(monkeypatch, tmp_path, tamper):
    lock = json.loads((ROOT / "environment/colab_assets.lock.json").read_text())
    content = (
        json.dumps({"prompt_token_ids": [1, 2], "response_token_ids": [3, 4], "finish_reason": "eos"}) + "\n"
    ).encode()
    digest = hashlib.sha256(content).hexdigest()
    metadata = {
        "file_sha256": digest,
        "tokenizer_sha256": "b" * 64,
        "count": 1,
        "source_generation": {
            "status": "completed",
            "source_model": lock["models"]["student"],
            "tokenizer_sha256": "b" * 64,
        },
    }
    receipt = {"student": {"path": "existing-student"}, "teacher": {"path": "existing-teacher"}}
    (tmp_path / "assets.json").write_text(json.dumps(receipt))
    calls = []

    def snapshot(repo, **kwargs):
        calls.append((repo, kwargs))
        target = kwargs["local_dir"]
        (target / "replay.jsonl").write_bytes(content + (b" " if tamper else b""))
        (target / "manifest.json").write_text(json.dumps(metadata))

    hub = ModuleType("huggingface_hub")
    hub.HfApi = lambda: object()  # Model/download APIs would fail for this Replay-only request.
    hub.snapshot_download = snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    args = SimpleNamespace(
        asset_root=tmp_path,
        replay_repo="owner/replay",
        replay_revision="c" * 40,
        replay_sha256=digest,
        replay_only=True,
        models_only=False,
        dataset_repo=None,
        dataset_revision=None,
        dry_run=False,
    )
    if tamper:
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            download(args)
        assert json.loads((tmp_path / "assets.json").read_text()) == receipt
    else:
        download(args)
        saved = json.loads((tmp_path / "assets.json").read_text())
        assert saved["student"] == receipt["student"] and saved["teacher"] == receipt["teacher"]
        assert saved["replay"]["file_sha256"] == digest
        assert Path(saved["replay"]["path"]).joinpath("replay.jsonl").read_bytes() == content
    assert len(calls) == 1
    assert calls[0][1]["revision"] == "c" * 40
    assert calls[0][1]["allow_patterns"] == ["manifest.json", "replay.jsonl"]
