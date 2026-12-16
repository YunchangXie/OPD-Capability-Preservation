import json

import pytest


@pytest.fixture
def configured(tmp_path, monkeypatch):
    from opd_verl.launch import prepare_config

    model = tmp_path / "model"
    model.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"student": {"path": str(model)}, "teacher": {"path": str(model)}}))
    data = tmp_path / "train.jsonl"
    data.write_text(
        json.dumps({"prompt": [{"role": "user", "content": "Hi"}], "reward_model": {"ground_truth": ""}})
        + "\n"
    )
    for key in (
        "OPD_STUDENT_MODEL",
        "OPD_TEACHER_MODEL",
        "OPD_ASSET_ROOT",
        "OPD_OUTPUT_ROOT",
        "OPD_RUN_NAME",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPD_TRAIN_FILE", str(data))
    monkeypatch.setenv("OPD_VAL_FILE", str(data))
    cfg = prepare_config(
        overrides=[
            f"paths.asset_manifest={manifest}",
            f"paths.asset_root={tmp_path}",
            f"paths.output_root={tmp_path}/outputs",
            "paths.run_name=test",
        ]
    )
    return cfg
