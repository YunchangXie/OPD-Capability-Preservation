"""Verify upstream patch provenance and safe, repeatable installation on local clones."""

import ast
import hashlib
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from opd_verl import config


def test_patched_loss_is_exact_upstream_fix_and_pins_match(monkeypatch):
    lock = json.loads((config.ROOT / "verl.lock.json").read_text())
    fix = lock["upstream_fixes"][0]
    assert fix["commit"] == "594c51bc04a14d9084218b488c20d6d9ec7a897e"
    patch = (config.ROOT / fix["patch"]).read_bytes()
    assert hashlib.sha256(patch).hexdigest() == fix["patch_sha256"]
    combined = (config.ROOT / lock["patch"]).read_bytes()
    assert hashlib.sha256(combined).hexdigest() == lock["patch_sha256"] == config.VERL_PATCH_SHA256
    source = config.ROOT / ".deps/verl"
    diff = subprocess.check_output(["git", "-C", str(source), "diff", "--no-ext-diff", "--binary", "HEAD"])
    assert diff == combined
    baseline = subprocess.check_output([
        "git", "-C", str(source), "show", f"{config.VERL_COMMIT}:verl/trainer/distillation/losses.py",
    ], text=True)
    added = "\n".join(line[1:] for line in patch.decode().splitlines() if line.startswith("+    "))
    assert added.count("config.global_batch_info[") == 4
    expected = baseline.replace("    if loss_config.use_policy_gradient:\n",
                                added + "\n\n    if loss_config.use_policy_gradient:\n", 1)

    def function(text):
        return next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)
                    and n.name == "distillation_loss")

    actual = (source / "verl/trainer/distillation/losses.py").read_text()
    assert ast.dump(function(actual)) == ast.dump(function(expected))
    # Exercise the real Git/hash guard; only installed-package metadata is supplied here.
    monkeypatch.setattr(config.importlib.metadata, "distribution", lambda name: SimpleNamespace(
        version="0.8.0.dev0",
        read_text=lambda name: json.dumps({"url": source.as_uri(), "dir_info": {"editable": True}}),
    ))
    assert config.verify_runtime_pin()["patch_sha256"] == lock["patch_sha256"]


@pytest.mark.parametrize("initial", ["clean", "schema_only", "patched", "unknown", "tampered_patch"])
def test_installer_handles_known_states_and_preserves_unknown_changes(tmp_path, initial):
    checkout = tmp_path / "project"
    scripts = checkout / "scripts/setup"
    scripts.mkdir(parents=True)
    shutil.copy2(config.ROOT / "scripts/setup/install_verl_patch.sh", scripts)
    shutil.copytree(config.ROOT / "patches", checkout / "patches")
    source = checkout / ".deps/verl"
    source.parent.mkdir()
    subprocess.run(["git", "clone", "--shared", "--quiet", str(config.ROOT / ".deps/verl"), str(source)],
                   check=True, capture_output=True)
    lock = json.loads((config.ROOT / "verl.lock.json").read_text())
    if initial in ("schema_only", "patched"):
        relative = (
            "patches/verl-0.8.0-distillation-schema.patch" if initial == "schema_only" else lock["patch"]
        )
        subprocess.run(["git", "-C", str(source), "apply", str(checkout / relative)], check=True)
    if initial == "unknown":
        target = source / "verl/trainer/distillation/losses.py"
        target.write_text(target.read_text() + "\n# Preserve this user edit.\n")
    if initial == "tampered_patch":
        target = checkout / lock["upstream_fixes"][0]["patch"]
        target.write_text(target.read_text() + "\n# Tampered patch.\n")
    before = subprocess.check_output(["git", "-C", str(source), "diff", "--binary", "HEAD"])
    untouched = source / "user-note.txt"
    untouched.write_text("Preserve this untracked file.\n")
    stub = tmp_path / "uv-stub"
    calls = tmp_path / "install-calls.jsonl"
    stub.write_text("#!/usr/bin/env python3\nimport json, os, sys\n"
                    "with open(os.environ['UV_AUDIT_LOG'], 'a') as f:\n"
                    "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    stub.chmod(0o755)
    env = dict(os.environ, UV_BIN=str(stub), UV_CACHE_DIR=str(tmp_path / "cache"), UV_AUDIT_LOG=str(calls))
    result = subprocess.run(["bash", str(scripts / "install_verl_patch.sh")],
                            env=env, capture_output=True, text=True)
    after = subprocess.check_output(["git", "-C", str(source), "diff", "--no-ext-diff", "--binary", "HEAD"])
    assert untouched.read_text() == "Preserve this untracked file.\n"
    if initial in ("unknown", "tampered_patch"):
        assert result.returncode != 0
        assert after == before
        assert not calls.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert hashlib.sha256(after).hexdigest() == lock["patch_sha256"]
        again = subprocess.run(["bash", str(scripts / "install_verl_patch.sh")],
                               env=env, capture_output=True, text=True)
        assert again.returncode == 0, again.stderr
        assert subprocess.check_output(["git", "-C", str(source), "diff", "--binary", "HEAD"]) == after
        assert len(calls.read_text().splitlines()) == 2
