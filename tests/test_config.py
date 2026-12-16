import json

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from opd_verl.adapters import ExperimentAdapter, get_adapter, register_adapter
from opd_verl.config import INVARIANTS, ROOT, to_verl_config, validate_config
from opd_verl.launch import check_native_data, prepare_config, run
from opd_verl.rewards import zero_reward


def test_compose_native_defaults(configured):
    validate_config(configured, check_assets=True)
    check_native_data(configured)
    native = to_verl_config(configured)
    assert "paths" not in native and "opd" not in native
    assert native.distillation.distillation_loss.loss_mode == "k1"
    assert native.actor_rollout_ref.rollout.max_model_len == 3073
    assert native.actor_rollout_ref.actor.ppo_mini_batch_size == 64
    assert native.actor_rollout_ref.model.path.endswith("/model")


@pytest.mark.parametrize("key,expected", INVARIANTS.items())
def test_invariants_reject_changes(configured, key, expected):
    value = not expected if isinstance(expected, bool) else "invalid"
    OmegaConf.update(configured, key, value)
    with pytest.raises(ValueError, match="OPD invariant"):
        validate_config(configured)


def test_model_runtime_override_preserves_algorithm(configured):
    # Prefix-only exercise: use this as a reference for a separate test loading the experiment YAML.
    # Check that response_length resolves to L, both contexts fit, and OPD invariants are preserved.
    # Use prepare_config(experiment=...) to cover the actual overlay merge path.
    configured.data.train_batch_size = 8
    configured.data.max_response_length = 64
    configured.actor_rollout_ref.actor.optim.lr = 2e-6
    validate_config(configured)
    assert configured.actor_rollout_ref.rollout.max_model_len == 1089
    assert configured.actor_rollout_ref.actor.ppo_mini_batch_size == 8


def test_vanilla_opd_experiment_config(configured):
    cfg = prepare_config(
        experiment=ROOT / "experiments/vanilla_opd.yaml",
        overrides=[
            f"paths.asset_manifest={configured.paths.asset_manifest}",
            f"paths.asset_root={configured.paths.asset_root}",
            f"paths.output_root={configured.paths.output_root}",
        ],
    )
    assert cfg.data.max_response_length == 2048
    assert cfg.actor_rollout_ref.rollout.response_length == 2048
    assert cfg.data.train_batch_size == 8
    assert cfg.trainer.total_epochs == 1
    assert cfg.trainer.total_training_steps == cfg.trainer.save_freq == 1250
    assert cfg.actor_rollout_ref.actor.checkpoint.save_contents == ["hf_model"]
    assert cfg.trainer.max_actor_ckpt_to_keep == 1
    assert cfg.trainer.logger == ["console", "file", "wandb"]
    assert cfg.paths.run_name == "vanilla-opd-l2048"
    assert cfg.trainer.default_local_dir == f"{configured.paths.output_root}/vanilla-opd-l2048"
    validate_config(cfg, check_assets=True)
    check_native_data(cfg)
    to_verl_config(cfg)


@pytest.mark.parametrize("prefix_length", [128, 256, 512, 1024])
def test_prefix_only_experiment_config(configured, prefix_length):
    overrides = [
        f"paths.asset_manifest={configured.paths.asset_manifest}",
        f"paths.asset_root={configured.paths.asset_root}",
        f"paths.output_root={configured.paths.output_root}",
    ]

    # Test the YAML default for 256 and CLI overrides for other choices.
    if prefix_length != 256:
        overrides.append(f"data.max_response_length={prefix_length}")

    cfg = prepare_config(
        experiment=ROOT / "experiments/prefix_only.yaml",
        overrides=overrides,
    )

    # Check the experiment settings.
    assert cfg.data.train_batch_size == 8
    assert cfg.trainer.total_epochs == 1
    assert cfg.trainer.total_training_steps == cfg.trainer.save_freq == 1250
    assert cfg.actor_rollout_ref.actor.checkpoint.save_contents == ["hf_model"]
    assert cfg.trainer.max_actor_ckpt_to_keep == 1
    assert cfg.trainer.logger == ["console", "file", "wandb"]

    # Check that the selected length reaches the rollout configuration.
    assert cfg.data.max_response_length == prefix_length
    assert cfg.actor_rollout_ref.rollout.response_length == prefix_length

    # Check context capacity for both student and teacher.
    required = cfg.data.max_prompt_length + prefix_length + 1
    teacher = cfg.distillation.teacher_models.teacher_model

    assert cfg.actor_rollout_ref.rollout.max_model_len >= required
    assert teacher.inference.max_model_len >= required

    assert cfg.paths.run_name == f"prefix-only-l{prefix_length}"
    assert cfg.trainer.default_local_dir == f"{configured.paths.output_root}/prefix-only-l{prefix_length}"

    # Validate OPD invariants, asset paths, and conversion to native verl config.
    validate_config(cfg, check_assets=True)
    check_native_data(cfg)
    to_verl_config(cfg)


@pytest.mark.parametrize("rollout_length", [128, 512])
def test_response_budget_mismatch_rejected(configured, rollout_length):
    configured.data.max_response_length = 256
    configured.actor_rollout_ref.rollout.response_length = rollout_length
    with pytest.raises(ValueError, match="rollout.response_length must equal data.max_response_length"):
        validate_config(configured)


def test_models_override_without_manifest(configured, monkeypatch):
    monkeypatch.setenv("OPD_STUDENT_MODEL", configured.actor_rollout_ref.model.path)
    monkeypatch.setenv("OPD_TEACHER_MODEL", configured.distillation.teacher_models.teacher_model.model_path)
    cfg = prepare_config(overrides=["paths.asset_manifest=/does-not-exist.json"])
    assert to_verl_config(cfg).actor_rollout_ref.model.path.endswith("/model")
    monkeypatch.delenv("OPD_STUDENT_MODEL")
    monkeypatch.delenv("OPD_TEACHER_MODEL")
    cfg = prepare_config(
        overrides=[
            "paths.asset_manifest=/does-not-exist.json",
            "actor_rollout_ref.model.path=/explicit-student",
            "distillation.teacher_models.teacher_model.model_path=/explicit-teacher",
        ]
    )
    assert to_verl_config(cfg).actor_rollout_ref.model.path == "/explicit-student"


def test_mini_batch_drift_rejected(configured):
    configured.actor_rollout_ref.actor.ppo_mini_batch_size = 1
    with pytest.raises(ValueError, match="fresh-rollout"):
        validate_config(configured)


def test_typo_rejected():
    with pytest.raises(ConfigKeyError):
        prepare_config(overrides=["distillation.distillation_loss.use_policy_gradent=true"])


def test_adapter_registry_and_contract(configured):
    class Example(ExperimentAdapter):
        def config_patch(self, config):
            return {"trainer": {"logger": ["console"]}}

    register_adapter("unit_example")(Example)
    assert isinstance(get_adapter("unit_example"), Example)
    with pytest.raises(ValueError, match="already registered"):
        register_adapter("unit_example")(Example)
    with pytest.raises(ValueError, match="Unknown adapter"):
        get_adapter("missing")
    assert get_adapter("native").config_patch(configured) == {}


def test_adapter_cannot_bypass_invariants(configured):
    class Bad(ExperimentAdapter):
        def config_patch(self, config):
            return {"distillation": {"distillation_loss": {"use_task_rewards": True}}}

    register_adapter("unit_bad")(Bad)
    with pytest.raises(ValueError, match="use_task_rewards"):
        prepare_config(overrides=["opd.adapter=unit_bad"])


def test_output_containment_and_teacher_context(configured):
    configured.trainer.default_local_dir = str(ROOT / "outputs/test")
    with pytest.raises(ValueError, match="outside"):
        validate_config(configured)
    configured.trainer.default_local_dir = str(configured.paths.output_root) + "/test"
    configured.distillation.teacher_models.teacher_model.inference.max_model_len = 100
    with pytest.raises(ValueError, match="at least"):
        validate_config(configured)


def test_legacy_data_requires_adapter(configured):
    from pathlib import Path

    Path(configured.data.train_files[0]).write_text(json.dumps({"question": "Hi", "answer": "yes"}))
    with pytest.raises(ValueError, match="needs an adapter"):
        check_native_data(configured)


def test_missing_asset_and_slurm_guard(configured, monkeypatch):
    configured.actor_rollout_ref.model.path = "/nonexistent-opd-test"
    with pytest.raises(ValueError, match="Asset does not exist"):
        validate_config(configured, check_assets=True)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="Slurm"):
        run(configured)


def test_neutral_reward():
    assert zero_reward("any", "anything", "reference") == 0.0
