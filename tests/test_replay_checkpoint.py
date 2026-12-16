"""CPU checkpoint/restart and failed-save checks using pinned native trainer methods."""

import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from opd_verl.replay import ReplaySampler
from opd_verl.replay_checkpoint import (
    MARKER,
    ReplayCheckpointMixin,
    latest_complete,
    prepare_resume_logging,
    validate_checkpoint,
)

torch = pytest.importorskip("torch")
from test_replay_runtime import UPSTREAM, method  # noqa: E402


def test_sampler_restores_across_shuffle_boundaries():
    first = ReplaySampler(list(range(200)), seed=42)
    first.take(398)
    saved = first.state_dict()
    expected = first.take(405)
    restored = ReplaySampler(list(range(200)), seed=999)
    restored.load_state_dict(saved)
    assert restored.take(405) == expected
    assert saved["num_taken"] == 398
    assert first.state_dict() == restored.state_dict()


@pytest.mark.parametrize("change", ["size", "duplicate", "count", "random"])
def test_sampler_rejects_invalid_state_without_changing_position(change):
    sampler = ReplaySampler(list(range(5)), seed=42)
    sampler.take(2)
    before = sampler.state_dict()
    invalid = copy.deepcopy(before)
    if change == "size":
        invalid["size"] = 6
    elif change == "duplicate":
        invalid["remaining"] = [1, 1, 1]
    elif change == "count":
        invalid["num_taken"] = -1
    else:
        invalid["random_state"] = (0, (), None)
    with pytest.raises(ValueError):
        sampler.load_state_dict(invalid)
    assert sampler.state_dict() == before


class MathLoader:
    def __init__(self):
        self.position = 0

    def __len__(self):
        return 20

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state):
        self.position = state["position"]


class CPUActor:
    """Small real optimizer/state files; GPU FSDP communication is not emulated."""

    def __init__(self):
        self.model = torch.nn.Linear(2, 1)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.9)
        self.sampler = ReplaySampler(list(range(7)), seed=42)
        self.options = {"batch_size": 2, "file_sha256": "a" * 64, "coefficient": 0.1}
        self.fail_at = None

    def update(self, math_position):
        general = self.sampler.take(2)
        inputs = torch.randn(4, 2)
        loss = (self.model(inputs).square().mean()
                + 0.1 * self.model(torch.tensor([[float(math_position), sum(general)]])).square().mean())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()

    def save_checkpoint(self, local_path, hdfs_path, global_step, max_ckpt_to_keep):
        assert max_ckpt_to_keep is None  # The old complete checkpoint must survive until driver commit.
        path = Path(local_path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "model_world_size_1_rank_0.pt")
        if self.fail_at == "model":
            raise RuntimeError("Injected model-save interruption")
        torch.save(self.optimizer.state_dict(), path / "optim_world_size_1_rank_0.pt")
        torch.save({"rng": torch.get_rng_state(), "scheduler": self.scheduler.state_dict()},
                   path / "extra_state_world_size_1_rank_0.pt")

    def load_checkpoint(self, local_path, del_local_after_load):
        assert not del_local_after_load
        path = Path(local_path)

        def load(name):
            return torch.load(path / name, weights_only=False)

        self.model.load_state_dict(load("model_world_size_1_rank_0.pt"))
        self.optimizer.load_state_dict(load("optim_world_size_1_rank_0.pt"))
        extra = load("extra_state_world_size_1_rank_0.pt")
        self.scheduler.load_state_dict(extra["scheduler"])
        torch.set_rng_state(extra["rng"])

    def replay_state_dict(self):
        if self.fail_at == "sampler":
            raise RuntimeError("Injected sampler-save interruption")
        return [{"options": self.options, "sampler": self.sampler.state_dict()}]

    def load_replay_state_dict(self, state):
        if state["options"] != self.options:
            raise ValueError("Dataset/objective differs")
        self.sampler.load_state_dict(state["sampler"])


def trainer(tmp_path, monkeypatch):
    def mkdir(path):
        Path(path).mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setitem(sys.modules, "verl.utils.fs", SimpleNamespace(local_mkdir_safe=mkdir))
    namespace = {"os": os, "torch": torch, "Role": SimpleNamespace(Critic="critic")}
    manager = UPSTREAM / "utils/checkpoint/checkpoint_manager.py"
    for name in ("get_checkpoint_tracker_filename", "find_latest_ckpt_path"):
        method(manager, name, namespace)
    path = UPSTREAM / "trainer/ppo/ray_trainer.py"

    class Native:
        _save_checkpoint = method(path, "_save_checkpoint", namespace, class_name="RayPPOTrainer")
        _load_checkpoint = method(path, "_load_checkpoint", namespace, class_name="RayPPOTrainer")

    class Trainer(ReplayCheckpointMixin, Native):
        pass

    instance = Trainer()
    instance.config = OmegaConf.create({
        "trainer": {"default_local_dir": str(tmp_path), "default_hdfs_dir": None,
                    "max_actor_ckpt_to_keep": 1, "max_critic_ckpt_to_keep": None,
                    "resume_mode": "auto", "resume_from_path": None, "del_local_ckpt_after_load": False},
        "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": False}}},
    })
    instance.actor_rollout_wg = CPUActor()
    instance.train_dataloader = MathLoader()
    instance.use_critic = False
    instance.global_steps = 0
    return instance


def update(instance, count):
    for _ in range(count):
        instance.actor_rollout_wg.update(instance.train_dataloader.position)
        instance.train_dataloader.position += 1
        instance.global_steps += 1


def assert_nested_equal(actual, expected):
    if isinstance(actual, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        for left, right in zip(actual, expected, strict=True):
            assert_nested_equal(left, right)
    else:
        assert actual == expected


def test_native_checkpoint_restart_matches_uninterrupted_optimizer_and_sampler(tmp_path, monkeypatch):
    torch.manual_seed(91)
    control = trainer(tmp_path, monkeypatch)
    assert control._load_checkpoint() == 0
    update(control, 2)
    control._save_checkpoint()
    assert validate_checkpoint(tmp_path / "global_step_2")["step"] == 2
    update(control, 3)
    expected = copy.deepcopy(control.actor_rollout_wg)
    resumed = trainer(tmp_path, monkeypatch)
    resumed._load_checkpoint()
    assert resumed.global_steps == resumed.train_dataloader.position == 2
    update(resumed, 3)
    assert_nested_equal(resumed.actor_rollout_wg.model.state_dict(), expected.model.state_dict())
    assert_nested_equal(resumed.actor_rollout_wg.optimizer.state_dict(), expected.optimizer.state_dict())
    assert resumed.actor_rollout_wg.scheduler.state_dict() == expected.scheduler.state_dict()
    assert resumed.actor_rollout_wg.sampler.state_dict() == expected.sampler.state_dict()


@pytest.mark.parametrize("failure", ["model", "sampler", "marker"])
@pytest.mark.parametrize("pointer", ["4", "", "interrupted"])
def test_failed_save_keeps_old_complete_checkpoint_and_ignores_bad_latest_pointer(
    tmp_path, monkeypatch, failure, pointer,
):
    import opd_verl.replay_checkpoint as module

    instance = trainer(tmp_path, monkeypatch)
    update(instance, 2)
    instance._save_checkpoint()
    old = tmp_path / "global_step_2"
    update(instance, 2)
    instance.actor_rollout_wg.fail_at = failure
    if failure == "marker":
        real_write = module.atomic_write

        def fail_marker(path, writer):
            if Path(path).name == MARKER:
                raise RuntimeError("Injected completion-marker interruption")
            return real_write(path, writer)

        monkeypatch.setattr(module, "atomic_write", fail_marker)
    with pytest.raises(RuntimeError, match="Injected"):
        instance._save_checkpoint()
    assert instance.config.trainer.max_actor_ckpt_to_keep == 1
    validate_checkpoint(old)
    assert latest_complete(tmp_path) == old
    # Native latest may point at the interrupted save, or be truncated by kill.
    (tmp_path / "latest_checkpointed_iteration.txt").write_text(pointer)
    resumed = trainer(tmp_path, monkeypatch)
    resumed._load_checkpoint()
    assert resumed.global_steps == resumed.train_dataloader.position == 2
    assert resumed.actor_rollout_wg.sampler.num_taken == 4


def test_successful_commit_rotates_only_checkpoint_dirs_and_retains_one(tmp_path, monkeypatch):
    instance = trainer(tmp_path, monkeypatch)
    log = tmp_path / "metrics.jsonl"
    log.write_text("preserve training history\n")
    update(instance, 2)
    instance._save_checkpoint()
    update(instance, 2)
    instance._save_checkpoint()
    assert sorted(p.name for p in tmp_path.glob("global_step_*")) == ["global_step_4"]
    assert latest_complete(tmp_path).name == "global_step_4"
    assert log.read_text() == "preserve training history\n"


def test_explicit_resume_rejects_incomplete_or_changed_dataset(tmp_path, monkeypatch):
    instance = trainer(tmp_path, monkeypatch)
    update(instance, 2)
    instance._save_checkpoint()
    path = tmp_path / "global_step_2"
    resumed = trainer(tmp_path, monkeypatch)
    resumed.config.trainer.resume_mode = "resume_path"
    resumed.config.trainer.resume_from_path = str(path)
    resumed.actor_rollout_wg.options["file_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Dataset"):
        resumed._load_checkpoint()
    (path / "actor/optim_world_size_1_rank_0.pt").unlink()
    with pytest.raises(ValueError, match="Missing"):
        resumed._load_checkpoint()


def test_kill_during_first_save_does_not_load_partial_model(tmp_path, monkeypatch):
    instance = trainer(tmp_path, monkeypatch)
    update(instance, 2)
    instance.actor_rollout_wg.fail_at = "sampler"
    with pytest.raises(RuntimeError, match="Injected"):
        instance._save_checkpoint()
    restarted = trainer(tmp_path, monkeypatch)
    original = copy.deepcopy(restarted.actor_rollout_wg.model.state_dict())
    assert restarted._load_checkpoint() == 0
    assert restarted.global_steps == restarted.train_dataloader.position == 0
    assert restarted.actor_rollout_wg.sampler.num_taken == 0
    assert_nested_equal(restarted.actor_rollout_wg.model.state_dict(), original)


def test_cleanup_failure_leaves_two_valid_checkpoints_and_auto_selects_newest(tmp_path, monkeypatch):
    import opd_verl.replay_checkpoint as module

    instance = trainer(tmp_path, monkeypatch)
    update(instance, 2)
    instance._save_checkpoint()
    update(instance, 2)

    def interrupted_cleanup(path):
        raise OSError("Injected cleanup interruption")

    monkeypatch.setattr(module.shutil, "rmtree", interrupted_cleanup)
    with pytest.raises(OSError, match="Injected"):
        instance._save_checkpoint()
    assert latest_complete(tmp_path).name == "global_step_4"
    validate_checkpoint(tmp_path / "global_step_2")
    resumed = trainer(tmp_path, monkeypatch)
    resumed._load_checkpoint()
    assert resumed.global_steps == resumed.train_dataloader.position == 4


def test_logging_groups_new_online_attempts_and_keeps_existing_metrics(tmp_path, monkeypatch):
    cfg = OmegaConf.create({
        "trainer": {"logger": ["file", "wandb"], "project_name": "test", "experiment_name": "run"},
        "ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": {"WANDB_MODE": "online"}}}},
    })
    for key in ("VERL_FILE_LOGGER_PATH", "WANDB_RUN_ID", "WANDB_RESUME", "WANDB_ENTITY", "WANDB_RUN_GROUP"):
        monkeypatch.setenv(key, "temporary-test-value")
        monkeypatch.delenv(key, raising=False)
    first, second = tmp_path / "launches/1", tmp_path / "launches/2"
    first.mkdir(parents=True)
    second.mkdir()
    prepare_resume_logging(cfg, tmp_path, first)
    saved_id = cfg.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_RUN_ID
    metrics = Path(os.environ["VERL_FILE_LOGGER_PATH"])
    metrics.write_text("old metrics\n")
    prepare_resume_logging(cfg, tmp_path, second)
    new_id = cfg.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_RUN_ID
    assert new_id != saved_id
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_RESUME == "never"
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_RUN_GROUP == "run"
    assert metrics.read_text() == "old metrics\n"
    assert os.environ["VERL_FILE_LOGGER_PATH"] == str(second / "metrics.jsonl")
    assert json.loads((second / "logging.json").read_text())["wandb_run_id"] == new_id
