"""CPU config/placement/lifecycle checks; no real Ray cluster, CUDA or GPU training."""

import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

from opd_verl.config import ROOT, to_verl_config, validate_config
from opd_verl.launch import check_gpu_resources, prepare_config
from opd_verl.single_gpu_runtime import (
    SharedCheckpointManager,
    TeacherLifecycle,
    required_gpus,
    shared_gpu_context,
    shared_pool_spec,
    validate_placement,
)


def replay_config(configured, tmp_path, shared=True):
    file = tmp_path / "replay.jsonl"
    file.write_text(
        json.dumps({"prompt_token_ids": [1], "response_token_ids": [2, 0], "finish_reason": "eos"}) + "\n"
    )
    return prepare_config(
        model="qwen3_17b_8b",
        runtime="single_80gb" if shared else "autodl_a100",
        experiment=ROOT / "experiments/general_replay.yaml",
        overrides=[
            f"paths.asset_manifest={configured.paths.asset_manifest}",
            f"paths.asset_root={configured.paths.asset_root}",
            f"paths.output_root={configured.paths.output_root}",
            f"opd.replay.file={file}",
            f"opd.replay.file_sha256={hashlib.sha256(file.read_bytes()).hexdigest()}",
            "opd.replay.tokenizer_sha256=" + "a" * 64,
        ],
    )


def test_shared_and_separate_keep_same_objective(configured, tmp_path):
    shared = replay_config(configured, tmp_path)
    separate = replay_config(configured, tmp_path, False)
    validate_config(shared, check_assets=True)
    validate_config(separate, check_assets=True)
    assert required_gpus(shared) == 1 and required_gpus(separate) == 2
    for key in (
        "data.train_batch_size",
        "data.max_response_length",
        "distillation.distillation_loss",
        "opd.replay",
        "trainer.total_training_steps",
        "actor_rollout_ref.actor.optim.lr",
    ):
        assert OmegaConf.select(shared, key) == OmegaConf.select(separate, key)
    native = to_verl_config(shared)
    assert "opd" not in native
    assert native.actor_rollout_ref.actor.fsdp_config.model_dtype == "fp32"
    assert native.actor_rollout_ref.actor.fsdp_config.dtype == "bfloat16"
    spec, mapping = shared_pool_spec({"actor": "old_actor", "teacher": "old_teacher"})
    assert spec == {"global_pool": [1]} and set(mapping.values()) == {"global_pool"}


@pytest.mark.parametrize(
    "key,value",
    [
        ("opd.replay.enabled", False),
        ("trainer.n_gpus_per_node", 2),
        ("distillation.n_gpus_per_node", 2),
        ("actor_rollout_ref.actor.fsdp_config.param_offload", False),
        ("actor_rollout_ref.actor.fsdp_config.optimizer_offload", False),
        ("actor_rollout_ref.rollout.free_cache_engine", False),
        ("distillation.teacher_models.teacher_model.inference.enable_sleep_mode", False),
        ("actor_rollout_ref.rollout.tensor_model_parallel_size", 2),
        ("actor_rollout_ref.rollout.checkpoint_engine.backend", "nccl"),
        ("actor_rollout_ref.rollout.gpu_memory_utilization", 0.6),
        ("opd.resources.gpu_layout", "typo"),
        ("opd.resources.min_gpu_memory_gib", -1),
    ],
)
def test_unsupported_shared_layouts_fail(configured, tmp_path, key, value):
    cfg = replay_config(configured, tmp_path)
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_gpu_visibility_and_size_guards(configured, tmp_path):
    cfg = replay_config(configured, tmp_path)
    cuda = SimpleNamespace(
        device_count=lambda: 1,
        get_device_properties=lambda i: SimpleNamespace(total_memory=80 * 1024**3),
        is_bf16_supported=lambda: True,
    )
    check_gpu_resources(cfg, SimpleNamespace(cuda=cuda))
    cuda.get_device_properties = lambda i: SimpleNamespace(total_memory=40 * 1024**3)
    with pytest.raises(ValueError, match="less memory"):
        check_gpu_resources(cfg, SimpleNamespace(cuda=cuda))
    cuda.device_count = lambda: 2
    with pytest.raises(ValueError, match="exactly one"):
        check_gpu_resources(cfg, SimpleNamespace(cuda=cuda))
    separate = replay_config(configured, tmp_path, False)
    check_gpu_resources(separate, SimpleNamespace(cuda=cuda))
    cuda.device_count = lambda: 1
    with pytest.raises(ValueError, match="requires 2"):
        check_gpu_resources(separate, SimpleNamespace(cuda=cuda))


def test_sleep_before_sync_and_wake_only_after_success():
    events = []
    teacher = TeacherLifecycle(lambda: events.append("teacher sleep"), lambda: events.append("teacher wake"))
    native = SimpleNamespace(
        sleep_replicas=lambda: events.append("student sleep"),
        update_weights=lambda *a, **kw: events.append("student sync"),
    )
    manager = SharedCheckpointManager(native, teacher)
    manager.sleep_replicas()
    manager.update_weights(0)
    assert events == ["teacher sleep", "student sleep", "student sync", "teacher wake"]

    def fail(*args):
        raise RuntimeError("sync failed")

    native.update_weights = fail
    with pytest.raises(RuntimeError, match="sync failed"):
        manager.update_weights(1)
    assert teacher.asleep and events[-1] == "teacher sleep"
    teacher.sleep()  # Idempotent: no extra sleep RPC.
    assert events.count("teacher sleep") == 2


def test_failed_teacher_rpc_does_not_advance_state():
    def fail():
        raise RuntimeError("RPC failed")

    controller = TeacherLifecycle(fail, lambda: None)
    with pytest.raises(RuntimeError):
        controller.sleep()
    assert not controller.asleep


def test_actual_placement_identity_rejects_different_devices():
    a = {"node": "one", "gpus": ["0"]}
    assert validate_placement([a, a]) == a
    for b in ({"node": "one", "gpus": ["1"]}, {"node": "two", "gpus": ["0"]}, {"node": "one", "gpus": []}):
        with pytest.raises(ValueError, match="same physical GPU"):
            validate_placement([a, b])


@pytest.mark.parametrize("fail", [False, True])
def test_adapted_native_initialization_fit_and_restoration(monkeypatch, fail):
    from opd_verl import single_gpu_runtime as runtime

    events = []
    teacher_module = ModuleType("verl.experimental.teacher_loop")
    experimental = ModuleType("verl.experimental")
    experimental.teacher_loop = teacher_module
    monkeypatch.setitem(sys.modules, "verl.experimental", experimental)
    monkeypatch.setitem(sys.modules, "verl.experimental.teacher_loop", teacher_module)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    worker = SimpleNamespace(__ray_call__=SimpleNamespace(remote=lambda f: {"node": "host", "gpus": ["0"]}))

    class Teacher:
        def __init__(self):
            events.append("teacher init")
            self.teacher_model_managers = {
                "default": SimpleNamespace(rollout_replicas=[SimpleNamespace(workers=[worker])])
            }

    teacher_module.MultiTeacherModelManager = Teacher
    monkeypatch.setattr(
        runtime,
        "teacher_lifecycle",
        lambda manager: TeacherLifecycle(
            lambda: events.append("teacher sleep"), lambda: events.append("teacher wake")
        ),
    )

    class NativeTrainer:
        def init_workers(self):
            self.teacher_model_manager = teacher_module.MultiTeacherModelManager()
            assert self.teacher_model_manager.shared_lifecycle.asleep
            events.append("student init")
            self.actor_rollout_wg = SimpleNamespace(workers=[worker])
            self.checkpoint_manager = SimpleNamespace(
                sleep_replicas=lambda: events.append("student sleep"),
                update_weights=lambda *a: events.append("sync"),
            )
            self.checkpoint_manager.sleep_replicas()

        def fit(self):
            self.checkpoint_manager.update_weights(0)
            for step in (1, 2):
                self.checkpoint_manager.sleep_replicas()
                assert self.teacher_model_manager.shared_lifecycle.asleep
                events.append("actor OPD+SFT")
                if fail:
                    raise RuntimeError("native fit failed")
                self.checkpoint_manager.update_weights(step)
            return "completed"

    main = SimpleNamespace(RayPPOTrainer=NativeTrainer)
    try:
        with shared_gpu_context(main, {"gpu_layout": "shared"}):
            trainer = main.RayPPOTrainer()
            trainer.init_workers()
            if fail:
                with pytest.raises(RuntimeError, match="native fit failed"):
                    trainer.fit()
            else:
                assert trainer.fit() == "completed"
                assert events.count("teacher sleep") == 4
                assert events.count("teacher wake") == 3
                assert events.count("actor OPD+SFT") == 2
            assert trainer.teacher_model_manager.shared_lifecycle.asleep
    finally:
        assert main.RayPPOTrainer is NativeTrainer
        assert teacher_module.MultiTeacherModelManager is Teacher
    assert events[:3] == ["teacher init", "teacher sleep", "student init"]
