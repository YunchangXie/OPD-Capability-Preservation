"""Single-GPU Ray placement and teacher lifecycle; native training is unchanged.

These adapters run only in the dedicated TaskRunner process. No upstream source
is edited. Student rollout and teacher scoring may stream concurrently within
explicit memory budgets. Both inference engines sleep before actor computation.
"""

import asyncio
import json
from contextlib import contextmanager


def required_gpus(cfg):
    if cfg.opd.resources.gpu_layout == "shared":
        return 1
    return cfg.trainer.n_gpus_per_node + cfg.distillation.n_gpus_per_node


def shared_pool_spec(mapping):
    """All registered roles use a single physical GPU, including teacher sub-pools."""
    return {"global_pool": [1]}, {role: "global_pool" for role in mapping}


def make_shared_pool_manager(mapping):
    from verl.single_controller.ray import ResourcePoolManager

    spec, roles = shared_pool_spec(mapping)
    # Two GPU WorkerGroups (actor and teacher) each request 1/3 of the same
    # bundle. The native hybrid student server reuses the actor's assignment.
    return ResourcePoolManager(resource_pool_spec=spec, mapping=roles, max_colocate_count=3)


class TeacherLifecycle:
    """Idempotent state changes; advance state only after every RPC succeeds."""

    def __init__(self, sleep, wake):
        self._sleep, self._wake = sleep, wake
        self.asleep = False

    def sleep(self):
        if not self.asleep:
            self._sleep()
            self.asleep = True
            print("[opd shared_gpu] teacher=sleep", flush=True)

    def wake(self):
        if self.asleep:
            self._wake()
            self.asleep = False
            print("[opd shared_gpu] teacher=awake", flush=True)


def teacher_lifecycle(manager):
    from verl.utils.ray_utils import auto_await

    replicas = [
        replica for inner in manager.teacher_model_managers.values() for replica in inner.rollout_replicas
    ]
    if len(replicas) != 1:
        raise ValueError("Shared GPU supports exactly one teacher replica")

    @auto_await
    async def sleep():
        # Replica.sleep first drains requests, then invokes vLLM sleep(level=1),
        # which offloads frozen weights and discards its KV cache.
        await asyncio.gather(*[replica.sleep() for replica in replicas])

    @auto_await
    async def wake():
        await asyncio.gather(*[replica.wake_up() for replica in replicas])

    return TeacherLifecycle(sleep, wake)


class SharedCheckpointManager:
    """Coordinate teacher with the native student sleep and weight-sync boundary."""

    def __init__(self, native, teacher):
        self.native, self.teacher = native, teacher

    def __getattr__(self, name):
        return getattr(self.native, name)

    def sleep_replicas(self):
        self.teacher.sleep()
        return self.native.sleep_replicas()

    def update_weights(self, *args, **kwargs):
        # Teacher remains off GPU throughout student parameter materialization,
        # transfer and native actor CPU offload. Only then restore the teacher.
        self.teacher.sleep()
        result = self.native.update_weights(*args, **kwargs)
        self.teacher.wake()
        return result


def worker_gpu_identity(worker):
    import ray

    return {
        "node": ray.get_runtime_context().get_node_id(),
        "gpus": ray.get_runtime_context().get_accelerator_ids().get("GPU", []),
    }


def validate_placement(identities):
    if len(identities) < 2:
        raise ValueError("Need actor and teacher GPU identities")
    locations = {(item["node"], tuple(str(gpu) for gpu in item["gpus"])) for item in identities}
    if len(locations) != 1 or any(len(item["gpus"]) != 1 for item in identities):
        raise ValueError(f"Actor and teacher must share the same physical GPU: {identities}")
    return identities[0]


@contextmanager
def shared_gpu_context(main_ppo, options=None):
    """Select adapted classes only for explicit shared mode, restoring on failure."""
    if not options or options["gpu_layout"] != "shared":
        yield
        return
    import ray
    from verl.experimental import teacher_loop

    original_trainer = main_ppo.RayPPOTrainer
    original_teacher = teacher_loop.MultiTeacherModelManager

    class SleepingTeacherManager(original_teacher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shared_lifecycle = teacher_lifecycle(self)
            # Native initialization constructs teacher before student vLLM.
            # Sleep immediately so the next engine initializes with headroom.
            self.shared_lifecycle.sleep()

    class SharedGPUTrainer(original_trainer):
        def init_workers(self):
            super().init_workers()
            manager = self.teacher_model_manager
            self.checkpoint_manager = SharedCheckpointManager(
                self.checkpoint_manager, manager.shared_lifecycle
            )
            workers = list(self.actor_rollout_wg.workers)
            workers += [
                worker
                for inner in manager.teacher_model_managers.values()
                for replica in inner.rollout_replicas
                for worker in replica.workers
            ]
            identities = ray.get([worker.__ray_call__.remote(worker_gpu_identity) for worker in workers])
            location = validate_placement(identities)
            print("[opd shared_gpu] placement=" + json.dumps(location), flush=True)

        def fit(self):
            try:
                return super().fit()
            finally:
                # Avoid leaving teacher/rollout resident after normal completion
                # or an exception. Preserve the training exception if cleanup fails.
                import sys

                failed = sys.exc_info()[0] is not None
                try:
                    self.checkpoint_manager.sleep_replicas()
                except Exception:
                    if not failed:
                        raise

    main_ppo.RayPPOTrainer = SharedGPUTrainer
    teacher_loop.MultiTeacherModelManager = SleepingTeacherManager
    try:
        yield
    finally:
        main_ppo.RayPPOTrainer = original_trainer
        teacher_loop.MultiTeacherModelManager = original_teacher
