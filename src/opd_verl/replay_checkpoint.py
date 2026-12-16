"""Commit General KL state around verl's unchanged native checkpoint methods.

The native actor still serializes its own model, optimizer, scheduler and RNG;
the native trainer still serializes the math dataloader. A completion marker
covers both of those plus the auxiliary sampler before old checkpoints rotate.
"""

import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path

MARKER = "general_kl_complete.json"
REQUIRED_FILES = {
    "actor/model_world_size_1_rank_0.pt", "actor/optim_world_size_1_rank_0.pt",
    "actor/extra_state_world_size_1_rank_0.pt", "data.pt", "general_kl_state.pt",
}


def atomic_write(path, writer):
    """Publish a small state/metadata file only after flushing its complete contents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_step(path):
    match = re.fullmatch(r"global_step_([0-9]+)", Path(path).name)
    if not match:
        raise ValueError(f"Unexpected checkpoint directory: {path}")
    return int(match[1])


def checkpoint_files(path):
    path = Path(path)
    files = {str(p.relative_to(path)): p.stat().st_size for p in path.rglob("*")
             if p.is_file() and not p.is_symlink() and p.name != MARKER and not p.name.startswith(".")}
    if not REQUIRED_FILES.issubset(files) or any(files[name] <= 0 for name in REQUIRED_FILES):
        raise ValueError(f"Missing/empty native or General KL checkpoint state: {path}")
    return files


def validate_checkpoint(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Checkpoint directory must not be a symbolic link")
    metadata = json.loads((path / MARKER).read_text())
    if metadata.get("version") != 1 or metadata.get("step") != checkpoint_step(path):
        raise ValueError(f"General KL checkpoint completion marker differs: {path}")
    files = checkpoint_files(path)
    if metadata["files"] != files:
        raise ValueError(f"General KL checkpoint file sizes differ: {path}")
    return metadata


def latest_complete(root):
    """Ignore partial saves and a possibly truncated native latest-step pointer."""
    candidates = [p for p in Path(root).glob("global_step_*")
                  if re.fullmatch(r"global_step_[0-9]+", p.name) and not p.is_symlink()
                  and (p / MARKER).is_file()]
    for path in sorted(candidates, key=checkpoint_step, reverse=True):
        try:
            validate_checkpoint(path)
        except (ValueError, OSError, KeyError) as error:
            print(f"[opd checkpoint] skip invalid checkpoint {path}: {error}", flush=True)
            continue
        return path
    if candidates:
        raise ValueError("No valid completed General KL checkpoint; refusing to restart silently")
    return None


def prepare_resume_logging(native, output, attempt):
    """Keep prior metrics and group fresh online attempts without rewinding W&B steps."""
    output, attempt = Path(output), Path(attempt)
    metrics = Path(os.environ.get("VERL_FILE_LOGGER_PATH", output / "metrics.jsonl"))
    if metrics.exists():
        metrics = attempt / "metrics.jsonl"
    os.environ["VERL_FILE_LOGGER_PATH"] = str(metrics)
    variables = native.ray_kwargs.ray_init.runtime_env.env_vars
    mode = variables.get("WANDB_MODE", os.environ.get("WANDB_MODE", "online"))
    receipt = {"metrics": str(metrics)}
    if "wandb" in native.trainer.logger and mode == "online":
        identity = output / "wandb_group.json"
        scope = {"project": native.trainer.project_name, "name": native.trainer.experiment_name,
                 "entity": os.environ.get("WANDB_ENTITY")}
        if identity.exists():
            saved = json.loads(identity.read_text())
            if any(saved.get(key) != value for key, value in scope.items()):
                raise ValueError("W&B resume project/name/entity differs from this run")
        else:
            saved = dict(scope, group=native.trainer.experiment_name)
            atomic_write(identity, lambda handle: handle.write(json.dumps(saved).encode()))
        run_id = uuid.uuid4().hex[:8]
        # A killed run may have logged beyond its last checkpoint. Reusing its
        # W&B ID would drop the recomputed lower steps as nonmonotonic history.
        for key, value in {"WANDB_RUN_ID": run_id, "WANDB_RESUME": "never",
                           "WANDB_RUN_GROUP": saved["group"]}.items():
            os.environ[key] = value
            variables[key] = value
        receipt.update(wandb_run_id=run_id, wandb_group=saved["group"])
    (attempt / "logging.json").write_text(json.dumps(receipt, indent=2) + "\n")


class ReplayCheckpointMixin:
    """Used only in the existing General KL trainer extension, not a new training loop."""

    def _save_checkpoint(self):
        import torch

        root = Path(self.config.trainer.default_local_dir)
        target = root / f"global_step_{self.global_steps}"
        if (target / MARKER).exists():
            raise ValueError(f"Refusing to overwrite an already committed checkpoint: {target}")
        # Do not let actor-only rotation remove the old checkpoint before the
        # driver's math dataloader and auxiliary sampler have also been saved.
        retention = self.config.trainer.max_actor_ckpt_to_keep
        self.config.trainer.max_actor_ckpt_to_keep = None
        try:
            super()._save_checkpoint()
        finally:
            self.config.trainer.max_actor_ckpt_to_keep = retention
        states = self.actor_rollout_wg.replay_state_dict()
        if not isinstance(states, list) or len(states) != 1:
            raise ValueError("General KL checkpoint requires exactly one actor sampler state")
        state = states[0]
        sampler = state["sampler"]
        if sampler is not None and sampler["num_taken"] != self.global_steps * state["options"]["batch_size"]:
            raise ValueError("General KL sampler position differs from the saved optimizer step")
        atomic_write(target / "general_kl_state.pt", lambda handle: torch.save(state, handle))
        metadata = {"version": 1, "step": self.global_steps, "files": checkpoint_files(target)}
        atomic_write(target / MARKER, lambda handle: handle.write(json.dumps(metadata).encode()))
        atomic_write(root / "latest_checkpointed_iteration.txt",
                     lambda handle: handle.write(str(self.global_steps).encode()))
        print(f"[opd checkpoint] committed step={self.global_steps} path={target}", flush=True)
        # At this boundary the new model, optimizer, RNG, math loader and General
        # KL sampler are all committed. Only checkpoint directories rotate.
        for old in root.glob("global_step_*"):
            if (old != target and old.is_dir() and not old.is_symlink()
                    and re.fullmatch(r"global_step_[0-9]+", old.name)):
                shutil.rmtree(old)

    def _load_checkpoint(self):
        import torch

        trainer = self.config.trainer
        mode = trainer.resume_mode
        if mode == "disable":
            return super()._load_checkpoint()
        if mode == "auto":
            selected = latest_complete(trainer.default_local_dir)
            if selected is None:
                # An interrupted first save has no usable state; starting from
                # the original model is explicit and ignores any partial shards.
                print("[opd checkpoint] no completed checkpoint; starting from step 0", flush=True)
                return 0
        else:
            selected = Path(trainer.resume_from_path)
        validate_checkpoint(selected)
        state = torch.load(selected / "general_kl_state.pt", map_location="cpu", weights_only=False)
        sampler = state["sampler"]
        step = checkpoint_step(selected)
        if sampler is not None and sampler["num_taken"] != step * state["options"]["batch_size"]:
            raise ValueError("General KL checkpoint sampler/step mismatch")
        # Restore/validate the custom state as well as the native model, optimizer,
        # scheduler, RNG and math dataloader; native resume_path selects only the
        # committed directory, even if a killed save updated its own pointer.
        self.actor_rollout_wg.load_replay_state_dict(state)
        # Native _load_checkpoint reads this pointer even in resume_path mode.
        # Repair it atomically so an interrupted/truncated write cannot fail its
        # preliminary lookup before it selects our explicit completed path.
        atomic_write(Path(trainer.default_local_dir) / "latest_checkpointed_iteration.txt",
                     lambda handle: handle.write(str(step).encode()))
        previous = trainer.resume_from_path
        trainer.resume_mode, trainer.resume_from_path = "resume_path", str(selected)
        try:
            result = super()._load_checkpoint()
        finally:
            trainer.resume_mode, trainer.resume_from_path = mode, previous
        self._opd_resume_checkpoint = str(selected)
        print(f"[opd checkpoint] resumed step={self.global_steps} path={selected}", flush=True)
        return result
