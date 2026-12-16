"""Add fixed-prefix SFT or forward-KL backward before the native engine's single step.

Only the pinned single-actor-GPU FSDP path is supported initially. No upstream
files are modified. Math teacher scoring, OPD loss, clipping, optimizer, scheduler
and rollout synchronization continue to use the existing native implementation.
"""

import time
from itertools import accumulate

from .replay import ReplaySampler, collate_replay, load_replay, next_token_nll, tokenizer_fingerprint


def engine_replay_batch(rows, *, pad_token_id, micro_batch_size):
    import torch
    from tensordict import TensorDict
    from tensordict.tensorclass import NonTensorData

    batch = collate_replay(rows, pad_token_id=pad_token_id)
    inputs, labels, attention = (batch[key] for key in ("input_ids", "labels", "attention_mask"))
    lengths = attention.sum(-1).tolist()
    # Share offsets for all jagged fields, as required by TensorDict indexing.
    offsets = torch.tensor([0] + list(accumulate(lengths)), dtype=torch.long)

    def jagged(values):
        return torch.nested.nested_tensor_from_jagged(torch.cat(values), offsets)

    data = TensorDict(
        {
            "input_ids": jagged([inputs[i, :n] for i, n in enumerate(lengths)]),
            "position_ids": jagged([torch.arange(n) for n in lengths]),
            "loss_mask": jagged([labels[i, :n].ne(-100) for i, n in enumerate(lengths)]),
        },
        batch_size=[len(rows)],
    )
    for key, value in {
        "temperature": 1.0,
        "pad_token_id": pad_token_id,
        "use_remove_padding": False,
        "use_dynamic_bsz": False,
        "micro_batch_size_per_gpu": micro_batch_size,
        "use_fused_kernels": False,
        "calculate_entropy": False,
        "distillation_use_topk": False,
    }.items():
        data[key] = NonTensorData(value)
    return data


class ReplayBackward:
    """Wrap only forward/backward; native train_batch owns zero_grad and step."""

    def __init__(self, forward_backward, sample_batch, replay_loss, coefficient, metric_prefix="replay"):
        self.original = forward_backward
        self.sample_batch = sample_batch
        self.replay_loss = replay_loss
        self.coefficient = coefficient
        self.metric_prefix = metric_prefix
        self.last_input_lengths = []
        self.last_response_tokens = 0
        self.last_math_response_tokens = 0

    def __call__(self, data, loss_function, forward_only=False):
        self.last_input_lengths = []
        self.last_response_tokens = 0
        self.last_math_response_tokens = int(data["loss_mask"].sum().item()) if not forward_only else 0
        output = self.original(data, loss_function, forward_only=forward_only)
        if forward_only or self.coefficient == 0:
            return output
        start = time.monotonic()
        replay = self.sample_batch()
        self.last_input_lengths = replay["input_ids"].offsets().diff().tolist()
        self.last_response_tokens = int(replay["loss_mask"].sum().item())
        auxiliary = self.original(replay, self.replay_loss, forward_only=False)
        output["loss"] = list(output["loss"]) + list(auxiliary["loss"])
        output["metrics"].update(auxiliary["metrics"])
        output["metrics"][f"{self.metric_prefix}/seconds"] = [time.monotonic() - start]
        return output


def install_replay(actor, options, *, tokenizer):
    """Install on a freshly initialized native TrainingWorker, in its Ray process."""
    from verl.utils import tensordict_utils as tu
    from verl.utils.metric import AggregationType, Metric

    engine = actor.engine
    actor._opd_replay_sampler = None
    loss_type = options.get("loss_type", "sft")
    if loss_type not in ("sft", "forward_kl"):
        raise ValueError(f"Unknown general auxiliary loss: {loss_type}")
    metric_prefix = "general_kl" if loss_type == "forward_kl" else "replay"
    if engine.get_data_parallel_size() != 1:
        raise ValueError("General replay currently requires one actor data-parallel rank")
    if options["coefficient"] == 0:
        return
    if tokenizer_fingerprint(tokenizer) != options["tokenizer_sha256"]:
        raise ValueError("Replay tokenizer/template differs from the training student")
    rows = load_replay(
        options["file"],
        expected_sha256=options["file_sha256"],
        max_length=options["max_length"],
        vocab_size=max(tokenizer.get_vocab().values()) + 1,
        stop_token_ids={tokenizer.eos_token_id, tokenizer.get_vocab().get("<|endoftext|>")},
    )
    sampler = ReplaySampler(rows, seed=options["seed"])
    actor._opd_replay_sampler = sampler

    def sample_batch():
        batch = engine_replay_batch(
            sampler.take(options["batch_size"]),
            pad_token_id=tokenizer.pad_token_id,
            micro_batch_size=engine.engine_config.micro_batch_size_per_gpu,
        )
        if loss_type == "forward_kl":
            # Native callback access to full logits, not mathematical top-k distillation.
            tu.assign_non_tensor(batch, distillation_use_topk=True)
        return batch

    def replay_loss(model_output, data, dp_group=None):
        loss = next_token_nll(
            model_output["log_probs"],
            data["loss_mask"],
            batch_num_tokens=tu.get(data, "batch_num_tokens"),
            dp_size=tu.get(data, "dp_size"),
        )
        return options["coefficient"] * loss, {
            "replay/sft_loss": Metric(AggregationType.SUM, loss.detach()),
            "replay/weighted_sft_loss": Metric(AggregationType.SUM, options["coefficient"] * loss.detach()),
            "replay/response_tokens": Metric(AggregationType.SUM, data["loss_mask"].sum().item()),
            "replay/input_tokens": Metric(AggregationType.SUM, model_output["log_probs"].numel()),
        }

    if loss_type == "forward_kl":
        from .general_kl import FrozenReference, GeneralKLLoss

        replay_loss = GeneralKLLoss(
            FrozenReference(options["reference_model"]), coefficient=options["coefficient"],
            chunk_size=options["kl_chunk_size"],
        )
    backward = ReplayBackward(
        engine.forward_backward_batch, sample_batch, replay_loss, options["coefficient"], metric_prefix
    )
    engine.forward_backward_batch = backward
    original_postprocess = actor._postprocess_output

    def postprocess(output, *, global_token_num, delta_time, forward_only, images_seqlens):
        # Native MFU must account for both forwards/backwards, not just math tokens.
        if not forward_only and global_token_num is not None:
            global_token_num = list(global_token_num) + backward.last_input_lengths
            math_tokens = sum(global_token_num) - sum(backward.last_input_lengths)
            output["metrics"][f"{metric_prefix}/input_token_fraction"] = [
                sum(backward.last_input_lengths) / max(sum(global_token_num), 1)
            ]
            output["metrics"][f"{metric_prefix}/math_input_tokens"] = [math_tokens]
            output["metrics"][f"{metric_prefix}/response_token_fraction"] = [
                backward.last_response_tokens
                / max(backward.last_math_response_tokens + backward.last_response_tokens, 1)
            ]
            if loss_type == "forward_kl":
                # Native MFU estimates actor forward/backward only, not the frozen reference forward.
                output["metrics"]["general_kl/native_mfu_excludes_reference"] = [1.0]
        return original_postprocess(
            output,
            global_token_num=global_token_num,
            delta_time=delta_time,
            forward_only=forward_only,
            images_seqlens=images_seqlens,
        )

    actor._postprocess_output = postprocess


def make_task_runner(options, evaluation_options=None, resource_options=None):
    """Compose replay and optional existing GSM8K validation in one TaskRunner."""
    import ray
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.trainer import main_ppo
    from verl.trainer.ppo.ray_trainer import Role
    from verl.workers.engine_workers import ActorRolloutRefWorker

    class ReplayWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def replay_state_dict(self):
            sampler = self.actor._opd_replay_sampler
            return {"options": options, "sampler": sampler.state_dict() if sampler is not None else None}

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def load_replay_state_dict(self, state):
            if state["options"] != options:
                raise ValueError("General KL checkpoint dataset/objective options differ")
            sampler = self.actor._opd_replay_sampler
            if sampler is None:
                if state["sampler"] is not None:
                    raise ValueError("Unexpected enabled sampler in a zero-coefficient checkpoint")
            else:
                sampler.load_state_dict(state["sampler"])

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def init_model(self):
            if resource_options and resource_options.get("device_profile") == "v100_32gb":
                from .v100_runtime import apply_v100_worker_compatibility

                apply_v100_worker_compatibility()
            super().init_model()
            if self._is_actor:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self.config.model.path, local_files_only=True)
                install_replay(self.actor, options, tokenizer=tokenizer)

    class ReplayTaskRunner(main_ppo.TaskRunner):
        def init_resource_pool_mgr(self, config):
            if resource_options and resource_options["gpu_layout"] == "shared":
                from .single_gpu_runtime import make_shared_pool_manager

                return make_shared_pool_manager(self.mapping)
            return super().init_resource_pool_mgr(config)

        def add_actor_rollout_worker(self, config):
            _, group = super().add_actor_rollout_worker(config)
            for role in (Role.ActorRollout, Role.ActorRolloutRef):
                if role in self.role_worker_mapping:
                    self.role_worker_mapping[role] = ray.remote(ReplayWorker)
            return ReplayWorker, group

        def run(self, config):
            from .single_gpu_runtime import shared_gpu_context

            with shared_gpu_context(main_ppo, resource_options):
                return self._run_with_evaluation(config)

        def _run_with_evaluation(self, config):
            checkpointed = (options.get("loss_type") == "forward_kl"
                            and {"model", "optimizer", "extra"}.issubset(
                                config.actor_rollout_ref.actor.checkpoint.save_contents))
            if not evaluation_options and not checkpointed:
                return super().run(config)
            from .evaluation_runtime import fit_with_explicit_tracking, run_validation

            original = main_ppo.RayPPOTrainer
            base = original
            if checkpointed:
                from .replay_checkpoint import ReplayCheckpointMixin

                class CheckpointTrainer(ReplayCheckpointMixin, original):
                    pass

                base = CheckpointTrainer

            class ReplayEvaluationTrainer(base):
                def fit(self):
                    if evaluation_options:
                        return fit_with_explicit_tracking(super().fit)
                    return super().fit()

                def _validate(self, merged=False):
                    if not evaluation_options:
                        return super()._validate(merged=merged)
                    if merged:
                        raise ValueError("Merged validation is unsupported")
                    return run_validation(self, evaluation_options)

            main_ppo.RayPPOTrainer = ReplayEvaluationTrainer
            try:
                return super().run(config)
            finally:
                main_ppo.RayPPOTrainer = original

    return ray.remote(num_cpus=1)(ReplayTaskRunner)
