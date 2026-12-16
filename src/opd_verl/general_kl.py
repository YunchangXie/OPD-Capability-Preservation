"""Full-vocabulary forward KL on the same fixed prefixes as General Replay.

The frozen original student stays on CPU outside its no-grad scoring forward.
Only per-token KL values enter verl's loss interface, never vocabulary tensors.
"""

import time


def forward_kl_tokens(student_logits, reference_logits, mask, *, chunk_size=64):
    """Return one KL(p_original || p_student) per position; mask is already shifted.

    Reference logits may live on CPU. Checkpointing recomputes FP32 softmaxes
    during backward instead of retaining a vocabulary-sized graph per chunk.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    if student_logits.ndim != 2 or reference_logits.shape != student_logits.shape:
        raise ValueError("Expected matching [tokens, vocabulary] logits")
    if mask.shape != student_logits.shape[:1] or mask.dtype != torch.bool:
        raise ValueError("Expected a boolean mask with one entry per logit position")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("KL chunk_size must be a positive integer")
    indices = mask.nonzero().flatten()
    if not indices.numel():
        raise ValueError("No supervised General KL tokens")

    def divergence(student, original):
        log_p = original.detach().to(device=student.device, dtype=torch.float32).log_softmax(-1)
        log_q = student.float().log_softmax(-1)
        return (log_p.exp() * (log_p - log_q)).sum(-1)

    parts = []
    for positions in indices.split(chunk_size):
        student = student_logits.index_select(0, positions)
        original = reference_logits.index_select(0, positions.to(reference_logits.device))
        if torch.is_grad_enabled() and student.requires_grad:
            values = checkpoint(divergence, student, original, use_reentrant=False, preserve_rng_state=False)
        else:
            values = divergence(student, original)
        parts.append(values)
    return torch.zeros(mask.shape, device=student_logits.device, dtype=torch.float32).index_copy(
        0, indices, torch.cat(parts)
    )


class FrozenReference:
    """Lazy local-only loading; no optimizer, generation, or KV cache."""

    def __init__(self, model_path, *, dtype="bfloat16"):
        self.model_path = model_path
        self.dtype = dtype
        self.model = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            self.model_path, local_files_only=True, dtype=getattr(torch, self.dtype),
            attn_implementation="sdpa",
        )
        return model.cpu().eval().requires_grad_(False)

    def logits(self, data, device):
        import torch

        if self.model is None:
            self.model = self._load()
        result = []
        try:
            self.model.to(device)
            print("[opd general_kl] reference=awake", flush=True)
            with torch.no_grad():
                for ids, positions in zip(
                    data["input_ids"].unbind(), data["position_ids"].unbind(), strict=True
                ):
                    ids = ids.unsqueeze(0).to(device)
                    output = self.model(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        position_ids=positions.unsqueeze(0).to(device), use_cache=False,
                    )
                    result.append(output.logits.squeeze(0).detach().cpu())
                    del output
        finally:
            # Also release GPU weights on errors, before the actor optimizer or rollout wakes.
            self.model.cpu()
            print("[opd general_kl] reference=cpu", flush=True)
        return torch.cat(result)


class GeneralKLLoss:
    """Both the native logits callback and its normal scalar-loss callback.

    The native ``distillation_use_topk`` batch flag enables the logits callback;
    here it is only a callback switch: no top-k selection/approximation is used.
    Math batches retain their original flag and native OPD loss function.
    """

    def __init__(self, reference, *, coefficient, chunk_size):
        self.reference = reference
        self.coefficient = coefficient
        self.chunk_size = chunk_size
        self.reference_seconds = 0.0

    def __call__(self, model_output=None, data=None, dp_group=None, *, student_logits=None):
        import torch
        from verl.utils import tensordict_utils as tu
        from verl.utils.metric import AggregationType, Metric

        if student_logits is not None:
            start = time.monotonic()
            original = self.reference.logits(data, student_logits.device)
            self.reference_seconds = time.monotonic() - start
            # No wraparound prediction between jagged rows; include the final answer/EOS target.
            mask = torch.cat([
                torch.cat((row[1:].bool(), torch.zeros(1, dtype=torch.bool, device=row.device)))
                for row in data["loss_mask"].unbind()
            ])
            values = forward_kl_tokens(
                student_logits.squeeze(0), original, mask, chunk_size=self.chunk_size
            )
            return {"general_kl_tokens": values.unsqueeze(0)}

        count = tu.get(data, "batch_num_tokens")
        if count <= 0:
            raise ValueError("No supervised General KL tokens")
        # The callback has already shifted/masked; do not shift these values again.
        values = model_output["general_kl_tokens"].values()
        loss = values.sum() * tu.get(data, "dp_size") / count
        return self.coefficient * loss, {
            "general_kl/loss": Metric(AggregationType.SUM, loss.detach()),
            "general_kl/weighted_loss": Metric(AggregationType.SUM, self.coefficient * loss.detach()),
            "general_kl/response_tokens": Metric(AggregationType.SUM, data["loss_mask"].sum().item()),
            "general_kl/reference_input_tokens": Metric(AggregationType.SUM, values.numel()),
            "general_kl/reference_seconds": Metric(AggregationType.SUM, self.reference_seconds),
        }
