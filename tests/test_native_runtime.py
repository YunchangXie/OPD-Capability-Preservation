"""Exercise actual upstream k1 policy-gradient math; no homemade training implementation."""

import importlib.util

import pytest

pytestmark = [
    pytest.mark.runtime,
    pytest.mark.skipif(importlib.util.find_spec("verl") is None, reason="Pinned runtime not installed"),
]


def test_native_k1_gradient_mask_and_frozen_teacher():
    # Prefix-only: this test checks valid-token gradients, masking, and a frozen teacher.
    # Synthetic tensors cannot verify actual generation stops at L or validate teacher scoring inputs.
    # In a GPU smoke run, check actual response token counts and their alignment with response_mask.
    # Cover early EOS, reaching L, and padding, preserving the correct valid-token range in each case.
    import torch
    from verl.trainer.distillation.losses import distillation_loss
    from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig

    student = torch.tensor([-1.0, -2.0, -3.0, -0.5, -1.5, -3.0], requires_grad=True)
    teacher = torch.tensor([-0.6, -2.2, -3.0, -1.1, -0.4, -3.0], requires_grad=True)
    selected = torch.tensor([0, 1, 3, 4])
    old = student.detach()[selected].reshape(2, 2)
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    data = {
        "prompts": torch.ones(2, 1, dtype=torch.long),
        "responses": torch.ones(2, 2, dtype=torch.long),
        "attention_mask": torch.ones(2, 3, dtype=torch.long),
        "response_mask": mask,
        "old_log_probs": old,
        "teacher_logprobs": teacher.unsqueeze(-1),
        "dp_size": 1,
        "batch_num_tokens": 3,
        "global_batch_size": 2,
    }
    loss_config = DistillationLossConfig(
        loss_mode="k1",
        use_policy_gradient=True,
        use_task_rewards=False,
        topk=None,
        loss_max_clamp=None,
        log_prob_min_clamp=None,
    )
    distillation = DistillationConfig(enabled=False, distillation_loss=loss_config)
    actor = ActorConfig(
        strategy="fsdp", rollout_n=1, ppo_micro_batch_size_per_gpu=1, loss_agg_mode="token-mean"
    )
    loss, _ = distillation_loss(actor, distillation, {"log_probs": student}, data)
    loss.backward()
    expected = torch.zeros_like(student)
    valid = torch.tensor([0, 1, 3])
    expected[valid] = (student.detach()[valid] - teacher.detach()[valid]) / 3
    assert torch.allclose(student.grad, expected, atol=1e-6)
    assert teacher.grad is None
    assert torch.isfinite(loss)


def test_pinned_api_dataclass(configured):
    from opd_verl.launch import check_native_api

    assert check_native_api(configured)["commit"] == "7aed6b230776f963fa09509c10d9c3a767d1102c"
