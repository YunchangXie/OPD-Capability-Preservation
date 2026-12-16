"""Check real pinned loss functions on CPU, including unequal consecutive batches.

Import-only CUDA/Ray dependencies are bypassed by extracting native function
bodies, as in test_replay_runtime. No production loss wrapper is introduced.
"""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")
from tensordict import TensorDict  # noqa: E402
from tensordict.tensorclass import NonTensorData  # noqa: E402
from test_replay_runtime import UPSTREAM, load_module, method  # noqa: E402


def native_losses(distillation_path=None):
    """Load unchanged native function bodies; replace only import/registry wiring."""
    metric = load_module("normalization_metric", UPSTREAM / "utils/metric/utils.py")
    namespace = {
        "torch": torch,
        "F": torch.nn.functional,
        "tu": load_module("normalization_tu", UPSTREAM / "utils/tensordict_utils.py"),
        "Metric": metric.Metric,
        "AggregationType": metric.AggregationType,
        "AlgoConfig": type("UnusedAlgoConfig", (), {}),
    }
    functional = SimpleNamespace()
    for name in ("masked_sum", "masked_mean"):
        setattr(functional, name, method(UPSTREAM / "utils/torch_functional.py", name, namespace))
    namespace["verl_F"] = functional
    method(UPSTREAM / "workers/utils/padding.py", "no_padding_2_padding", namespace)
    for name in ("agg_loss", "compute_policy_loss_vanilla", "kl_penalty_forward", "kl_penalty"):
        method(UPSTREAM / "trainer/ppo/core_algos.py", name, namespace)
    namespace["get_policy_loss_fn"] = lambda name: namespace["compute_policy_loss_vanilla"]
    source = distillation_path or UPSTREAM / "trainer/distillation/losses.py"
    for name in ("compute_distillation_loss_range", "compute_distillation_loss_reverse_kl_estimator",
                 "distillation_loss"):
        method(source, name, namespace)
    namespace["get_distillation_loss_fn"] = lambda name: namespace[
        "compute_distillation_loss_reverse_kl_estimator"
    ]
    method(UPSTREAM / "workers/utils/losses.py", "ppo_loss", namespace)
    return method(source, "distillation_ppo_loss", namespace)


def loss_configs(use_pg=True):
    actor = OmegaConf.create({
        "global_batch_info": {}, "loss_scale_factor": None, "loss_agg_mode": "token-mean",
        "policy_loss": {"loss_mode": "vanilla"}, "clip_ratio": 0.2,
        "clip_ratio_low": 0.2, "clip_ratio_high": 0.2, "use_kl_loss": False,
    })
    distill = OmegaConf.create({"distillation_loss": {
        "loss_mode": "k1", "global_batch_info": {}, "loss_max_clamp": None,
        "log_prob_min_clamp": None, "use_policy_gradient": use_pg,
        "policy_loss_mode": "vanilla", "use_task_rewards": False,
        "distillation_loss_coef": 1.0, "clip_ratio": 0.2,
        "clip_ratio_low": 0.2, "clip_ratio_high": 0.2,
    }})
    return actor, distill


def batch_gradients(loss_fn, actor, distill, lengths, microbatch):
    """Keep actor metadata between batches; compare against a global-token objective."""
    total = sum(lengths)
    gradients, expected, losses = [], [], []
    deltas = (0.5, -0.25, 0.75, -0.5)
    for start in range(0, len(lengths), microbatch):
        local_lengths = lengths[start:start + microbatch]
        size, width = len(local_lengths), max(local_lengths)
        valid = []
        delta = []
        offset = 0
        for row, length in enumerate(local_lengths):
            # Two prompt tokens: logits at positions 1..length predict the answer.
            valid.extend(range(offset + 1, offset + length + 1))
            delta.extend(deltas[(start + row + t) % len(deltas)] for t in range(length))
            offset += length + 2
        indices = torch.tensor(valid)
        delta = torch.tensor(delta)
        student = torch.full((offset,), -1.0, requires_grad=True)
        teacher = torch.full((offset,), -1.25)
        teacher[indices] = -1.0 - delta
        teacher.requires_grad_(distill.distillation_loss.use_policy_gradient)
        mask = torch.arange(width)[None, :] < torch.tensor(local_lengths)[:, None]
        data = TensorDict({
            "prompts": torch.ones(size, 2, dtype=torch.long),
            "responses": torch.ones(size, width, dtype=torch.long),
            "attention_mask": torch.cat((torch.ones(size, 2, dtype=torch.bool), mask), dim=1),
            "response_mask": mask,
            "old_log_probs": torch.full((size, width), -1.0),
            "advantages": torch.zeros(size, width),
            "teacher_logprobs": teacher[:, None],
            "dp_size": NonTensorData(1), "batch_num_tokens": NonTensorData(total),
            "global_batch_size": NonTensorData(len(lengths)),
        }, batch_size=[])
        loss, _ = loss_fn(actor, distill, model_output={"log_probs": student}, data=data)
        assert torch.isfinite(loss)
        loss.backward()
        assert teacher.grad is None
        unsupervised = torch.ones(offset, dtype=torch.bool)
        unsupervised[indices] = False
        assert torch.equal(student.grad[unsupervised], torch.zeros_like(student.grad[unsupervised]))
        gradients.append(student.grad[indices])
        expected.append(delta / total if distill.distillation_loss.use_policy_gradient
                        else torch.ones_like(delta) / total)
        losses.append(loss.detach())
    expected_loss = sum(
        deltas[(row + t) % len(deltas)] for row, length in enumerate(lengths) for t in range(length)
    ) / total
    return torch.cat(gradients), torch.cat(expected), sum(losses).item(), expected_loss


@pytest.mark.parametrize("use_pg", [True, False])
@pytest.mark.parametrize("microbatch", [1, 2, 8])
def test_native_global_token_loss_and_gradients_across_partitions(use_pg, microbatch):
    loss_fn = native_losses()
    actor, distill = loss_configs(use_pg)
    # No manual metadata prefill: the patched native function must initialize it.
    for lengths in ([2] * 8, [1, 3, 2, 4, 1, 2, 3, 1]):
        gradient, expected, loss, expected_loss = batch_gradients(
            loss_fn, actor, distill, lengths, microbatch
        )
        assert torch.allclose(gradient, expected, atol=1e-7, rtol=1e-6)
        assert loss == pytest.approx(expected_loss, abs=1e-7)
        assert actor.global_batch_info.batch_num_tokens == sum(lengths)


def test_unpatched_pinned_source_reproduces_original_gradient_error(tmp_path):
    import subprocess

    from opd_verl.config import VERL_COMMIT

    baseline = tmp_path / "unpatched_distillation.py"
    baseline.write_bytes(subprocess.check_output([
        "git", "-C", str(UPSTREAM.parent), "show",
        f"{VERL_COMMIT}:verl/trainer/distillation/losses.py",
    ]))
    loss_fn = native_losses(baseline)
    actor, distill = loss_configs()
    gradient, expected, _, _ = batch_gradients(loss_fn, actor, distill, [2] * 8, 1)
    assert torch.allclose(gradient[:2], 8 * expected[:2])
    assert torch.allclose(gradient[2:], expected[2:])
    gradient, expected, _, _ = batch_gradients(loss_fn, actor, distill, [1] * 8, 1)
    assert torch.allclose(gradient[:1], 0.5 * expected[:1])
    assert torch.allclose(gradient[1:], expected[1:])


def test_native_opd_plus_general_kl_matches_one_dense_optimizer_update(tmp_path, monkeypatch):
    import copy
    import hashlib
    import json

    from test_general_kl import TinyReference
    from test_replay_runtime import Tokenizer, make_engine

    from opd_verl.general_kl import FrozenReference
    from opd_verl.replay import collate_replay, tokenizer_fingerprint
    from opd_verl.replay_runtime import engine_replay_batch, install_replay

    torch.manual_seed(91)
    engine, _ = make_engine(monkeypatch, 1)
    expected_model = copy.deepcopy(engine.model)
    teacher = copy.deepcopy(engine.model).eval().requires_grad_(False)
    original = TinyReference(engine.model).eval().requires_grad_(False)
    with torch.no_grad():
        teacher[1].bias.add_(torch.arange(7) * 0.3)
        original.model[1].bias.sub_(torch.arange(7) * 0.2)
    monkeypatch.setattr(FrozenReference, "_load", lambda self: original)
    rows = [
        {"prompt_token_ids": [2], "response_token_ids": [6, 0], "finish_reason": "eos"},
        {"prompt_token_ids": [4, 1], "response_token_ids": [3, 2, 5, 0], "finish_reason": "eos"},
    ]
    path = tmp_path / "general.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    actor_worker = SimpleNamespace(engine=engine, _postprocess_output=lambda output, **kwargs: output)
    coefficient = 0.1
    install_replay(actor_worker, {
        "file": str(path), "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_fingerprint(Tokenizer()), "max_length": 8, "seed": 42,
        "batch_size": 2, "coefficient": coefficient, "loss_type": "forward_kl",
        "reference_model": "frozen-test-model", "kl_chunk_size": 2,
    }, tokenizer=Tokenizer())
    math_rows = [
        {"prompt_token_ids": [1, 2], "response_token_ids": [4, 0]},
        {"prompt_token_ids": [3, 4], "response_token_ids": [5, 6, 0]},
    ]
    batch = engine_replay_batch(math_rows, pad_token_id=0, micro_batch_size=1)
    padded = collate_replay(math_rows, pad_token_id=0)
    lengths = padded["attention_mask"].sum(-1).tolist()

    def all_scores(network):
        logits = network(padded["input_ids"])
        targets = padded["input_ids"].roll(-1, dims=1)
        return logits.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)

    with torch.no_grad():
        old_scores = all_scores(engine.model)
        teacher_scores = all_scores(teacher)
    response_mask = torch.tensor([[True, True, False], [True, True, True]])
    old = torch.zeros(2, 3)
    teacher_response = torch.zeros_like(old)
    for i, row in enumerate(math_rows):
        count = len(row["response_token_ids"])
        old[i, :count] = old_scores[i, 1:1 + count]
        teacher_response[i, :count] = teacher_scores[i, 1:1 + count]
    batch["prompts"] = torch.tensor([row["prompt_token_ids"] for row in math_rows])
    batch["responses"] = torch.tensor([[4, 0, 0], [5, 6, 0]])
    batch["response_mask"] = response_mask
    batch["attention_mask"] = padded["attention_mask"]
    batch["old_log_probs"] = old
    batch["advantages"] = torch.zeros_like(old)
    batch["teacher_logprobs"] = torch.nested.nested_tensor_from_jagged(
        torch.cat([teacher_scores[i, :n, None] for i, n in enumerate(lengths)]),
        offsets=batch["input_ids"].offsets(),
    )
    batch["global_batch_size"] = NonTensorData(2)
    loss_fn = native_losses()
    actor, distill = loss_configs()

    def math_loss(output, data):
        return loss_fn(actor, distill, model_output=output, data=data)

    output = engine.train_batch(batch, math_loss)
    # Independent dense objective: true sampled-token PG plus full-vocabulary KL.
    current = all_scores(expected_model)[:, 1:4]
    advantage = (teacher_response - current.detach()).detach()
    ratio = (current - old).exp()
    math_objective = (-advantage * ratio)[response_mask].mean()
    general = collate_replay(rows, pad_token_id=0)
    reference_logits = original.model(general["input_ids"]).detach()[:, :-1]
    current_logits = expected_model(general["input_ids"])[:, :-1]
    log_p = reference_logits.log_softmax(-1)
    divergences = (log_p.exp() * (log_p - current_logits.log_softmax(-1))).sum(-1)
    mask = general["labels"][:, 1:].ne(-100)
    total = math_objective + coefficient * divergences[mask].mean()
    expected_optimizer = torch.optim.SGD(expected_model.parameters(), lr=0.1)
    total.backward()
    expected_optimizer.step()
    assert engine.step_count == engine.zero_count == 1
    assert sum(output["loss"]) == pytest.approx(total.item(), abs=1e-6)
    for actual, expected in zip(engine.model.parameters(), expected_model.parameters(), strict=True):
        assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-6)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in original.parameters())
