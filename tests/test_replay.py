"""CPU checks for response supervision and the single combined optimizer update."""

import copy
import hashlib
import json

import pytest
from omegaconf import OmegaConf

from opd_verl.config import ROOT, validate_config
from opd_verl.launch import prepare_config
from opd_verl.replay import ReplaySampler, collate_replay, load_replay, next_token_nll, sft_loss
from opd_verl.replay_runtime import ReplayBackward, engine_replay_batch

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")


def examples():
    return [
        {"prompt_token_ids": [1, 2], "response_token_ids": [3, 0], "finish_reason": "eos"},
        {"prompt_token_ids": [2], "response_token_ids": [4, 3, 0], "finish_reason": "eos"},
    ]


def test_labels_eos_padding_and_first_answer_gradient():
    batch = collate_replay(examples(), pad_token_id=0)
    # EOS and PAD share an ID: only position/length may distinguish them.
    assert batch["labels"].tolist() == [[-100, -100, 3, 0], [-100, 4, 3, 0]]
    logits = torch.zeros(2, 4, 5, requires_grad=True)
    loss = sft_loss(logits, batch["labels"])
    loss.backward()
    assert loss.item() == pytest.approx(torch.log(torch.tensor(5.0)).item())
    assert logits.grad[0, 0].eq(0).all()
    assert logits.grad[0, 1, 3] < 0  # final prompt position predicts first answer
    assert logits.grad[0, 2, 0] < 0  # actual EOS is supervised
    assert logits.grad[:, -1].eq(0).all()


def test_padding_and_jagged_microbatch_normalization_agree():
    rows = examples()
    rows[0]["response_token_ids"] = [3, 0]
    rows[1]["prompt_token_ids"] = [2, 1, 4]
    batch = collate_replay(rows, pad_token_id=0)
    torch.manual_seed(1)
    logits = torch.randn(2, batch["labels"].shape[1], 5, requires_grad=True)
    expected = sft_loss(logits, batch["labels"])
    padded_logits = torch.nn.functional.pad(logits, (0, 0, 0, 3), value=99)
    padded_labels = torch.nn.functional.pad(batch["labels"], (0, 3), value=-100)
    assert torch.allclose(expected, sft_loss(padded_logits, padded_labels))
    count = batch["labels"].ne(-100).sum().item()
    parts = []
    for i, row in enumerate(rows):
        length = len(row["prompt_token_ids"]) + len(row["response_token_ids"])
        probabilities = (
            logits[i, : length - 1]
            .log_softmax(-1)
            .gather(-1, batch["input_ids"][i, 1:length, None])
            .squeeze(-1)
        )
        # Engine's final log probability can predict across a packed boundary.
        probabilities = torch.cat([probabilities, probabilities.new_tensor([-999.0])])
        parts.append(
            next_token_nll(
                probabilities[None], batch["labels"][i, :length].ne(-100)[None], batch_num_tokens=count
            )
        )
    actual = sum(parts)
    assert torch.allclose(actual, expected)
    assert torch.allclose(
        torch.autograd.grad(actual, logits, retain_graph=True)[0], torch.autograd.grad(expected, logits)[0]
    )


def test_no_targets_rejected():
    with pytest.raises(ValueError, match="No supervised"):
        sft_loss(torch.zeros(1, 3, 5), torch.full((1, 3), -100))


def test_fixed_data_checks_and_sampler(tmp_path):
    path = tmp_path / "replay.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in examples()))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = load_replay(path, expected_sha256=digest, max_length=8, vocab_size=5)
    first, second = ReplaySampler(rows, seed=42), ReplaySampler(rows, seed=42)
    assert first.take(7) == second.take(7)
    assert len({tuple(row["prompt_token_ids"]) for row in ReplaySampler(rows, seed=1).take(2)}) == 2
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_replay(path, expected_sha256="0" * 64, max_length=8)
    with pytest.raises(ValueError, match="exceeds"):
        load_replay(path, expected_sha256=digest, max_length=2)
    rows[0]["finish_reason"] = "length"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="complete answers"):
        load_replay(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), max_length=8)


class TinyEngine:
    """Exercise an actual causal model's gradients with native train_batch ordering."""

    def __init__(self):
        self.model = torch.nn.Sequential(torch.nn.Embedding(5, 7), torch.nn.Linear(7, 5))
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.zero_calls = self.step_calls = self.backward_calls = 0

    def optimizer_zero_grad(self):
        self.zero_calls += 1
        self.optimizer.zero_grad()

    def optimizer_step(self):
        self.step_calls += 1
        self.optimizer.step()
        return 0.0

    def is_mp_src_rank_with_outputs(self):
        return True

    def forward_backward_batch(self, batch, loss_function, forward_only=False):
        loss = loss_function(self.model(batch["input_ids"]), batch["labels"])
        if not forward_only:
            loss.backward()
            self.backward_calls += 1
        return {"loss": [loss.item()], "metrics": {}, "model_output": {}}


def pinned_train_batch():
    # Execute the actual pinned upstream optimizer boundary, without importing
    # CUDA-only verl dependencies on macOS. A source change invalidates this test.
    import ast

    path = ROOT / ".deps/verl/verl/workers/engine/base.py"
    tree = ast.parse(path.read_text())
    base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BaseEngine")
    method = next(
        node for node in base.body if isinstance(node, ast.FunctionDef) and node.name == "train_batch"
    )
    method.args.args = [ast.arg(arg=arg.arg) for arg in method.args.args]
    method.returns = None
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = {"maybe_fix_3d_position_ids": lambda data: None}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["train_batch"]


@pytest.mark.parametrize("coefficient", [0.0, 0.3, 1.0])
def test_native_single_step_matches_combined_objective(coefficient):
    torch.manual_seed(42)
    engine = TinyEngine()
    reference = copy.deepcopy(engine.model)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    math = collate_replay(examples()[:1], pad_token_id=0)
    math["loss_mask"] = math["labels"].ne(-100)
    general = collate_replay(examples()[1:], pad_token_id=0)
    general["loss_mask"] = general["labels"].ne(-100)
    # Supply real jagged inputs for runtime batch accounting, while this tiny
    # model test keeps the ordinary padded forward for an independent CE oracle.
    general_nested = engine_replay_batch(examples()[1:], pad_token_id=0, micro_batch_size=1)
    sampled = []

    def sample():
        sampled.append(True)
        return general_nested

    original = engine.forward_backward_batch

    def forward(data, loss_function, forward_only=False):
        if data is general_nested:
            return original(general, loss_function, forward_only)
        return original(data, loss_function, forward_only)

    engine.forward_backward_batch = ReplayBackward(
        forward, sample, lambda logits, labels: coefficient * sft_loss(logits, labels), coefficient
    )
    pinned_train_batch()(engine, math, sft_loss)
    total = sft_loss(reference(math["input_ids"]), math["labels"])
    if coefficient:
        total = total + coefficient * sft_loss(reference(general["input_ids"]), general["labels"])
    total.backward()
    reference_optimizer.step()
    for actual, expected in zip(engine.model.parameters(), reference.parameters(), strict=True):
        assert torch.allclose(actual, expected, atol=1e-7)
    assert engine.zero_calls == engine.step_calls == 1
    assert engine.backward_calls == (2 if coefficient else 1)
    assert bool(sampled) == bool(coefficient)


def test_engine_jagged_layout():
    data = engine_replay_batch(examples(), pad_token_id=0, micro_batch_size=1)
    assert data["input_ids"].values().tolist() == [1, 2, 3, 0, 2, 4, 3, 0]
    assert data["loss_mask"].values().tolist() == [False, False, True, True, False, True, True, True]
    assert data["position_ids"].offsets() is data["input_ids"].offsets()
    import importlib.util

    path = ROOT / ".deps/verl/verl/utils/tensordict_utils.py"
    spec = importlib.util.spec_from_file_location("native_tu", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    # The pinned engine chunks jagged tensors through its own utilities; plain
    # TensorDict slicing is unsupported by torch 2.9's jagged tensor layout.
    chunks = native.chunk_tensordict(data, 2)
    assert chunks[0]["input_ids"].shape[0] == 1
    assert chunks[1]["loss_mask"].values().sum().item() == 3


def replay_config(configured):
    return prepare_config(
        model="qwen3_17b_8b",
        runtime="autodl_a100",
        experiment=ROOT / "experiments/general_replay.yaml",
        overrides=[
            f"paths.asset_manifest={configured.paths.asset_manifest}",
            f"paths.output_root={configured.paths.output_root}",
            "opd.replay.file=/tmp/fixed-replay.jsonl",
            "opd.replay.file_sha256=" + "a" * 64,
            "opd.replay.tokenizer_sha256=" + "b" * 64,
        ],
    )


def test_recipe_preserves_math_budget(configured):
    cfg = replay_config(configured)
    assert cfg.data.train_batch_size == cfg.actor_rollout_ref.actor.ppo_mini_batch_size == 8
    assert cfg.data.max_response_length == 2048
    assert cfg.trainer.total_training_steps == cfg.trainer.save_freq == 1250
    assert cfg.opd.replay.enabled
    assert cfg.opd.replay.batch_size == 2


def test_dry_run_displays_replay_settings(configured, capsys):
    from opd_verl.launch import main

    main(
        [
            "--model",
            "qwen3_17b_8b",
            "--runtime",
            "autodl_a100",
            "--experiment",
            str(ROOT / "experiments/general_replay.yaml"),
            "--dry-run",
            f"paths.asset_manifest={configured.paths.asset_manifest}",
            f"paths.output_root={configured.paths.output_root}",
            "opd.replay.file=/tmp/fixed-replay.jsonl",
            "opd.replay.file_sha256=" + "a" * 64,
            "opd.replay.tokenizer_sha256=" + "b" * 64,
        ]
    )
    output = capsys.readouterr().out
    assert "# opd.replay = " in output
    assert '"coefficient": 0.1' in output


@pytest.mark.parametrize(
    "key,value",
    [
        ("trainer.resume_mode", "auto"),
        ("trainer.n_gpus_per_node", 2),
        ("actor_rollout_ref.actor.use_dynamic_bsz", True),
        ("opd.replay.coefficient", -1),
        ("opd.replay.coefficient", float("nan")),
        ("opd.replay.batch_size", 0),
        ("opd.replay.max_length", 9000),
        ("data.max_response_length", 256),
    ],
)
def test_unsupported_replay_settings_rejected(configured, key, value):
    cfg = replay_config(configured)
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError):
        validate_config(cfg)
