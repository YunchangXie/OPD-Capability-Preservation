"""KL direction/masking and real pinned-engine gradient accumulation, all on CPU."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from opd_verl.config import ROOT, to_verl_config, validate_config
from opd_verl.general_kl import FrozenReference, forward_kl_tokens
from opd_verl.launch import prepare_config
from opd_verl.replay import collate_replay, next_token_nll, sft_loss, tokenizer_fingerprint
from opd_verl.replay_runtime import engine_replay_batch, install_replay
from scripts.checks import check_smoke

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")

from test_replay_runtime import Tokenizer, make_engine  # noqa: E402


@pytest.mark.parametrize("chunk_size", [1, 3, 64])
def test_forward_kl_direction_mask_and_gradient(chunk_size):
    torch.manual_seed(1)
    student = torch.randn(7, 5, requires_grad=True)
    original = torch.randn(7, 5, requires_grad=True)
    mask = torch.tensor([False, True, True, False, True, False, True])
    actual = forward_kl_tokens(student, original, mask, chunk_size=chunk_size)
    p = original.detach().softmax(-1)
    expected = (p * (p.log() - student.log_softmax(-1))).sum(-1)
    assert torch.allclose(actual[mask], expected[mask], atol=2e-7)
    assert torch.equal(actual[~mask], torch.zeros_like(actual[~mask]))
    actual.sum().backward()
    assert original.grad is None
    assert torch.allclose(student.grad[mask], student.detach().softmax(-1)[mask] - p[mask], atol=2e-7)
    assert torch.equal(student.grad[~mask], torch.zeros_like(student.grad[~mask]))
    # Direction matters: swapping student/reference is a different objective.
    reverse = forward_kl_tokens(original.detach(), student.detach(), mask, chunk_size=chunk_size)
    assert not torch.allclose(reverse[mask], actual[mask])


def test_equal_models_zero_kl_and_gradient():
    student = torch.randn(4, 7, requires_grad=True)
    values = forward_kl_tokens(student, student.detach().clone(), torch.ones(4, dtype=torch.bool))
    assert values.abs().max().item() < 1e-7
    values.sum().backward()
    assert student.grad.abs().max().item() < 1e-7


class TinyReference(torch.nn.Module):
    def __init__(self, model, fail=False):
        super().__init__()
        self.model = copy.deepcopy(model)
        self.fail = fail
        self.inputs = []

    def forward(self, *, input_ids, attention_mask, position_ids, use_cache):
        assert not torch.is_grad_enabled() and not self.training and not use_cache
        assert not any(parameter.requires_grad for parameter in self.parameters())
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        self.inputs.append(input_ids.tolist())
        if self.fail:
            raise RuntimeError("reference failed")
        return SimpleNamespace(logits=self.model(input_ids))


def test_reference_returns_to_cpu_on_failure():
    reference = FrozenReference("unused")
    reference.model = TinyReference(torch.nn.Embedding(7, 7), fail=True).eval().requires_grad_(False)
    batch = engine_replay_batch(
        [{"prompt_token_ids": [1], "response_token_ids": [2, 0]}], pad_token_id=0, micro_batch_size=1
    )
    with pytest.raises(RuntimeError, match="reference failed"):
        reference.logits(batch, "cpu")
    assert all(p.device.type == "cpu" and p.grad is None for p in reference.model.parameters())


def test_reference_loads_real_local_qwen_and_matches_teacher_forced_prefixes(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=7, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=64, attention_dropout=0.0, pad_token_id=0, eos_token_id=0,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(11)
    original = Qwen3ForCausalLM(config).eval()
    original.save_pretrained(tmp_path)
    rows = [
        {"prompt_token_ids": [1], "response_token_ids": [2, 0]},
        {"prompt_token_ids": [3, 4], "response_token_ids": [5, 6, 0]},
    ]
    batch = engine_replay_batch(rows, pad_token_id=0, micro_batch_size=1)
    reference = FrozenReference(str(tmp_path), dtype="float32")
    actual = reference.logits(batch, "cpu")
    padded = collate_replay(rows, pad_token_id=0)
    with torch.no_grad():
        expected = original(
            input_ids=padded["input_ids"], attention_mask=padded["attention_mask"], use_cache=False
        ).logits
    expected = torch.cat([expected[0, :3], expected[1, :5]])
    assert torch.allclose(actual, expected, atol=1e-6)
    assert not actual.requires_grad
    assert all(p.device.type == "cpu" and not p.requires_grad for p in reference.model.parameters())


@pytest.mark.parametrize("microbatch", [1, 2])
def test_kl_uses_pinned_callback_and_single_combined_optimizer_step(tmp_path, monkeypatch, microbatch):
    torch.manual_seed(31)
    engine, native_tu = make_engine(monkeypatch, microbatch)
    frozen_model = TinyReference(engine.model).eval().requires_grad_(False)
    frozen_weights = [parameter.clone() for parameter in frozen_model.parameters()]
    loads = []
    # Nonzero KL is needed to test accumulated gradients, not just a zero regularizer.
    with torch.no_grad():
        engine.model[1].bias.add_(torch.arange(7) * 0.2)
    expected_model = copy.deepcopy(engine.model)
    optimizer = torch.optim.SGD(expected_model.parameters(), lr=0.1)
    def load(self):
        loads.append(self.model_path)
        return frozen_model

    monkeypatch.setattr(FrozenReference, "_load", load)
    rows = [
        {"prompt_token_ids": [2], "response_token_ids": [6, 0], "finish_reason": "eos"},
        {"prompt_token_ids": [4, 1], "response_token_ids": [3, 2, 5, 0], "finish_reason": "eos"},
    ]
    file = tmp_path / "replay.jsonl"
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    actor = SimpleNamespace(engine=engine, _postprocess_output=lambda output, **kwargs: (output, kwargs))
    options = {
        "file": str(file), "file_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_fingerprint(Tokenizer()), "max_length": 8, "seed": 42,
        "batch_size": 2, "coefficient": 0.3, "loss_type": "forward_kl",
        "reference_model": "original-local-checkpoint", "kl_chunk_size": 1,
    }
    install_replay(actor, options, tokenizer=Tokenizer())
    math_rows = [{"prompt_token_ids": [1, 2], "response_token_ids": [4, 0]}]
    math = engine_replay_batch(math_rows, pad_token_id=0, micro_batch_size=1)

    def math_loss(output, data):
        return next_token_nll(
            output["log_probs"], data["loss_mask"], batch_num_tokens=native_tu.get(data, "batch_num_tokens")
        ), {}

    output = engine.train_batch(math, math_loss)
    math_batch = collate_replay(math_rows, pad_token_id=0)
    expected = sft_loss(expected_model(math_batch["input_ids"]), math_batch["labels"])
    general = collate_replay(rows, pad_token_id=0)
    # Independent dense reference expression, including every answer token and EOS.
    original_logits = frozen_model.model(general["input_ids"]).detach()[:, :-1]
    current_logits = expected_model(general["input_ids"])[:, :-1]
    log_p = original_logits.log_softmax(-1)
    kl = (log_p.exp() * (log_p - current_logits.log_softmax(-1))).sum(-1)
    mask = general["labels"][:, 1:].ne(-100)
    expected = expected + options["coefficient"] * kl[mask].mean()
    expected.backward()
    optimizer.step()
    assert engine.step_count == engine.zero_count == 1
    for actual, wanted in zip(engine.model.parameters(), expected_model.parameters(), strict=True):
        assert torch.allclose(actual, wanted, atol=1e-7)
    assert all(p.grad is None and p.device.type == "cpu" for p in frozen_model.parameters())
    assert sum(output["loss"]) == pytest.approx(expected.item(), abs=1e-6)
    assert "replay/sft_loss" not in output["metrics"]
    assert sum(m.aggregate() for m in output["metrics"]["general_kl/response_tokens"]) == 6
    actor._postprocess_output(
        output, global_token_num=[4], delta_time=1.0, forward_only=False, images_seqlens=None
    )
    assert output["metrics"]["general_kl/response_token_fraction"] == [6 / 8]
    scoring_calls = len(frozen_model.inputs)
    engine.forward_backward_batch(math, math_loss, forward_only=True)
    assert len(frozen_model.inputs) == scoring_calls  # No auxiliary branch during inference.
    engine.train_batch(math, math_loss)
    assert engine.step_count == engine.zero_count == 2
    assert len(loads) == 1  # Original weights persist, never refreshed from the updated actor.
    for before, after in zip(frozen_weights, frozen_model.parameters(), strict=True):
        assert torch.equal(before, after) and after.grad is None


def kl_config(configured, *, runtime="single_80gb", overrides=()):
    return prepare_config(
        model="qwen3_17b_8b", runtime=runtime, experiment=ROOT / "experiments/general_kl.yaml",
        overrides=[
            f"paths.asset_manifest={configured.paths.asset_manifest}",
            f"paths.asset_root={configured.paths.asset_root}",
            "opd.replay.file=/tmp/replay.jsonl", "opd.replay.file_sha256=" + "a" * 64,
            "opd.replay.tokenizer_sha256=" + "b" * 64, *overrides,
        ],
    )


@pytest.mark.parametrize("runtime", ["single_80gb", "autodl_a100"])
def test_kl_config_keeps_math_and_fixed_data_settings(configured, runtime):
    cfg = kl_config(configured, runtime=runtime)
    validate_config(cfg)
    assert cfg.opd.replay.loss_type == "forward_kl"
    assert cfg.opd.replay.reference_model == cfg.paths.student_model
    assert cfg.data.train_batch_size == 8 and cfg.opd.replay.batch_size == 2
    assert cfg.trainer.total_training_steps == 1250
    assert cfg.trainer.save_freq == 200 and cfg.trainer.max_actor_ckpt_to_keep == 1
    assert cfg.trainer.resume_mode == "auto"
    assert cfg.actor_rollout_ref.actor.checkpoint.save_contents == ["model", "optimizer", "extra", "hf_model"]
    assert cfg.actor_rollout_ref.actor.checkpoint.load_contents == ["model", "optimizer", "extra"]
    assert "opd" not in to_verl_config(cfg)


@pytest.mark.parametrize("override", [
    "actor_rollout_ref.actor.checkpoint.save_contents=[hf_model]",
    "actor_rollout_ref.actor.checkpoint.load_contents=[model]",
    "actor_rollout_ref.actor.checkpoint.async_save=true",
    "trainer.del_local_ckpt_after_load=true", "trainer.max_actor_ckpt_to_keep=2",
    "trainer.save_freq=0", "trainer.resume_mode=resume_path",
])
def test_general_kl_rejects_incomplete_resume_configuration(configured, override):
    with pytest.raises(ValueError):
        kl_config(configured, overrides=[override])


@pytest.mark.parametrize("key,value", [
    ("opd.replay.loss_type", "typo"),
    ("opd.replay.reference_model", None),
    ("opd.replay.kl_chunk_size", 0),
    ("opd.replay.kl_chunk_size", True),
    ("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu", 2),
    ("actor_rollout_ref.actor.use_torch_compile", True),
    ("actor_rollout_ref.model.use_liger", True),
])
def test_invalid_kl_configuration_rejected(configured, key, value):
    cfg = kl_config(configured)
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_v100_kl_is_explicitly_unsupported(configured):
    with pytest.raises(ValueError, match="not V100"):
        validate_config(kl_config(configured, runtime="autodl_v100"))


def test_zero_coefficient_does_not_load_reference(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Reference must not be loaded")

    monkeypatch.setattr(FrozenReference, "_load", unexpected)
    # install_replay imports the native metric module, so use the same native CPU fixture.
    engine, _ = make_engine(monkeypatch, 1)
    original = engine.forward_backward_batch
    install_replay(SimpleNamespace(engine=engine), {"loss_type": "forward_kl", "coefficient": 0},
                   tokenizer=Tokenizer())
    assert engine.forward_backward_batch == original


def test_tokenizer_preflight_checks_the_frozen_reference(configured, monkeypatch, tmp_path):
    from opd_verl.launch import check_tokenizers

    file = tmp_path / "replay.jsonl"
    file.write_text(json.dumps({
        "prompt_token_ids": [1], "response_token_ids": [2, 0], "finish_reason": "eos",
    }) + "\n")
    cfg = kl_config(configured, overrides=[
        f"opd.replay.file={file}", f"opd.replay.file_sha256={hashlib.sha256(file.read_bytes()).hexdigest()}",
        f"opd.replay.tokenizer_sha256={tokenizer_fingerprint(Tokenizer())}",
        "opd.replay.reference_model=/frozen-original",
    ])
    import transformers

    paths = []
    monkeypatch.setattr(Tokenizer, "bos_token_id", None, raising=False)
    bad_reference = Tokenizer()
    bad_reference.chat_template = "different-template"

    def tokenizer(path, **kwargs):
        assert kwargs == {"local_files_only": True}
        paths.append(path)
        return bad_reference if path == "/frozen-original" else Tokenizer()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: SimpleNamespace(
        vocab_size=7, max_position_embeddings=4096
    ))
    with pytest.raises(ValueError, match="reference tokenizer/template"):
        check_tokenizers(cfg)
    assert "/frozen-original" in paths
    bad_reference.chat_template = Tokenizer.chat_template
    check_tokenizers(cfg)


def kl_smoke(tmp_path, monkeypatch):
    run = tmp_path / "run"
    attempt = run / "launches/one"
    attempt.mkdir(parents=True)
    (attempt / "exit_code").write_text("0\n")
    options = {
        "enabled": True, "loss_type": "forward_kl", "file_sha256": "a" * 64,
        "coefficient": 0.1, "reference_model": "/original", "kl_chunk_size": 64,
        "tokenizer_sha256": "b" * 64,
    }
    cfg = OmegaConf.create({
        "trainer": {"total_training_steps": 2}, "data": {"max_response_length": 2048},
        "opd": {"replay": options, "resources": {"gpu_layout": "separate"}},
        "actor_rollout_ref": {"model": {"path": "/original"}},
    })
    OmegaConf.save(cfg, attempt / "resolved.yaml")
    (attempt / "replay.json").write_text(json.dumps(options))
    (attempt / "reference.json").write_text(json.dumps({
        "model_path": "/original", "tokenizer_sha256": "b" * 64,
        "direction": "original||current", "temperature": 1.0, "vocabulary": "full",
        "positions": "response", "normalization": "batch_response_tokens",
    }))
    records = [{"step": step, "data": {
        "actor/distillation/loss": 0.2, "actor/grad_norm": 1.0,
        "response_length/max": 2048, "response_length/min": 1, "timing_s/update_weights": 0.1,
        "actor/general_kl/loss": 0.02, "actor/general_kl/weighted_loss": 0.002,
        "actor/general_kl/response_tokens": 10, "actor/general_kl/reference_input_tokens": 20,
        "actor/general_kl/reference_seconds": 0.01,
    }} for step in (1, 2)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    log = tmp_path / "train.log"
    log.write_text("[opd general_kl] reference=awake\n[opd general_kl] reference=cpu\n" * 2)
    log.with_suffix(".log.exit_code").write_text("0\n")
    monkeypatch.setattr(check_smoke, "check_weights", lambda *args: {"sampled_tensors": 16})
    return run, log, records


def test_kl_smoke_verifies_objective_and_lifecycle(tmp_path, monkeypatch):
    run, log, _ = kl_smoke(tmp_path, monkeypatch)
    result = check_smoke.verify_smoke(run, log_path=log)
    assert result["general_kl_checked"] and result["replay_checked"]
    assert result["metrics"]["updates"] == 2


@pytest.mark.parametrize("failure", [
    "weighted_loss", "reference_seconds", "sft", "lifecycle", "receipt", "direction",
])
def test_kl_smoke_rejects_incomplete_or_wrong_objective(tmp_path, monkeypatch, failure):
    run, log, records = kl_smoke(tmp_path, monkeypatch)
    if failure == "lifecycle":
        log.write_text("")
    elif failure == "receipt":
        path = run / "launches/one/replay.json"
        receipt = json.loads(path.read_text())
        receipt["reference_model"] = "/wrong-model"
        path.write_text(json.dumps(receipt))
    elif failure == "direction":
        path = run / "launches/one/reference.json"
        reference = json.loads(path.read_text())
        reference["direction"] = "current||original"
        path.write_text(json.dumps(reference))
    else:
        key = "actor/replay/sft_loss" if failure == "sft" else f"actor/general_kl/{failure}"
        records[0]["data"][key] = 1.0 if failure == "sft" else 0.0
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError):
        check_smoke.verify_smoke(run, log_path=log)
