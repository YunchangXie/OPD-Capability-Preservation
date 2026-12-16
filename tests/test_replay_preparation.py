import hashlib
import json

import pytest

from opd_verl.replay import tokenizer_fingerprint
from scripts.data.freeze_replay import freeze_replay
from scripts.data.generate_replay import load_prompts


class Tokenizer:
    eos_token_id = 0
    chat_template = "test-template"
    special_tokens_map = {"eos_token": "eos"}

    def get_vocab(self):
        return {"eos": 0, "prompt": 1, "answer": 2, "other": 3}

    def convert_tokens_to_ids(self, token):
        return None


def generated(tmp_path):
    source = tmp_path / "responses.jsonl"
    rows = [
        {"id": "a", "prompt_token_ids": [1], "response_token_ids": [2, 0], "finish_reason": "eos"},
        {"id": "b", "prompt_token_ids": [3], "response_token_ids": [2], "finish_reason": "length"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "generation.json").write_text(
        json.dumps(
            {
                "source_model": {"repo_id": "original", "revision": "immutable"},
                "status": "completed",
                "count": 2,
                "tokenizer_sha256": tokenizer_fingerprint(Tokenizer()),
            }
        )
    )
    return source


def test_preparation_requires_explicit_filtering_and_preserves_tokens(tmp_path):
    source = generated(tmp_path)
    destination = tmp_path / "frozen"
    with pytest.raises(ValueError, match="Incomplete"):
        freeze_replay(source, destination, tokenizer=Tokenizer(), max_length=8)
    assert not destination.exists()
    path, manifest = freeze_replay(
        source, destination, tokenizer=Tokenizer(), max_length=8, drop_incomplete=True
    )
    assert manifest["count"] == 1
    assert manifest["rejected"] == [{"id": "b", "reason": "incomplete"}]
    assert json.loads(path.read_text())["response_token_ids"] == [2, 0]
    assert manifest["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="overwrite"):
        freeze_replay(source, destination, tokenizer=Tokenizer(), max_length=8, drop_incomplete=True)


def test_approved_ids_and_no_partial_output_on_invalid_data(tmp_path):
    source = generated(tmp_path)
    path, manifest = freeze_replay(
        source, tmp_path / "approved", tokenizer=Tokenizer(), max_length=8, approved_ids={"a"}
    )
    assert manifest["rejected"][0]["reason"] == "not_approved"
    assert json.loads(path.read_text())["id"] == "a"
    with pytest.raises(ValueError, match="exceeds"):
        freeze_replay(source, tmp_path / "bad", tokenizer=Tokenizer(), max_length=2, approved_ids={"a"})
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="absent"):
        freeze_replay(
            source, tmp_path / "unknown", tokenizer=Tokenizer(), max_length=8, approved_ids={"missing"}
        )


def test_prompts_do_not_include_external_assistant_answers(tmp_path):
    path = tmp_path / "prompts.jsonl"
    row = {"prompt": [{"role": "system", "content": "Style"}, {"role": "user", "content": "Question"}]}
    path.write_text(json.dumps(row) + "\n")
    assert load_prompts(path)[0]["prompt"] == row["prompt"]
    row["prompt"].append({"role": "assistant", "content": "External answer"})
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="before the first assistant"):
        load_prompts(path)


def test_real_offline_generation_then_freeze(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer as Backend
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from scripts.data.generate_replay import main

    vocabulary = {"eos": 0, "unk": 1, "Question": 2, "assistant": 3, "answer": 4, "other": 5}
    backend = Backend(WordLevel(vocabulary, unk_token="unk"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="unk", eos_token="eos", pad_token="eos"
    )
    tokenizer.chat_template = "{{ messages[0]['content'] }} assistant"
    model_dir = tmp_path / "original"
    tokenizer.save_pretrained(model_dir)
    torch.manual_seed(42)
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=6,
            n_positions=16,
            n_embd=8,
            n_layer=1,
            n_head=1,
            eos_token_id=0,
            pad_token_id=0,
            bos_token_id=1,
        )
    )
    model.generation_config.min_new_tokens = 1
    model.generation_config.suppress_tokens = [1]  # avoid an invisible UNK-only answer
    model.generation_config.forced_eos_token_id = 0
    model.save_pretrained(model_dir)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        json.dumps({"id": "example", "prompt": [{"role": "user", "content": "Question"}]}) + "\n"
    )
    destination = tmp_path / "generated"
    main(
        [
            "--prompts",
            str(prompts),
            "--model",
            str(model_dir),
            "--source-repo",
            "local/tiny-original",
            "--source-revision",
            "0" * 40,
            "--output-dir",
            str(destination),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--max-prompt-length",
            "8",
            "--max-new-tokens",
            "2",
        ]
    )
    row = json.loads((destination / "responses.jsonl").read_text())
    assert row["finish_reason"] == "eos"
    assert row["response_token_ids"][-1] == 0
    assert len(row["response_token_ids"]) == 2
    path, manifest = freeze_replay(
        destination / "responses.jsonl", tmp_path / "frozen", tokenizer=tokenizer, max_length=16
    )
    assert manifest["count"] == 1
    assert json.loads(path.read_text())["prompt_token_ids"] == row["prompt_token_ids"]
