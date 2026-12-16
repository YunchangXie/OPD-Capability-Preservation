"""Fixed original-student responses and response-only, token-mean SFT.

The learning primitives here do not import Ray or verl. Labels retain input
positions; sft_loss shifts once so the last prompt logit predicts the first
response token. Runtime integration lives in replay_runtime.py.
"""

import hashlib
import json
import random
import re
from pathlib import Path


def tokenizer_fingerprint(tokenizer):
    payload = {
        "vocab": tokenizer.get_vocab(),
        "chat_template": tokenizer.chat_template,
        "special_tokens": tokenizer.special_tokens_map,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_replay(path, *, expected_sha256, max_length, vocab_size=None, stop_token_ids=None):
    """Read already generated token pairs; never generate, truncate, or add EOS."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Replay requires an explicit lowercase SHA256")
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Replay file SHA256 mismatch")
    rows, seen = [], set()
    for line_number, line in enumerate(content.decode().splitlines(), 1):
        try:
            row = json.loads(line)
            for field in ("prompt_token_ids", "response_token_ids"):
                tokens = row[field]
                if (
                    not isinstance(tokens, list)
                    or not tokens
                    or any(
                        type(token) is not int
                        or token < 0
                        or (vocab_size is not None and token >= vocab_size)
                        for token in tokens
                    )
                ):
                    raise ValueError(f"Invalid {field}")
            if len(row["prompt_token_ids"]) + len(row["response_token_ids"]) > max_length:
                raise ValueError("Replay sequence exceeds max_length; truncation is not implicit")
            if row.get("finish_reason") != "eos":
                raise ValueError("Replay requires complete answers with finish_reason=eos")
            response = row["response_token_ids"]
            if len(response) < 2 or (
                "response" in row and (not isinstance(row["response"], str) or not row["response"].strip())
            ):
                raise ValueError("Empty replay answer")
            if stop_token_ids is not None and (
                response[-1] not in stop_token_ids or any(token in stop_token_ids for token in response[:-1])
            ):
                raise ValueError("Invalid EOS/stop position in replay answer")
            key = tuple(row["prompt_token_ids"])
            if key in seen:
                raise ValueError("Duplicate replay prompt")
            seen.add(key)
            rows.append(row)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Replay line {line_number}: {error}") from error
    if not rows:
        raise ValueError("Replay dataset is empty")
    return rows


def collate_replay(rows, *, pad_token_id):
    """Right pad inputs; mask prompt/padding labels by position, never token ID."""
    import torch

    if not rows:
        raise ValueError("Replay batch is empty")
    lengths = [len(row["prompt_token_ids"]) + len(row["response_token_ids"]) for row in rows]
    inputs = torch.full((len(rows), max(lengths)), pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, -100)
    for index, row in enumerate(rows):
        prompt, response = row["prompt_token_ids"], row["response_token_ids"]
        if not prompt or not response:
            raise ValueError("Prompt and response must both be nonempty")
        end = lengths[index]
        inputs[index, :end] = torch.tensor(prompt + response)
        attention[index, :end] = 1
        labels[index, len(prompt) : end] = torch.tensor(response)
    return {"input_ids": inputs, "attention_mask": attention, "labels": labels}


def sft_loss(logits, labels):
    """Standalone exercise: raw [B,T,V] logits and unshifted [B,T] labels."""
    import torch.nn.functional as functional

    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B,T,V] and labels [B,T]")
    targets = labels[:, 1:]
    count = targets.ne(-100).sum()
    if count.item() == 0:
        raise ValueError("No supervised next-token targets")
    return (
        functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        / count
    )


def next_token_nll(log_probs, loss_mask, *, batch_num_tokens, dp_size=1):
    """Runtime equivalent for verl's jagged next-token log-probabilities.

    Each row's final logit is excluded: the engine rolls input IDs across packed
    sequence boundaries, and that boundary prediction is never a valid target.
    The engine supplies the full replay batch denominator, including across
    microbatches. It must not be replaced by the current microbatch token count.
    """
    if batch_num_tokens <= 0:
        raise ValueError("No supervised replay tokens")
    total = None
    for probabilities, mask in zip(log_probs.unbind(), loss_mask.unbind(), strict=True):
        part = -probabilities[:-1].float().masked_select(mask[1:].bool()).sum()
        total = part if total is None else total + part
    if total is None:
        raise ValueError("Replay batch is empty")
    return total * dp_size / batch_num_tokens


class ReplaySampler:
    """Shuffle without replacement, cycle independently of the math epoch."""

    def __init__(self, rows, *, seed):
        if not rows:
            raise ValueError("Replay dataset is empty")
        self.rows = rows
        self.random = random.Random(seed)
        self.remaining = []
        self.num_taken = 0

    def take(self, size):
        result = []
        for _ in range(size):
            if not self.remaining:
                self.remaining = list(range(len(self.rows)))
                self.random.shuffle(self.remaining)
            result.append(self.rows[self.remaining.pop()])
            self.num_taken += 1
        return result

    def state_dict(self):
        return {"version": 1, "size": len(self.rows), "remaining": list(self.remaining),
                "random_state": self.random.getstate(), "num_taken": self.num_taken}

    def load_state_dict(self, state):
        if state.get("version") != 1 or state.get("size") != len(self.rows):
            raise ValueError("Replay sampler checkpoint version/dataset size differs")
        remaining, count = state["remaining"], state["num_taken"]
        if (not isinstance(remaining, list) or any(type(i) is not int for i in remaining)
                or len(set(remaining)) != len(remaining)
                or any(not 0 <= i < len(self.rows) for i in remaining)
                or type(count) is not int or count < 0
                or len(remaining) != (-count) % len(self.rows)):
            raise ValueError("Invalid Replay sampler checkpoint position")
        restored = random.Random()
        restored.setstate(state["random_state"])
        self.random, self.remaining, self.num_taken = restored, list(remaining), count
