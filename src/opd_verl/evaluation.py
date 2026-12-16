"""Frozen GSM8K validation protocol, separate from OPD training rewards."""

import hashlib
import json
import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

INSTRUCTION = (
    "Solve the math problem. Show a concise calculation. End with #### followed by "
    "the numeric answer, for example: #### 42."
)
NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def parse_answer(text):
    """Match the previous strict scorer: explicit #### or boxed final answers."""
    matches = re.findall(r"####\s*\$?\s*(" + NUMBER + r")(?=\s|$|[.!?])", text)
    if not matches:
        matches = re.findall(r"\\boxed\{\s*\$?\s*(" + NUMBER + r")\s*\}", text)
    if not matches:
        return None
    try:
        return str(Decimal(matches[-1].replace(",", "")).normalize())
    except InvalidOperation:
        return None


def flexible_answer(text):
    normalized = re.sub(r"(####\s*)<\s*(" + NUMBER + r")\s*>", r"\1\2", text)
    answer = parse_answer(normalized)
    if answer is not None:
        return answer
    matches = re.findall(
        r"(?im)^\s*(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*|[:=]\s*)\$?\s*("
        + NUMBER + r")(?=\s|$|[.!?])", text,
    )
    return parse_answer("#### " + matches[-1]) if matches else None


def question_id(text):
    normalized = " ".join(unicodedata.normalize("NFC", text).split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def load_validation(path, *, expected_sha256, samples=256):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("GSM8K validation file hash differs from the frozen protocol")
    rows = [json.loads(line) for line in payload.decode().split("\n") if line.strip()]
    if len(rows) != 256 or len({row['source_index'] for row in rows}) != 256:
        raise ValueError("Expected 256 unique frozen GSM8K validation rows")
    if not 1 <= samples <= 256:
        raise ValueError("Evaluation samples must be in 1..256")
    for row in rows:
        if row["prompt"] != [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": row["question"]},
        ]:
            raise ValueError("Validation prompt differs from the frozen non-thinking protocol")
        if parse_answer(row["answer"]) is None:
            raise ValueError("Missing numeric GSM8K ground truth")
    return rows[:samples]


def accuracy_metrics(records, baseline=None):
    if not records:
        raise ValueError("No validation records")
    n = len(records)
    accuracy = sum(record["correct"] for record in records) / n
    z = 1.96
    center = (accuracy + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    metrics = {
        "eval/accuracy": accuracy,
        "eval/strict_accuracy": sum(record["strict_correct"] for record in records) / n,
        "eval/accuracy_ci_low": center - radius,
        "eval/accuracy_ci_high": center + radius,
        "eval/format_rate": sum(record["strict_format"] for record in records) / n,
        "eval/answer_extraction_rate": sum(record["predicted"] is not None for record in records) / n,
        "eval/mean_response_tokens": sum(record["response_tokens"] for record in records) / n,
        "eval/truncation_rate": sum(record["truncated"] for record in records) / n,
        "eval/num_examples": n,
    }
    if baseline is not None:
        if [row["source_index"] for row in baseline] != [row["source_index"] for row in records]:
            raise ValueError("Validation membership/order changed from the initial evaluation")
        initial = sum(row["correct"] for row in baseline) / n
        metrics.update({
            "eval/initial_student_accuracy": initial,
            "eval/accuracy_delta": accuracy - initial,
            "eval/wrong_to_right": sum(
                not b["correct"] and r["correct"] for b, r in zip(baseline, records, strict=True)),
            "eval/right_to_wrong": sum(
                b["correct"] and not r["correct"] for b, r in zip(baseline, records, strict=True)),
        })
    return metrics


def check_evaluation(run, updates, *, samples=256, cadence=25):
    """Require every expected evaluation and its complete per-question records."""
    run = Path(run)
    expected = {0, updates, *range(cadence, updates + 1, cadence)}
    logs = [run / "metrics.jsonl"]
    for receipt in sorted((run / "launches").glob("*/logging.json")):
        try:
            logs.append(Path(json.loads(receipt.read_text())["metrics"]))
        except (OSError, ValueError, KeyError):
            continue  # A launch killed while recording metadata has no metrics yet.
    evaluations, resume_steps, seen = {}, set(), set()
    for path in logs:
        if path.resolve() in seen or not path.is_file():
            continue
        seen.add(path.resolve())
        entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not entries:
            continue
        start = int(entries[0]["step"])
        # Discard the previous attempt's abandoned trajectory after its recovery
        # point, rather than mixing old future evaluations into the resumed run.
        evaluations = {step: data for step, data in evaluations.items() if step < start}
        resume_steps = {step for step in resume_steps if step < start}
        if start > 0:
            resume_steps.add(start)
        evaluations.update({int(row["step"]): row["data"] for row in entries
                            if "eval/accuracy" in row["data"]})
    expected.update(resume_steps)
    if set(evaluations) != expected:
        raise ValueError("Missing or unexpected scheduled evaluation metrics")
    initial_path = run / "validation/0.jsonl"
    baseline = ([json.loads(line) for line in initial_path.read_text().splitlines() if line.strip()]
                if initial_path.is_file() else None)
    for step in sorted(expected):
        metrics = evaluations[step]
        relative = Path(metrics.get("eval/records_file", f"{step}.jsonl"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Evaluation record path must stay inside the validation directory")
        with (run / "validation" / relative).open() as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        if len(records) != samples or len({row["source_index"] for row in records}) != samples:
            raise ValueError(f"Step {step}: incomplete validation records")
        if baseline is None:
            baseline = records
        calculated = accuracy_metrics(records, baseline)
        for name in ("eval/accuracy", "eval/strict_accuracy", "eval/truncation_rate", "eval/accuracy_delta"):
            value = metrics.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Step {step}: missing/nonfinite evaluation metric {name}")
            if not math.isclose(value, calculated[name], abs_tol=1e-12):
                raise ValueError(f"Step {step}: metrics disagree with stored validation records")
        if metrics.get("eval/num_examples") != samples or metrics.get("eval/response_cap") != 2048:
            raise ValueError(f"Step {step}: incorrect evaluation sample count or response budget")
    return {"rounds": len(expected), "samples_per_round": samples,
            "response_cap": 2048, "final_accuracy": evaluations[updates]["eval/accuracy"],
            "final_strict_accuracy": evaluations[updates]["eval/strict_accuracy"],
            "is_final_test": False}
