"""Validate the published summaries and optionally check the prepared benchmark inputs."""

import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory containing the four prepared JSONL files")
    args = parser.parse_args()
    with (HERE / "scores.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    scores = {row["model"]: row for row in rows}
    names = {"Qwen3-1.7B", "vanilla", "prefix", "general_replay", "general_kl"}
    if set(scores) != names or len(rows) != len(names):
        raise ValueError("Expected exactly one row per model")

    record = json.loads((HERE / "general_kl.json").read_text())
    for task, count, column in [
        ("gsm8k", 1319, "gsm8k_pct"),
        ("math500", 500, "math500_pct"),
        ("ifeval", 541, "ifeval_strict_prompt_pct"),
        ("mmlu", 2000, "mmlu_2000_pct"),
    ]:
        entry = record["benchmarks"][task]
        summary = entry["summary"]
        key = "strict_prompt_accuracy" if task == "ifeval" else "accuracy"
        actual = f"{summary[key] * 100:.2f}"
        if (
            actual != scores["general_kl"][column]
            or summary["completed"] != count
            or summary["total"] != count
        ):
            raise ValueError(f"Inconsistent General KL summary for {task}")
        if args.data_dir:
            data = (args.data_dir / f"{task}.jsonl").read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["dataset_sha256"] or len(data.splitlines()) != count:
                raise ValueError(f"Prepared data mismatch for {task}")
        print(f"General KL | {task:8} | {actual}% | {count} examples")

    for model, reference in [
        ("general_replay", "Qwen3-1.7B"),
        ("general_replay", "vanilla"),
        ("prefix", "vanilla"),
    ]:
        for task in ("gsm8k", "math500"):
            key = f"{task}_pct"
            delta = Decimal(scores[model][key]) - Decimal(scores[reference][key])
            print(f"{model} vs {reference} | {task} | {delta:+.2f} pp")


if __name__ == "__main__":
    main()
