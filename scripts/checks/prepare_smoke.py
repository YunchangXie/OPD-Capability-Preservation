"""Prepare explicit OT3 or synthetic diagnostic data; never modify formal splits."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("ot3", "synthetic"), default="ot3")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--student-model", type=Path)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.output_dir is None:
        if args.source != "synthetic":
            parser.error("--output-dir is required for OT3 diagnostics")
        root = Path(os.environ.get("OPD_OUTPUT_ROOT", Path.home() / ".local/share/opd/outputs/opd_verl"))
        args.output_dir = root / f"smoke-data-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    if args.source == "synthetic":
        args.output_dir.mkdir(parents=True, exist_ok=False)
        rows = [
            {
                "prompt": [{"role": "user", "content": text}],
                "data_source": "opd-smoke",
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {"index": index},
            }
            for index, text in enumerate(("What is one plus one?", "Name one color."))
        ]
        for split in ("train", "validation"):
            (args.output_dir / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(args.output_dir)
        return
    if args.train_file is None or not args.train_file.is_file():
        parser.error(f"OT3 training file is missing: {args.train_file}")
    if args.student_model is None:
        parser.error("--student-model is required for OT3 diagnostics")
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, local_files_only=True)
    candidates = (
        row
        for batch in pq.ParquetFile(args.train_file).iter_batches(batch_size=64)
        for row in batch.to_pylist()
    )
    rows = []
    seen = set()
    for row in candidates:
        messages = row["prompt"]
        identity = json.dumps(messages, sort_keys=True)
        if identity in seen:
            continue
        size = len(
            tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        )
        if size > args.max_prompt_tokens:
            continue
        seen.add(identity)
        rows.append(
            {
                "prompt": messages,
                "data_source": "opd-smoke",
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {
                    "index": len(rows),
                    "diagnostic_only": True,
                    "source_question_id": row["id"],
                },
            }
        )
        if len(rows) == 4:
            break
    if len(rows) != 4:
        raise ValueError("Need four unique eligible diagnostic prompts")
    with args.train_file.open("rb") as source:
        train_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation"):
        (args.output_dir / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "source": "ot3",
                "train_file": str(args.train_file.resolve()),
                "train_sha256": train_sha256,
                "question_ids": [row["extra_info"]["source_question_id"] for row in rows],
                "rows": 4,
                "diagnostic_only": True,
                "validation_disabled": True,
                "max_prompt_tokens": args.max_prompt_tokens,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
