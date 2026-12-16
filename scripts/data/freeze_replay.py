"""Freeze audited original-student answers and print the training configuration.

Use --approved-ids for an explicit JSON list of manually accepted sample IDs.
Incomplete answers cause an error unless --drop-incomplete is explicitly chosen.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from opd_verl.replay import load_replay, tokenizer_fingerprint


def freeze_replay(source, destination, *, tokenizer, max_length, approved_ids=None, drop_incomplete=False):
    source, destination = Path(source), Path(destination)
    metadata = json.loads((source.parent / "generation.json").read_text())
    if metadata["status"] != "completed" or not metadata.get("source_model", {}).get("revision"):
        raise ValueError("Require a completed generation and original-student provenance")
    if tokenizer_fingerprint(tokenizer) != metadata["tokenizer_sha256"]:
        raise ValueError("Tokenizer/template changed since generation")
    rows, rejected = [], []
    stop_ids = {tokenizer.eos_token_id, tokenizer.get_vocab().get("<|endoftext|>")}
    seen_ids = set()
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if row["id"] in seen_ids:
            raise ValueError("Duplicate response ID")
        seen_ids.add(row["id"])
        if approved_ids is not None and row["id"] not in approved_ids:
            rejected.append({"id": row["id"], "reason": "not_approved"})
            continue
        if (
            row.get("finish_reason") != "eos"
            or not row.get("response_token_ids")
            or row["response_token_ids"][-1] not in stop_ids
        ):
            if not drop_incomplete:
                raise ValueError(f"Incomplete answer {row['id']}; audit or explicitly --drop-incomplete")
            rejected.append({"id": row["id"], "reason": "incomplete"})
            continue
        rows.append(row)
    if approved_ids is not None and approved_ids - seen_ids:
        raise ValueError("Approved IDs contain samples absent from generation")
    if len(seen_ids) != metadata["count"]:
        raise ValueError("Generation count differs from response records")
    if destination.exists():
        raise ValueError("Refusing to overwrite a frozen replay directory")
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    digest = hashlib.sha256(content).hexdigest()
    # Validate before creating the immutable destination. Failed input must not
    # leave a partially prepared dataset that can be mistaken for frozen data.
    with tempfile.TemporaryDirectory(prefix="opd-replay-check-") as temporary:
        staged = Path(temporary) / "replay.jsonl"
        staged.write_bytes(content)
        load_replay(
            staged,
            expected_sha256=digest,
            max_length=max_length,
            vocab_size=max(tokenizer.get_vocab().values()) + 1,
            stop_token_ids=stop_ids,
        )
    manifest = {
        "schema_version": 1,
        "file_sha256": digest,
        "tokenizer_sha256": metadata["tokenizer_sha256"],
        "source_generation": metadata,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "max_length": max_length,
        "count": len(rows),
        "rejected": rejected,
        "drop_incomplete": drop_incomplete,
        "approved_ids": sorted(approved_ids) if approved_ids is not None else None,
    }
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "replay.jsonl"
    path.write_bytes(content)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return path, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Generated responses.jsonl")
    parser.add_argument("--model", type=Path, required=True, help="Same original student tokenizer")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--approved-ids", type=Path)
    parser.add_argument("--drop-incomplete", action="store_true")
    parser.add_argument("--max-length", type=int, default=3072)
    args = parser.parse_args(argv)
    from opd_verl.config import ROOT

    if args.output_dir.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Replay outputs must live outside the source repository")
    from transformers import AutoTokenizer

    approved = None
    if args.approved_ids:
        values = json.loads(args.approved_ids.read_text())
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ValueError("Approved IDs must be a JSON list of strings")
        approved = set(values)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    path, manifest = freeze_replay(
        args.input,
        args.output_dir,
        tokenizer=tokenizer,
        max_length=args.max_length,
        approved_ids=approved,
        drop_incomplete=args.drop_incomplete,
    )
    print(
        json.dumps(
            {
                "opd.replay.file": str(path.resolve()),
                "opd.replay.file_sha256": manifest["file_sha256"],
                "opd.replay.tokenizer_sha256": manifest["tokenizer_sha256"],
                "opd.replay.max_length": args.max_length,
                "accepted": manifest["count"],
                "rejected": len(manifest["rejected"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
