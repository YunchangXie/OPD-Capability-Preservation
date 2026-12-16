"""Recreate the previous 256-question GSM8K validation split with verified provenance."""

import argparse
import hashlib
import io
import json
import os
import random
from pathlib import Path
from urllib.request import urlopen

from opd_verl.evaluation import INSTRUCTION, load_validation, parse_answer, question_id

ROOT = Path(__file__).resolve().parents[2]


def native_rows(source):
    if len(source) != 7473:
        raise ValueError("Expected the pinned 7,473-row GSM8K main/train split")
    indices = list(range(len(source)))
    random.Random(42).shuffle(indices)
    rows = []
    legacy = []
    for index in indices[512:768]:
        question, answer = source[index]["question"], source[index]["answer"]
        truth = parse_answer(answer)
        if truth is None:
            raise ValueError(f"Missing numeric answer at GSM8K index {index}")
        legacy.append({"source_index": index, "question": question, "answer": answer})
        rows.append({
            "source_index": index, "question": question, "answer": answer,
            "prompt": [{"role": "system", "content": INSTRUCTION},
                       {"role": "user", "content": question}],
            "data_source": "gsm8k_validation",
            "reward_model": {"style": "rule", "ground_truth": truth},
            "extra_info": {"source_index": index, "evaluation_only": True},
        })
    legacy_payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in legacy)
    return rows, hashlib.sha256(legacy_payload.encode()).hexdigest()


def serialize_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                   + "\n" for row in rows).encode()


def validate_disjoint(rows, training_prompts):
    held_out = {question_id(row["question"]) for row in rows}
    overlap = held_out.intersection(
        question_id(message["content"])
        for prompt in training_prompts for message in prompt if message["role"] == "user"
    )
    if overlap:
        raise ValueError(f"OT3 train overlaps {len(overlap)} frozen GSM8K validation questions")


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    assets = Path(os.environ.get("OPD_ASSET_ROOT", Path.home() / ".local/share/opd"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source-parquet", type=Path, help="Use an already downloaded pinned source")
    inputs.add_argument("--prepared-file", type=Path,
                        help="Install a verified prepared file without downloads")
    parser.add_argument("--output-root", type=Path, default=assets / "datasets/GSM8K_validation")
    parser.add_argument("--ot3-train", type=Path, default=assets / "datasets/OT3/train.parquet")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    args = parser.parse_args()
    spec = json.loads((ROOT / "environment/gsm8k_validation.lock.json").read_text())
    if args.prepared_file:
        rows = load_validation(args.prepared_file, expected_sha256=spec["file_sha256"])
        encoded = args.prepared_file.read_bytes()
    else:
        if args.source_parquet:
            payload = args.source_parquet.read_bytes()
        else:
            url = (f"{args.endpoint.rstrip('/')}/datasets/{spec['dataset']}/resolve/"
                   f"{spec['dataset_revision']}/{spec['source_file']}")
            with urlopen(url, timeout=60) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != spec["source_sha256"]:
            raise ValueError("Source Parquet hash differs from the pinned dataset")
        rows, legacy_hash = native_rows(pq.read_table(io.BytesIO(payload)).to_pylist())
        if legacy_hash != spec["legacy_validation_sha256"]:
            raise ValueError("Validation membership/answers differ from the previous experiment")
        encoded = serialize_rows(rows)
    if hashlib.sha256(encoded).hexdigest() != spec["file_sha256"]:
        raise ValueError("Prepared validation payload differs from the frozen protocol")
    training = pq.read_table(args.ot3_train, columns=["prompt"]).to_pylist()
    if len(training) != 10000:
        raise ValueError("Expected the full 10,000-question OT3 train split")
    validate_disjoint(rows, [row["prompt"] for row in training])
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / "validation.jsonl"
    if output.exists() and output.read_bytes() != encoded:
        raise ValueError(f"Refusing to overwrite different validation data: {output}")
    if not output.exists():
        output.write_bytes(encoded)
    manifest = dict(spec, exact_prompt_overlap_with_ot3_train=0,
                    ot3_train_sha256=hashlib.sha256(args.ot3_train.read_bytes()).hexdigest())
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(rows)} verified GSM8K validation questions: {output}")
    print("Matches the previous validation split; no exact normalized prompt overlap with OT3 train.")


if __name__ == "__main__":
    main()
