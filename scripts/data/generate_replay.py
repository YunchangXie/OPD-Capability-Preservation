"""Generate one fixed answer per preselected general prompt, using the original student.

Input JSONL: {"id": "...", "prompt": [{"role": "user", "content": "..."}]}.
No dataset is downloaded or selected here. CUDA execution needs an explicit
launcher; this command never submits jobs or changes an existing allocation.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from opd_verl.replay import tokenizer_fingerprint


def load_prompts(path):
    rows, seen = [], set()
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        messages = row["prompt"]
        if (
            not isinstance(messages, list)
            or not messages
            or messages[-1].get("role") != "user"
            or any(
                message.get("role") not in ("system", "user") or not isinstance(message.get("content"), str)
                for message in messages
            )
        ):
            raise ValueError("Expected system/user messages before the first assistant answer")
        key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        if key in seen:
            raise ValueError("Duplicate prompt")
        seen.add(key)
        row["id"] = str(row.get("id", hashlib.sha256(key.encode()).hexdigest()))
        rows.append(row)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Empty prompts or duplicate IDs")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local ORIGINAL student snapshot")
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--source-revision", required=True, help="Immutable original model revision")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
    parser.add_argument("--launcher", choices=("slurm", "local"), default="slurm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args(argv)
    if min(args.max_prompt_length, args.max_new_tokens) < 1:
        parser.error("Token budgets must be positive")
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        parser.error("source-revision must be an immutable 40-character commit SHA")
    from opd_verl.config import ROOT

    if args.output_dir.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Replay outputs must live outside the source repository")
    if args.output_dir.exists():
        parser.error("Refusing to overwrite an existing generation directory")
    if args.device == "cuda":
        from omegaconf import OmegaConf

        from opd_verl.launch import check_execution_environment

        check_execution_environment(OmegaConf.create({"opd": {"launcher": args.launcher}}))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = load_prompts(args.prompts)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokens = [
        tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        for row in prompts
    ]
    if any(not prompt or len(prompt) > args.max_prompt_length for prompt in tokens):
        raise ValueError("Overlong/empty prompt; filter before generation, never silently truncate")
    dtype = getattr(torch, args.dtype)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(args.device)
        .eval()
    )
    if max(map(len, tokens)) + args.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Requested generation exceeds model context")
    stop_ids = model.generation_config.eos_token_id
    stop_ids = [stop_ids] if isinstance(stop_ids, int) else list(stop_ids)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "source_model": {
            "repo_id": args.source_repo,
            "revision": args.source_revision,
            "local_path": str(args.model.resolve()),
        },
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "generation": {
            "enable_thinking": False,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "dtype": args.dtype,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "max_prompt_length": args.max_prompt_length,
        },
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "base_generation_config": model.generation_config.to_dict(),
        "status": "running",
        "count": 0,
    }
    manifest = args.output_dir / "generation.json"
    manifest.write_text(json.dumps(metadata, indent=2))
    try:
        with (args.output_dir / "responses.jsonl").open("x") as handle, torch.inference_mode():
            for row, prompt in zip(prompts, tokens, strict=True):
                seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{row['id']}".encode()).digest()[:4])
                torch.manual_seed(seed)
                inputs = torch.tensor([prompt], device=args.device)
                output = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    min_p=0.0,
                    repetition_penalty=1.0,
                    num_beams=1,
                    num_return_sequences=1,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=stop_ids,
                )[0, len(prompt) :].tolist()
                record = {
                    **row,
                    "prompt_token_ids": prompt,
                    "response_token_ids": output,
                    "response": tokenizer.decode(output, skip_special_tokens=True),
                    "seed": seed,
                    "finish_reason": "eos" if output and output[-1] in stop_ids else "length",
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                metadata["count"] += 1
        metadata["status"] = "completed"
    except BaseException:
        metadata["status"] = "failed"
        raise
    finally:
        manifest.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
