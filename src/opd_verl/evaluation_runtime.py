"""Use the synchronized student vLLM server for full-answer validation only."""

import asyncio
import json
import logging
import time
from pathlib import Path
from uuid import uuid4

from .evaluation import accuracy_metrics, flexible_answer, load_validation, parse_answer


def fit_with_explicit_tracking(fit):
    """Keep native trackers alive and finish W&B/files outside validation's async loop."""
    from verl.utils import tracking

    original = tracking.Tracking
    trackers = []

    def retained_tracking(*args, **kwargs):
        tracker = original(*args, **kwargs)
        trackers.append(tracker)
        return tracker

    tracking.Tracking = retained_tracking
    exit_code = 1
    try:
        result = fit()
        exit_code = 0
        return result
    finally:
        tracking.Tracking = original
        errors = []
        for tracker in trackers:
            for name in ("wandb", "file"):
                # Remove the backend before finishing to prevent destructor double-close.
                backend = tracker.logger.pop(name, None)
                if backend is None:
                    continue
                try:
                    if name == "wandb":
                        backend.finish(exit_code=exit_code)
                    else:
                        backend.finish()
                except Exception as error:
                    errors.append(error)
        if errors:
            if exit_code == 0:
                raise RuntimeError("Training finished, but tracking finalization failed") from errors[0]
            logging.getLogger(__name__).error("Tracking cleanup also failed: %s", errors[0])
        elif trackers:
            print("[opd evaluation] W&B and file tracking finalized explicitly", flush=True)


async def generate_records(client, tokenizer, rows, *, response_length, concurrency,
                           prompt_length, expected_step=None):
    semaphore = asyncio.Semaphore(concurrency)
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    stop_ids.discard(None)

    async def generate(row):
        prompt = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        if not 0 < len(prompt) <= prompt_length:
            raise ValueError("Validation prompt exceeds the configured prompt budget")
        async with semaphore:
            output = await client.generate(
                request_id=uuid4().hex, prompt_ids=prompt,
                sampling_params={
                    "temperature": 0.0, "top_p": 1.0, "top_k": -1,
                    "max_tokens": response_length, "logprobs": False,
                    "stop_token_ids": sorted(stop_ids),
                },
            )
        tokens = output.token_ids
        if output.stop_reason == "aborted" or not tokens or len(tokens) > response_length:
            raise ValueError("Aborted, empty, or over-budget validation generation")
        version = getattr(output, "extra_fields", {}).get("global_steps")
        if expected_step is not None and version != expected_step:
            raise ValueError(
                f"Student vLLM weight version {version} differs from trainer step {expected_step}")
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        truth, strict = parse_answer(row["answer"]), parse_answer(text)
        predicted = flexible_answer(text)
        return {
            "source_index": row["source_index"], "question": row["question"],
            "response": text, "truth": truth, "predicted": predicted,
            "strict_prediction": strict, "strict_format": strict is not None,
            "strict_correct": strict == truth, "correct": predicted == truth,
            "response_tokens": len(tokens),
            "student_weight_step": version,
            # The pinned API merges EOS and length finishes into 'completed'.
            "truncated": len(tokens) == response_length and tokens[-1] not in stop_ids,
        }

    return await asyncio.gather(*(generate(row) for row in rows))


def restored_baseline(trainer, destination, rows, options):
    """Keep accuracy deltas relative to step 0, including after checkpoint recovery."""
    path = destination / "0.jsonl"
    if not path.exists() and getattr(trainer, "_opd_resume_checkpoint", None):
        path = Path(trainer._opd_resume_checkpoint).parent / "validation/0.jsonl"
    if not path.exists():
        raise ValueError(f"Missing original step-0 validation baseline: {path}")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(records) != len(rows):
        raise ValueError("Original validation baseline sample count differs")
    for record, row in zip(records, rows, strict=True):
        text = record.get("response")
        if not isinstance(text, str):
            raise ValueError("Invalid original validation response")
        strict, predicted, truth = parse_answer(text), flexible_answer(text), parse_answer(row["answer"])
        expected = {"source_index": row["source_index"], "question": row["question"],
                    "truth": truth, "student_weight_step": 0, "predicted": predicted,
                    "strict_prediction": strict, "strict_format": strict is not None,
                    "strict_correct": strict == truth, "correct": predicted == truth}
        if (any(record.get(key) != value for key, value in expected.items())
                or type(record.get("response_tokens")) is not int
                or not 1 <= record["response_tokens"] <= options["response_length"]):
            raise ValueError("Original validation baseline question/scoring/weight version differs")
    return records


def run_validation(trainer, options):
    from verl.utils.ray_utils import get_event_loop

    start = time.monotonic()
    rows = load_validation(
        trainer.config.data.val_files[0], expected_sha256=options["file_sha256"],
        samples=options["samples"],
    )
    destination = Path(trainer.config.trainer.validation_data_dir)
    baseline = getattr(trainer, "_gsm8k_baseline", None)
    if baseline is None and (trainer.global_steps > 0 or (destination / "0.jsonl").exists()):
        baseline = restored_baseline(trainer, destination, rows, options)
    # A restart can re-evaluate the checkpoint step and redo later steps that
    # already have outputs. Keep those original files; archive this attempt's
    # new evaluations together, including subsequent noncolliding steps.
    output = getattr(trainer, "_gsm8k_output_dir", destination)
    path = output / f"{trainer.global_steps}.jsonl"
    if path.exists():
        output = destination / "attempts" / uuid4().hex
        trainer._gsm8k_output_dir = output
        path = output / f"{trainer.global_steps}.jsonl"
        print(f"[opd evaluation] preserving existing records; writing {path}", flush=True)
    records = get_event_loop().run_until_complete(generate_records(
        trainer.llm_server_manager.get_client(), trainer.tokenizer, rows,
        response_length=options["response_length"], concurrency=options["concurrency"],
        prompt_length=trainer.config.data.max_prompt_length,
        expected_step=trainer.global_steps,
    ))
    if baseline is None:
        baseline = records
    trainer._gsm8k_baseline = baseline
    metrics = accuracy_metrics(records, baseline)
    metrics.update({"eval/seconds": time.monotonic() - start,
                    "eval/response_cap": options["response_length"],
                    "eval/records_file": str(path.relative_to(destination))})
    output.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    temporary.replace(path)
    # Native logger uses a fixed sample shuffle, without touching training's RNG.
    trainer._maybe_log_val_generations(
        inputs=[row["question"] for row in records], outputs=[row["response"] for row in records],
        scores=[float(row["correct"]) for row in records],
    )
    return metrics


def make_task_runner(options):
    """Select a trainer in the dedicated TaskRunner; keep native training methods intact."""
    import ray
    from verl.trainer import main_ppo

    class EvaluationTaskRunner(main_ppo.TaskRunner):
        def run(self, config):
            original = main_ppo.RayPPOTrainer

            class EvaluationTrainer(original):
                def fit(self):
                    return fit_with_explicit_tracking(super().fit)

                def _validate(self, merged=False):
                    if merged:
                        raise ValueError("Merged validation is not supported by this local evaluation recipe")
                    return run_validation(self, options)

            main_ppo.RayPPOTrainer = EvaluationTrainer
            try:
                return super().run(config)
            finally:
                main_ppo.RayPPOTrainer = original

    return ray.remote(num_cpus=1)(EvaluationTaskRunner)
