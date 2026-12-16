# Evaluation records

[scores.csv](scores.csv) separates accuracy in percent from differences in percentage points (pp). Differences use the original Qwen3-1.7B as the reference. Empty fields mean that the corresponding value was unavailable in the retained summaries. A zero for the reference is defined by the comparison.

## What can be checked

- **Original student, Vanilla, Prefix-only and General Replay.** The first four rows transcribe the original experiment summary. It recorded both math scores and the general-task changes for Vanilla and Replay. This release does not include the original per-question records for these rows. Re-evaluate the pinned checkpoints to obtain new absolute scores.
- **General KL.** [general_kl.json](general_kl.json) contains numeric fields from four completed step-1,250 evaluation summaries, SHA-256 digests of the original summary files, the local weight shards and the prepared datasets, and evaluation batch sizes. The original files include additional breakdowns. The digests identify those original files, not the shortened JSON. The model export is local only.
- **Inputs.** Freshly prepared input files matched the four recorded General KL dataset hashes. Run `python results/check.py --data-dir evaluation/work/data/opd_eval_v1` after preparing data to verify your copies.

## How to read the comparison

Replay gained 2.13 pp on GSM8K over Vanilla and lost 1.20 pp on MATH-500. Its MATH-500 responses hit the generation limit on 11.8% of questions, compared with 4.2% for the original student. The mean lengths were 1,171 and 881 generated tokens respectively. These are inference measurements. They do not establish why the scores changed.

The 256-token experiment ends the student rollout early during training. It changes both the sampled trajectory and the span scored by the teacher. It cannot isolate the effect of masking the loss on a fixed full rollout. Evaluation uses the same task-specific generation caps for every model.

Software versions, hardware and evaluation batch sizes varied across runs. The current code includes a [verl normalization fix](https://github.com/verl-project/verl/pull/7225) that postdates the early recipes. No claim of identical training code across all historical runs, statistical significance or multi-seed stability is made. For a controlled comparison, rerun all methods with one code revision and evaluate on the same hardware and batch settings.
