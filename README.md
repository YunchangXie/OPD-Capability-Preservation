# On-Policy Distillation with General Capability Preservation

Can a small model improve at math while retaining its instruction following and general knowledge? This project distills **Qwen3-8B into Qwen3-1.7B** on 10,000 math prompts from OpenThoughts3-1.2M. It compares two ways to preserve general capabilities and tests how much of each math rollout needs teacher supervision.

**General Replay reached 78.32% on GSM8K**, up 5.46 percentage points (pp) over the original student and 2.13 pp over vanilla distillation. Vanilla achieved the highest MATH-500 score at 73.80%. The choice of method depended on the benchmark.

[Training guide](docs/training.md) · [Evaluation guide](evaluation/README.md) · [Scores and provenance](results/README.md) · [CPU tests](docs/testing.md)

## Results

Math columns show accuracy (%). The last two columns measure change from the original student (pp). IFEval uses strict prompt accuracy. MMLU uses a fixed subset of 2,000 questions.

| Student | GSM8K ↑ | MATH-500 ↑ | Δ IFEval ↑ | Δ MMLU ↑ |
|:--|--:|--:|--:|--:|
| Qwen3-1.7B | 72.86 | 72.60 | 0.00 | 0.00 |
| [Vanilla OPD](experiments/vanilla_opd.yaml) | 76.19 | **73.80** | −1.85 | −0.65 |
| [Prefix-only OPD](experiments/prefix_only.yaml) | 76.65 | 71.80 | — | — |
| [General Replay](experiments/general_replay.yaml) | **78.32** | 72.60 | −0.37 | −0.30 |
| [General KL](experiments/general_kl.yaml) | 75.97 | 71.20 | — | — |

A dash indicates an unavailable comparison. [General KL at step 1,250](results/general_kl.json) scored **67.28% on IFEval** and **60.20% on MMLU**. Only absolute scores were available for those two measurements.

**How much of the response matters?** Capping training rollouts at 256 tokens gave +0.46 pp on GSM8K and −2.00 pp on MATH-500 relative to the 2,048-token cap. The shorter rollout also changes what the student generates, so the comparison cannot isolate supervision depth alone.

These are single-run observations. Hardware, software revisions and evaluation batch sizes varied. See [measurement limits and source records](results/README.md) before interpreting small differences.

## Methods

The student samples a math response. The teacher scores the sampled tokens on the same prefixes. The trainer uses [verl](https://github.com/verl-project/verl)'s native k1 policy-gradient distillation loss. The project adds the auxiliary objectives, data checks, experiment configurations and evaluation pipeline around that trainer.

| Recipe | Math rollout cap | Additional supervision |
|:--|--:|:--|
| Vanilla | 2,048 | None |
| Prefix-only | 256 | Stop generation at the cap and score the generated tokens |
| General Replay | 2,048 | Fit the original student's fixed answers with [answer-token cross-entropy](src/opd_verl/replay.py) |
| General KL | 2,048 | Match the original student's [full next-token distribution](src/opd_verl/general_kl.py) on the same fixed answer prefixes |

Both preservation methods draw from 200 frozen No Robots examples. Each update combines eight on-policy math prompts with two general examples. The auxiliary coefficient is 0.1 in both recipes. [The runtime](src/opd_verl/replay_runtime.py) accumulates both gradients before one optimizer step.

## Try it

Check the published score differences with Python 3.12. This step uses the included summaries and needs no GPU or model downloads.

```bash
git clone https://github.com/YunchangXie/OPD-Capability-Preservation.git
cd OPD-Capability-Preservation
python3 results/check.py
```

- **Evaluate a checkpoint.** Follow the [evaluation guide](evaluation/README.md) to prepare the four test sets, check the scorers on CPU and run inference on one GPU.
- **Train a student.** The [training guide](docs/training.md) covers pinned dependencies, input hashes, GPU layouts, a two-update smoke test and full training.
- **Inspect the implementation.** Start with the [base configuration](configs/opd_base.yaml), [experiment overlays](experiments/) and [launcher](src/opd_verl/launch.py). The [CPU test guide](docs/testing.md) includes all four configuration checks.

### Checkpoints and data

| Model | Source |
|:--|:--|
| Original student | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) |
| Teacher | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) |
| Vanilla OPD | [Hugging Face export](https://huggingface.co/Rawrou010724/Qwen3-1.7B-OT3-vanilla_opd-20261009T054953Z-78886/tree/8dbfaedf808314ff6272db126f4d90e95b8aafa7) |
| Prefix-only OPD | [Hugging Face export](https://huggingface.co/Rawrou010724/Qwen3-1.7B-OT3-prefix_only-20261009T054953Z-78886/tree/af39d2d95265f1f996ac73aacd7a7175f7d1e699) |
| General Replay | [Hugging Face export](https://huggingface.co/Rawrou010724/Qwen3-1.7B-OT3-GeneralReplay-GSM8K256-step1250-20261017/tree/68700e4221cbee1ee51781cac7665f0676220c76) |
| General KL | Local export only. [Instructions for evaluating your own export](evaluation/README.md#general-kl) |

Training uses the [OT3 math split](https://huggingface.co/datasets/xieyunchang/OT3-math-opd-subset-v1-public/tree/b2c6e8f1f6c7e4388cec1d782ac0658dddce8894) and [frozen No Robots responses](https://huggingface.co/datasets/Rawrou010724/no-robots-qwen3-1.7b-replay-200-seed42-v1/tree/a97c0f8e65da55ec056578e8e5a25cf0aaa78aec). Model weights, question text and raw predictions stay outside Git. See [third-party acknowledgments](THIRD_PARTY.md) for upstream code and licenses.
