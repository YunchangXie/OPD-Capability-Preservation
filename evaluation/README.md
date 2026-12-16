# Evaluating the students

Run these commands from the repository root. The evaluator uses an isolated environment and puts downloads, staged models, logs and predictions under `evaluation/work/`. The directory is excluded from Git.

## Prepare and validate the test sets

Use Python 3.12 and [uv](https://github.com/astral-sh/uv). The next steps download the benchmark inputs and English Punkt tables. The CPU checks verify data and exercise the scorers without loading model weights.

```bash
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r evaluation/requirements-eval.txt
source .venv-eval/bin/activate
python evaluation/prepare_nltk_resources.py
python evaluation/prepare_assets.py --datasets-only
python evaluation/eval_vanilla_math.py --full --check-only
python evaluation/eval_vanilla_general.py --full --check-only
python results/check.py --data-dir evaluation/work/data/opd_eval_v1
```

## Run a public checkpoint

Choose `Qwen3-1.7B`, `vanilla`, `prefix` or `general_replay`. Their exact revisions are in [eval_config.toml](eval_config.toml). Each entrypoint accepts every model. Use one visible CUDA GPU for inference.

```bash
model=general_replay
python evaluation/prepare_assets.py --model "$model"
python evaluation/eval_vanilla_math.py --model "$model" --limit 10
python evaluation/eval_vanilla_general.py --model "$model" --limit 10
```

For a full run, use the following commands. Keep hardware, package versions and batch sizes consistent across models. Each benchmark writes a frozen `config.json`, item-level records and `summary.json` to `evaluation/work/results/<run>/<task>/`. Repeating a command resumes matching records. Choose a fresh `--run-name` when changing the protocol.

```bash
python evaluation/eval_vanilla_math.py --model "$model" --full
python evaluation/eval_vanilla_general.py --model "$model" --full
```

## General KL

The General KL checkpoint is local only. After running [training](../docs/training.md), link a complete Hugging Face export into the model registry. Replace the example path with your export. These commands use the historical General KL evaluation batch sizes.

```bash
mkdir -p evaluation/work/model
ln -s /absolute/path/to/global_step_1250/actor/huggingface evaluation/work/model/general_kl_opd_OT3
python evaluation/prepare_assets.py --model general_kl
python evaluation/eval_vanilla_math.py --model general_kl --full --batch-size gsm8k=16 --batch-size math500=8
python evaluation/eval_vanilla_general.py --model general_kl --full --batch-size ifeval=4 --batch-size mmlu=8
```

## Scoring protocol

| Benchmark | Questions | Scoring rule |
|:--|--:|:--|
| GSM8K | 1,319 | Extract the marked numeric answer after `####` or inside `\boxed{}` and compare normalized numbers |
| MATH-500 | 500 | Check the parsed answer with Math-Verify against the reference |
| IFEval | 541 | Require every instruction in a prompt to pass the strict checker |
| MMLU | 2,000 | Use the [fixed selection](mmlu_selection.json), five demonstrations per subject and the largest summed continuation log probability across A–D |

The generation tasks use greedy FP32 inference with thinking disabled. Output limits are 2,048 tokens on GSM8K and IFEval and 4,096 on MATH-500. MMLU uses raw completion prompts and scores candidate continuations without length normalization. See [eval_core.py](eval_core.py) for templates, scoring and recovery logic.
