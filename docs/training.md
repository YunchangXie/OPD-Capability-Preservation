# Training

Run the following commands from the repository root in Bash. The GPU runtime targets Linux x86-64, Python 3.12, CUDA 12.8 PyTorch 2.9.0, vLLM 0.12.0 and Transformers 4.57.3. For a laptop or a code review, use the [CPU checks](testing.md).

## 1. Prepare the runtime and data

```bash
bash scripts/setup/prepare.sh --dry-run
# Optional before setup: export OPD_ASSET_ROOT=/absolute/path/to/a/new/data/directory
bash scripts/setup/prepare.sh
source environment/assets.sh
```

The first command previews the plan. The second builds `.venv`, installs the [pinned runtime](../requirements-runtime.txt), verifies the [verl patch](../verl.lock.json), downloads both models and the math and replay data, and prepares the validation split. Reserve disk space for the CUDA environment, both base models, download caches, training states and full student exports. Setup checks the General KL configuration without starting training.

Assets default to `~/.local/share/opd`. Source [environment/assets.sh](../environment/assets.sh) in each new training shell. Use an empty asset directory for the first installation. The preparation script checks the model revisions and the replay file and tokenizer hashes.

## 2. Select a recipe and GPU layout

| Recipe | Suggested runtime | Visible devices | Checkpoint contents |
|:--|:--|:--|:--|
| `vanilla_opd` | `autodl_a100` | Two A100s | Final HF export |
| `prefix_only` | `autodl_a100` | Two A100s | Final HF export |
| `general_replay` | `single_80gb` | One BF16 GPU with at least 75 GiB visible | Final HF export |
| `general_kl` | `single_80gb` | One BF16 GPU with at least 75 GiB visible | Resumable state and HF export |

The two-device profile assigns separate resources to the actor and teacher. Its preflight requires at least 39 GiB per A100. The shared profile is restricted to the two auxiliary recipes. Memory availability depends on the platform. Validate the selected profile with a smoke run before starting a long job.

## 3. Check and train

This example uses General Replay. Substitute the recipe and profile together using the table above. The dry run validates the inputs. The smoke run executes two real updates in a separate output directory.

```bash
source environment/assets.sh
recipe=general_replay
profile=single_80gb
args=(--runtime "$profile" --experiment "experiments/$recipe.yaml" --evaluation gsm8k_256)
if [[ -n "$SLURM_JOB_ID" ]]; then
  args+=(opd.launcher=slurm)
fi
bash scripts/train/train.sh "${args[@]}" --dry-run --check-assets
bash scripts/checks/smoke.sh "${args[@]}"
```

On Slurm, run GPU commands inside a running allocation. The launcher checks the job state. For a standalone machine, expose only the selected GPUs. W&B logging defaults to offline. Set `WANDB_MODE=online` explicitly if you want to use an authenticated account.

After verifying the smoke run, start the full experiment with a fresh name.

```bash
OPD_RUN_NAME="$recipe-$(date -u +%Y%m%dT%H%M%SZ)" bash scripts/train/train.sh "${args[@]}"
```

Find the resolved configuration and software versions under `$OPD_OUTPUT_ROOT/<run>/launches/`. The final student export goes to `<run>/global_step_1250/actor/huggingface/`. General KL writes resumable checkpoints every 200 steps and at completion. It keeps the latest complete checkpoint. Reuse the same run name and inputs only for intentional General KL recovery.

## Experiment design

The released recipes use 1,250 updates, batch size 8, one student sample per prompt and a learning rate of 0.000001. The prompt limit is 1,024 tokens. Prefix-only stops after at most 256 generated tokens. The other recipes allow 2,048. An earlier end-of-sequence token ends generation normally.

For General Replay, the training targets are tokens in the original student's fixed responses. Prompt and padding tokens are masked. General KL instead minimizes the forward KL from the frozen original student to the current student over the full vocabulary at each answer prefix. Both methods use two auxiliary examples per update with weight 0.1. Equal coefficients do not imply equal gradient magnitudes.

Online validation uses [256 questions from GSM8K train](../environment/gsm8k_validation.lock.json) before training and every 25 steps. The [final evaluation](../evaluation/README.md) uses the separate 1,319-question GSM8K test split. Validation scores and final test scores serve different purposes.
