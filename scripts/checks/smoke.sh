#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
runtime= model=qwen3_17b_8b paths="$repo_dir/configs/paths_autodl.yaml"
experiment="$repo_dir/experiments/general_replay.yaml"
evaluation=
dry_run=false
extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --runtime) runtime="${2:?--runtime needs a value}"; shift 2 ;;
    --model) model="${2:?--model needs a value}"; shift 2 ;;
    --paths) paths="${2:?--paths needs a value}"; shift 2 ;;
    --experiment) experiment="${2:?--experiment needs a value}"; shift 2 ;;
    --evaluation) evaluation="${2:?--evaluation needs a value}"; shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    --help|-h)
      echo 'Usage: bash scripts/checks/smoke.sh --runtime PROFILE [--model MODEL] [--paths YAML] [--experiment YAML] [--evaluation PROFILE] [--dry-run] [key=value ...]'
      echo 'A real smoke performs two updates with the selected recipe batch/lengths unchanged.'
      exit 0 ;;
    *) extra+=("$1"); shift ;;
  esac
done
[[ -n "$runtime" ]] || { echo 'Specify --runtime explicitly.' >&2; exit 2; }
export OPD_ASSET_ROOT="${OPD_ASSET_ROOT:-$HOME/.local/share/opd}"
export OPD_OUTPUT_ROOT="${OPD_OUTPUT_ROOT:-$OPD_ASSET_ROOT/outputs/opd_verl}"
export OPD_RUN_NAME="${OPD_RUN_NAME:-smoke-${runtime}-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
export WANDB_MODE="${WANDB_MODE:-offline}"
python_bin="${OPD_PYTHON:-$repo_dir/.venv/bin/python}"
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
common=(--model "$model" --runtime "$runtime" --paths "$paths" --experiment "$experiment")
if [[ -n "$evaluation" ]]; then
  common+=(--evaluation "$evaluation")
fi
overrides=(${extra[@]+"${extra[@]}"} "trainer.total_training_steps=2" "trainer.save_freq=2"
           'trainer.rollout_data_dir=${trainer.default_local_dir}/rollouts')
if [[ "$WANDB_MODE" == disabled ]]; then
  overrides+=('trainer.logger=[console,file]')
else
  overrides+=('trainer.logger=[console,file,wandb]')
fi
if "$dry_run"; then
  exec bash scripts/train/train.sh "${common[@]}" --dry-run "${overrides[@]}"
fi
# Fail before creating outputs or loading models when the selected training input is missing.
source_train="${OPD_TRAIN_FILE:-$OPD_ASSET_ROOT/datasets/OT3/train.parquet}"
[[ -f "$source_train" ]] || { echo "OT3 training file is missing: $source_train" >&2; exit 1; }
record="$OPD_ASSET_ROOT/smoke/$OPD_RUN_NAME"
[[ ! -e "$record" ]] || { echo "Smoke record already exists: $record" >&2; exit 1; }
mkdir -p "$record"
log="$record/smoke.log"
exec > >(tee "$log") 2>&1
trap 'code=$?; printf "%s\n" "$code" > "$record/exit_code"; printf "%s\n" "$code" > "$log.exit_code"' EXIT
export VERL_FILE_LOGGER_PATH="$OPD_OUTPUT_ROOT/$OPD_RUN_NAME/metrics.jsonl"
export WANDB_DIR="${WANDB_DIR:-$record/wandb}"
"$python_bin" scripts/checks/preflight.py "${common[@]}" --check-assets --output "$record/preflight.json" ${extra[@]+"${extra[@]}"}
bash scripts/train/train.sh "${common[@]}" --dry-run --check-assets --check-api \
  --write-config "$record/resolved.yaml" "${overrides[@]}"
bash scripts/train/train.sh "${common[@]}" "${overrides[@]}"
printf '0\n' > "$log.exit_code"
"$python_bin" scripts/checks/check_smoke.py --run-dir "$OPD_OUTPUT_ROOT/$OPD_RUN_NAME" --log-path "$log"
