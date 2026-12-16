#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
# Require a visible hardware choice; model/paths have explicit overridable defaults.
has_runtime=false
for argument in "$@"; do
  case "$argument" in --runtime|--runtime=*|--help|-h) has_runtime=true ;; esac
done
"$has_runtime" || { echo 'Specify --runtime single_80gb, autodl_a100, autodl_v100, or chpc_a100.' >&2; exit 2; }
export OPD_ASSET_ROOT="${OPD_ASSET_ROOT:-$HOME/.local/share/opd}"
export OPD_OUTPUT_ROOT="${OPD_OUTPUT_ROOT:-$OPD_ASSET_ROOT/outputs/opd_verl}"
export VERL_FILE_LOGGER_ROOT="${VERL_FILE_LOGGER_ROOT:-$OPD_ASSET_ROOT/logs}"
export WANDB_DIR="${WANDB_DIR:-$OPD_ASSET_ROOT/logs/wandb}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "${OPD_PYTHON:-$repo_dir/.venv/bin/python}" -m opd_verl.launch \
  --model qwen3_17b_8b --paths "$repo_dir/configs/paths_autodl.yaml" "$@"
