#!/usr/bin/env bash
# CPU-only environment/data preparation; no Ray workers or training are started.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
source environment/assets.sh
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

assets=(--dataset-repo xieyunchang/OT3-math-opd-subset-v1-public
        --dataset-revision b2c6e8f1f6c7e4388cec1d782ac0658dddce8894)
if [[ "${1:-}" == --dry-run && $# == 1 ]]; then
  bash scripts/setup/setup_runtime.sh --dry-run
  python3 scripts/data/prepare_assets.py "${assets[@]}" --dry-run
  echo 'Then prepare and hash-check the fixed 256-question GSM8K validation split.'
  echo 'Finally compose General KL + single_80gb + gsm8k_256 with asset checks only.'
  echo 'No GPU selection, model-weight loading, training, or GPU reservation.'
  exit 0
fi
[[ $# == 0 ]] || { echo 'Usage: bash scripts/setup/prepare.sh [--dry-run]' >&2; exit 2; }

bash scripts/setup/setup_runtime.sh
python_bin="$repo_dir/.venv/bin/python"
"$python_bin" scripts/data/prepare_assets.py "${assets[@]}"
"$python_bin" scripts/data/prepare_gsm8k_validation.py
"$python_bin" - <<'PY'
from pathlib import Path
from opd_verl.launch import check_tokenizers, prepare_config

cfg = prepare_config(
    model="qwen3_17b_8b", runtime="single_80gb",
    paths=Path("configs/paths_autodl.yaml"),
    experiment=Path("experiments/general_kl.yaml"), evaluation="gsm8k_256",
)
check_tokenizers(cfg)
print("Student/teacher/reference vocabularies and frozen Replay tokenizer verified.")
PY
# --check-assets alone checks paths, frozen data and metadata; --check-api and
# preflight.py's GPU path are intentionally separate from CPU preparation.
bash scripts/train/train.sh --runtime single_80gb \
  --experiment experiments/general_kl.yaml --evaluation gsm8k_256 \
  --dry-run --check-assets
echo "CPU preparation complete. Source $repo_dir/environment/assets.sh in the launch shell."
echo 'GPU preflight and the two-update smoke still need to run on an allocated GPU.'
