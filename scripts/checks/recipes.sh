#!/usr/bin/env bash
# Validate all four training recipes without downloading weights or allocating a GPU.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source environment/assets.sh
for recipe in vanilla_opd prefix_only general_replay general_kl; do
  case "$recipe" in
    vanilla_opd|prefix_only) profile=autodl_a100 ;;
    general_replay|general_kl) profile=single_80gb ;;
  esac
  bash scripts/train/train.sh --runtime "$profile" --experiment "experiments/$recipe.yaml" \
    --evaluation gsm8k_256 --dry-run >/dev/null
  echo "Validated $recipe ($profile)"
done
