#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
export UV_LINK_MODE=copy
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
pin=7aed6b230776f963fa09509c10d9c3a767d1102c
expected=03fb13fcf1e30d7dcfa758a7291b8ac39772f5acc14f048fb16857c1f7f6ce1a
schema_only=52ac25e5acdce2220d83bfb42a4159c8fc3c699069eff071a0f3da16c233af72
upstream_patch_sha=df64272980bf376f2f57c0bde529538bb572ca2ad05a15dc07cf340ba2e88cd6
combined_patch="$repo_dir/patches/verl-0.8.0-schema-and-normalization.patch"
upstream_patch="$repo_dir/patches/verl-594c51b-distillation-normalization.patch"
[[ "$(sha256sum "$combined_patch" | awk '{print $1}')" == "$expected" ]] || {
  echo "Combined patch checksum mismatch; preserving checkout" >&2
  exit 1
}
[[ "$(sha256sum "$upstream_patch" | awk '{print $1}')" == "$upstream_patch_sha" ]] || {
  echo "Official patch checksum mismatch; preserving checkout" >&2
  exit 1
}
if [[ ! -d .deps/verl/.git ]]; then
  git clone --depth 1 --branch v0.8.0 https://github.com/verl-project/verl .deps/verl
fi
[[ "$(git -C .deps/verl rev-parse HEAD)" == "$pin" ]] || {
  echo "Unexpected upstream commit; preserving checkout" >&2
  exit 1
}
current="$(git -C .deps/verl diff --no-ext-diff --binary HEAD | sha256sum | awk '{print $1}')"
if git -C .deps/verl diff --quiet HEAD; then
  git -C .deps/verl apply --check "$combined_patch"
  git -C .deps/verl apply "$combined_patch"
elif [[ "$current" == "$schema_only" ]]; then
  # Upgrade an existing, hash-verified schema-only installation in place.
  git -C .deps/verl apply --check "$upstream_patch"
  git -C .deps/verl apply "$upstream_patch"
elif [[ "$current" != "$expected" ]]; then
  echo "Unexpected upstream changes; preserving checkout" >&2
  exit 1
fi
actual="$(git -C .deps/verl diff --no-ext-diff --binary HEAD | sha256sum | awk '{print $1}')"
[[ "$actual" == "$expected" ]] || { echo "Unexpected upstream changes; preserving checkout" >&2; exit 1; }
"${UV_BIN:-uv}" pip install --python "${OPD_INSTALL_PYTHON:-.venv/bin/python}" --no-deps -e .deps/verl
