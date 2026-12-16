#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == --help ]]; then
  echo "Usage: bash scripts/setup/setup_runtime.sh [--dry-run]"
  echo "Linux x86_64 / Python 3.12 / torch 2.9.0 cu128 / vLLM 0.12.0. No training is launched."
  exit 0
fi
if [[ "${1:-}" == --dry-run && $# == 1 ]]; then
  echo "Create/reuse an isolated Python 3.12 .venv; bootstrap uv 0.8.12 if needed."
  echo "Install requirements-runtime.txt with environment/runtime-constraints.txt and --torch-backend cu128."
  echo "requirements-runtime.txt includes the hash-pinned PyPI torchdata wheel."
  echo "Install editable opd_verl; apply and verify the schema patch and upstream #7225 normalization fix."
  echo "Run pip check and write package/environment logs outside the source checkout."
  echo "No model download, CUDA compute, or training."
  exit 0
fi
[[ $# == 0 ]] || { echo "Unknown setup argument; use --help" >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
  echo "GPU setup requires a Linux x86_64 host; use --dry-run on the local CPU machine." >&2; exit 1;
}
cd "$repo_dir"
asset_root="${OPD_ASSET_ROOT:-$HOME/.local/share/opd}"
record="$asset_root/environment/setup-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$record"
exec > >(tee "$record/setup.log") 2>&1
trap 'code=$?; printf "%s\n" "$code" > "$record/exit_code"' EXIT
if [[ -n "${UV_BIN:-}" ]]; then
  [[ -x "$UV_BIN" ]] || { echo "UV_BIN is not executable" >&2; exit 1; }
elif command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
else
  tools_env="$HOME/.local/share/opd/tools/opd-bootstrap"
  [[ -d "$tools_env" ]] || python3 -m venv "$tools_env"
  "$tools_env/bin/python" -m pip install 'uv==0.8.12'
  UV_BIN="$tools_env/bin/uv"
fi
export UV_BIN UV_LINK_MODE=copy
# Avoid retaining another full copy of the large CUDA wheels on a small data disk.
export UV_NO_CACHE=1
if [[ ! -e .venv ]]; then
  "$UV_BIN" venv --python 3.12 .venv
fi
.venv/bin/python - <<'PY'
import shutil, sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit('Existing .venv is not Python 3.12; preserve it and choose a separate checkout/environment.')
if shutil.disk_usage('.').free < 20 * 1024**3:
    raise SystemExit('Need at least 20 GiB free for CUDA environment installation and temporary wheels.')
PY
"$UV_BIN" pip install --python .venv/bin/python --torch-backend cu128 \
  -r requirements-runtime.txt -c environment/runtime-constraints.txt
"$UV_BIN" pip install --python .venv/bin/python --no-deps -e .
bash scripts/setup/install_verl_patch.sh
"$UV_BIN" pip check --python .venv/bin/python | tee "$record/pip-check.txt"
"$UV_BIN" pip freeze --python .venv/bin/python > "$record/environment.lock.txt"
.venv/bin/python - <<'PY'
from importlib.metadata import version
from opd_verl.config import verify_runtime_pin
print({name: version(name) for name in ('torch', 'vllm', 'transformers', 'ray')})
print(verify_runtime_pin())
PY
echo "Environment installed. Run scripts/checks/preflight.py with the selected --runtime and --output before smoke."
