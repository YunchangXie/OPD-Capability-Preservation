# CPU checks

Run from a fresh checkout with Python 3.12, Git, Bash, `sha256sum` and uv. The tests read pinned verl source files locally. The following setup checks out that dependency in the ignored `.deps/` directory and applies the same patch as GPU setup. Skip the clone and patch commands if you have already prepared the pinned dependency.

```bash
uv venv --python 3.12 .venv-tests
uv pip install --python .venv-tests/bin/python -e '.[test,replay-test,replay-data]' -r evaluation/requirements-eval.txt
git clone --depth 1 --branch v0.8.0 https://github.com/verl-project/verl.git .deps/verl
git -C .deps/verl apply "$PWD/patches/verl-0.8.0-schema-and-normalization.patch"
source .venv-tests/bin/activate
python -m pytest -q -m 'not runtime'
(cd evaluation && python -m unittest discover -s tests)
OPD_PYTHON="$PWD/.venv-tests/bin/python" bash scripts/checks/recipes.sh
python results/check.py
```

The training tests exercise loss masking, replay and KL gradients, the native loss normalization patch, checkpoint recovery and configuration validation. Evaluation tests exercise grading, batching, sequential execution and recovery with fixtures. Two runtime tests require the installed GPU stack and are excluded from this command.

The configuration check resolves each recipe with pinned assets but skips downloads and GPU work. For real benchmark data and scorer checks, follow [evaluation setup](../evaluation/README.md). For GPU validation, run the [two-update smoke test](training.md).
