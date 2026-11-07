#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR="${ENV_DIR:-.venv-qwen35}"
PYTHON_BIN="$ENV_DIR/bin/python"
test -x "$PYTHON_BIN"
"$PYTHON_BIN" -m pip freeze > "$ENV_DIR/requirements-before-repair.txt"
# Keep the installed CUDA stack; fail resolution rather than silently replacing it.
"$PYTHON_BIN" -c 'import importlib.metadata as m; names={d.metadata["Name"].lower().replace("-","_"):d.version for d in m.distributions()}; print("\n".join(f"{n}=={names[n]}" for n in ("torch","torchvision","torchaudio","triton") if n in names))' > "$ENV_DIR/cuda-stack-constraints.txt"
"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install --upgrade --upgrade-strategy only-if-needed --no-cache-dir \
  --constraint "$ENV_DIR/cuda-stack-constraints.txt" -r requirements-qwen35.txt
# Replace stale package files too, without reinstalling torch or other dependencies.
"$PYTHON_BIN" -m pip install --force-reinstall --no-deps --no-cache-dir \
  'unsloth==2026.11.2' 'unsloth_zoo==2026.11.2'
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" scripts/check_qwen35_env.py
"$PYTHON_BIN" -m pip freeze > "$ENV_DIR/requirements-resolved.txt"
