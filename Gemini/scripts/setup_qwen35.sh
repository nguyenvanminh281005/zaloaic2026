#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
ENV_DIR="${ENV_DIR:-.venv-qwen35}"
"$PYTHON_BIN" -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --upgrade pip
"$ENV_DIR/bin/python" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
"$ENV_DIR/bin/python" -m pip install --upgrade --upgrade-strategy only-if-needed -r requirements-qwen35.txt
"$ENV_DIR/bin/python" -m pip check
"$ENV_DIR/bin/python" -m pip freeze > "$ENV_DIR/requirements-resolved.txt"
"$ENV_DIR/bin/python" scripts/check_qwen35_env.py
