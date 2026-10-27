#!/usr/bin/env bash
set -euo pipefail

export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export VLLM_CONFIGURE_LOGGING=1
export TOKENIZERS_PARALLELISM=false

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATA_DIR="${1:-/data}"
RESULT_DIR="${2:-/result}"

python3 -m src.main --data-dir "${DATA_DIR}" --result-dir "${RESULT_DIR}" --config "${SCRIPT_DIR}/configs/baseline.yaml"
