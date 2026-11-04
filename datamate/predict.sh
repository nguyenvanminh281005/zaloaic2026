#!/usr/bin/env bash
set -euo pipefail

export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export VLLM_CONFIGURE_LOGGING=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TORCH_CUDA_ARCH_LIST="12.0"
export TOKENIZERS_PARALLELISM=false

SITE_PKGS="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="${SITE_PKGS}/nvidia/cu13/lib:${SITE_PKGS}/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATA_DIR="${1:-/data}"
RESULT_DIR="${2:-/result}"

python3 -m src.main --data-dir "${DATA_DIR}" --result-dir "${RESULT_DIR}" --config "${SCRIPT_DIR}/configs/baseline.yaml"
