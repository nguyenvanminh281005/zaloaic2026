#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
    echo 'Usage: bash scripts/setup_inference.sh [--skip-download] [--config FILE]'
    echo 'Env: PYTHON_BIN, DATAMATE_VENV, VLLM_SPEC, TORCH_BACKEND, MODEL_REPO, DATAMATE_MODEL_PATH, HF_TOKEN'
    exit 0
fi
SKIP_DOWNLOAD=0
SETUP_CONFIG="configs/baseline.yaml"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-download) SKIP_DOWNLOAD=1; shift ;;
        --config) [[ $# -ge 2 ]] || { echo '--config requires FILE' >&2; exit 2; }; SETUP_CONFIG="$2"; shift 2 ;;
        *) echo "Unknown argument: $1. Use --help." >&2; exit 2 ;;
    esac
done
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/inference_common.sh"
[[ "$(uname -s)" == Linux ]] || { echo 'This installer requires Linux (SSH server/WSL).' >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi missing. Allocate an NVIDIA GPU/load the cluster driver module first.' >&2; exit 1; }
nvidia-smi
PYTHON_BIN="${PYTHON_BIN:-python3}"
"${PYTHON_BIN}" -c 'import sys; assert (3, 10) <= sys.version_info < (3, 14), "Use Python 3.10-3.13 (recommended: 3.11 or 3.12)"'
if [[ ! -x "${DATAMATE_VENV}/bin/python" ]]; then
    "${PYTHON_BIN}" -m venv "${DATAMATE_VENV}"
fi
PY="${DATAMATE_VENV}/bin/python"
"${PY}" -m pip install --upgrade pip uv
# Let the resolver select the torch build for vLLM and the detected driver.
# This is not a guarantee that all vLLM CUDA APIs work with that driver.
# Pin the existing project's vLLM version; allow explicit cluster-specific overrides.
"${PY}" -m uv pip install --python "${PY}" --torch-backend "${TORCH_BACKEND:-auto}" \
    "${VLLM_SPEC:-vllm==0.26.0}" -r requirements.txt accelerate peft huggingface_hub
"${PY}" -m pip check
inference_activate
"${PY}" scripts/inference_preflight.py env --config "${SETUP_CONFIG}"
if [[ "${SKIP_DOWNLOAD}" == 0 ]]; then
    "${PY}" scripts/inference_preflight.py download --config "${SETUP_CONFIG}"
fi
mkdir -p outputs/setup
"${PY}" -m pip freeze > outputs/setup/requirements-inference.lock.txt
echo "Environment ready. Next: bash scripts/run_inference.sh check --config ${SETUP_CONFIG}"
echo 'Then: bash scripts/run_inference.sh eval --limit 5'
