#!/usr/bin/env bash
set -euo pipefail

# Explicit CUDA 12.8 wheel, not just a PyTorch extra index. The v0.15.0
# release's unsuffixed Linux wheel is CUDA 12.8 and requires torch==2.9.1.
# https://github.com/vllm-project/vllm/releases/tag/v0.15.0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATAMATE_VENV="${DATAMATE_VENV:-${SCRIPT_DIR}/../.venv-inference-cu128}"
export TORCH_BACKEND=cu128
export VLLM_SPEC="https://github.com/vllm-project/vllm/releases/download/v0.15.0/vllm-0.15.0-cp38-abi3-manylinux_2_31_$(uname -m).whl"
if [[ "${1:-}" != --help && -x "${DATAMATE_VENV}/bin/python" ]]; then
    echo "Use a new DATAMATE_VENV for this CUDA stack; existing env: ${DATAMATE_VENV}" >&2
    exit 1
fi
exec bash "${SCRIPT_DIR}/setup_inference.sh" "$@"
