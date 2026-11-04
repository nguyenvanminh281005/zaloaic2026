#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help ]]; then
    cat <<'HELP'
Usage: bash scripts/setup_data_agent_server.sh [--stack auto|cu128] [--skip-download] [--config FILE] [--skip-tests]
Env: PYTHON_BIN=python3.12, DATAMATE_VENV, CUDA_VISIBLE_DEVICES, MODEL_REPO,
     DATAMATE_MODEL_PATH, HF_TOKEN, VLLM_SPEC, TORCH_BACKEND
Default: isolated .venv-data-agent; existing vLLM 0.26 stack; Qwen2.5-Coder-14B-Instruct-AWQ.
cu128: explicit project vLLM 0.15 CUDA 12.8 wheel; use a different venv for each stack.
HELP
    exit 0
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"
CONFIG="configs/data-agent-server.yaml"
STACK=auto
SKIP_TESTS=0
SETUP_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stack) [[ $# -ge 2 ]] || { echo '--stack requires auto|cu128' >&2; exit 2; }; STACK="$2"; shift 2 ;;
        --config) [[ $# -ge 2 ]] || { echo '--config requires FILE' >&2; exit 2; }; CONFIG="$2"; shift 2 ;;
        --skip-download) SETUP_ARGS+=(--skip-download); shift ;;
        --skip-tests) SKIP_TESTS=1; shift ;;
        *) echo "Unknown argument: $1. Use --help." >&2; exit 2 ;;
    esac
done
case "${STACK}" in
    auto) ;;
    cu128)
        # Explicit stack selection must not inherit a cu129/auto stack override.
        export TORCH_BACKEND=cu128
        export VLLM_SPEC="https://github.com/vllm-project/vllm/releases/download/v0.15.0/vllm-0.15.0-cp38-abi3-manylinux_2_31_$(uname -m).whl"
        ;;
    *) echo "Unknown stack: ${STACK}" >&2; exit 2 ;;
esac
if [[ "${STACK}" == cu128 ]]; then
    export DATAMATE_VENV="${DATAMATE_VENV:-${ROOT}/.venv-data-agent-cu128}"
else
    export DATAMATE_VENV="${DATAMATE_VENV:-${ROOT}/.venv-data-agent}"
fi
[[ -f "${CONFIG}" ]] || { echo "Config missing: ${CONFIG}" >&2; exit 1; }
mkdir -p "${DATAMATE_VENV}"
STACK_MARKER="${DATAMATE_VENV}/.datamate-stack"
if [[ -f "${STACK_MARKER}" && "$(cat "${STACK_MARKER}")" != "${STACK}" ]]; then
    echo "This venv belongs to another stack; choose a new DATAMATE_VENV: ${DATAMATE_VENV}" >&2
    exit 1
fi
printf '%s\n' "${STACK}" > "${STACK_MARKER}"
bash "${SCRIPT_DIR}/setup_inference.sh" --config "${CONFIG}" "${SETUP_ARGS[@]}"
source "${SCRIPT_DIR}/inference_common.sh"
inference_activate
PY="${DATAMATE_VENV}/bin/python"
"${PY}" -m scripts.export_data_contract
if [[ "${SKIP_TESTS}" == 0 ]]; then
    for suite in test_data_prompting.py test_data_engine.py test_code_contract.py test_prompt_budget.py test_server_209.py test_model_storage.py; do
        "${PY}" -m unittest discover -s tests -p "${suite}" -v
    done
fi
"${PY}" scripts/inference_preflight.py check --config "${CONFIG}"
echo "Ready. Smoke test: bash scripts/run_predict_209.sh --config ${CONFIG} --limit 3"
echo "Full selected set: bash scripts/run_predict_209.sh --config ${CONFIG}"
