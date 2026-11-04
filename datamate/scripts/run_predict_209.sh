#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help ]]; then
    cat <<'HELP'
Usage: bash scripts/run_predict_209.sh [--data-dir DIR] [--ids FILE] [--config FILE]
       [--output-dir DIR] [--limit N] [--expected-count N] [--prepare-only|--score-only] [--no-score]
Default IDs: 209_cau_hoi.txt. Data auto-detection: train/train, ../data/datamate/train, train.
Env: DATAMATE_VENV, CUDA_VISIBLE_DEVICES, DATAMATE_MODEL_PATH, DATAMATE_LORA_PATH.
Default GPU: 2. Explicit CUDA_VISIBLE_DEVICES/scheduler selection takes precedence.
HELP
    exit 0
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATAMATE_VENV="${DATAMATE_VENV:-${SCRIPT_DIR}/../.venv-data-agent}"
source "${SCRIPT_DIR}/inference_common.sh"
NEEDS_GPU=1
for arg in "$@"; do
    case "${arg}" in --prepare-only|--score-only) NEEDS_GPU=0 ;; esac
done
[[ -x "${DATAMATE_VENV}/bin/python" ]] || { echo 'Run bash scripts/setup_data_agent_server.sh first.' >&2; exit 1; }
if [[ "${NEEDS_GPU}" == 1 ]]; then
    inference_activate
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
LOG_DIR="${DATAMATE_RUN_LOG_DIR:-${DATAMATE_ROOT}/outputs/run_logs}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/predict_209_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Console log: ${LOG}"
"${DATAMATE_VENV}/bin/python" -m scripts.predict_209 "$@" 2>&1 | tee "${LOG}"
