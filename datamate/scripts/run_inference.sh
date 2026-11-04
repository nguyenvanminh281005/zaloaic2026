#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" || $# == 0 ]]; then
    echo 'Usage: bash scripts/run_inference.sh check|eval|predict|list_query [arguments]'
    echo '  check:   check GPU, packages and local model files (does not load model)'
    echo '  eval:    [--train-dir DIR] [--output-dir DIR] [--config FILE] [--limit N]'
    echo '  predict: [--data-dir DIR] [--result-dir DIR] [--config FILE] [--limit N]'
    echo '  list_query: [--ids FILE] [--train-dir DIR] [--output-dir DIR] [--config FILE]'
    echo 'Env: CUDA_VISIBLE_DEVICES, DATAMATE_VENV, DATAMATE_MODEL_PATH, DATAMATE_LORA_PATH'
    echo 'Compatibility defaults: CUDA_DEVICE_ORDER=PCI_BUS_ID, VLLM_USE_V2_MODEL_RUNNER=0 (overridable)'
    echo 'Relative paths are resolved from the datamate directory.'
    exit 0
fi
MODE="$1"
shift
case "${MODE}" in check|eval|predict|list_query) ;; *) echo "Unknown mode: ${MODE}" >&2; exit 2 ;; esac
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/inference_common.sh"
inference_activate
# All weights/tokenizers must already be downloaded before an offline run.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "${MODE}" == check ]]; then
    exec "${DATAMATE_VENV}/bin/python" scripts/inference_preflight.py check "$@"
fi
mkdir -p outputs/run_logs
LOG="outputs/run_logs/${MODE}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Console log: ${DATAMATE_ROOT}/${LOG}"
"${DATAMATE_VENV}/bin/python" scripts/inference_preflight.py "${MODE}" "$@" 2>&1 | tee "${LOG}"
