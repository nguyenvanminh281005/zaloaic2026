#!/usr/bin/env bash
# Distil SFT data from an OpenRouter teacher through the current agent flow, then harvest the
# turns of correctly answered train questions.  OPENROUTER_API_KEY is read from datamate/.env.
#
#   scripts/run_teacher_distill.sh --limit 50          # smoke test first (cost is printed at the end)
#   SHARDS=4 scripts/run_teacher_distill.sh            # full train split, 4 processes in parallel
#   TEACHER_MODEL=deepseek/deepseek-v4.1-flash RUN_DIR=outputs/distill/v41flash scripts/run_teacher_distill.sh --limit 50
#
# Extra arguments go to scripts/teacher_generate_sft.py (--reasoning, --concurrency, --max-cost-usd, ...).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}"
export TOKENIZERS_PARALLELISM=false

PY="${PY:-/mnt/data/Application/miniconda3/envs/aime/bin/python}"
TEACHER_MODEL="${TEACHER_MODEL:-deepseek/deepseek-v4-flash}"
RUN_DIR="${RUN_DIR:-outputs/distill/v4flash}"
SHARDS="${SHARDS:-1}"

echo "[distill] teacher=${TEACHER_MODEL} run_dir=${RUN_DIR} shards=${SHARDS}"
if [[ "${SHARDS}" == "1" ]]; then
    "${PY}" scripts/teacher_generate_sft.py --teacher-model "${TEACHER_MODEL}" --run-dir "${RUN_DIR}" "$@"
else
    mkdir -p "${RUN_DIR}"
    pids=()
    for ((i = 0; i < SHARDS; i++)); do
        "${PY}" scripts/teacher_generate_sft.py --teacher-model "${TEACHER_MODEL}" --run-dir "${RUN_DIR}" \
            --num-shards "${SHARDS}" --shard-index "${i}" "$@" > "${RUN_DIR}/shard${i}.log" 2>&1 &
        pids+=($!)
    done
    echo "[distill] logs: ${RUN_DIR}/shard*.log"
    for p in "${pids[@]}"; do wait "${p}" || echo "[distill] a shard exited with an error (re-run to resume)"; done
    grep -h "\[Distill\] .*cost" "${RUN_DIR}"/shard*.log || true
fi

"${PY}" scripts/teacher_harvest_sft.py --run-dir "${RUN_DIR}"
