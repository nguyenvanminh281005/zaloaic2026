#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

export PYTHONPATH="${ROOT_DIR}"
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export VLLM_CONFIGURE_LOGGING=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TORCH_CUDA_ARCH_LIST="12.0"
export TOKENIZERS_PARALLELISM=false

SITE_PKGS="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="${SITE_PKGS}/nvidia/cu13/lib:${SITE_PKGS}/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"

MODE="${1:-eval_train}"
shift || true

# API teacher (OpenRouter, OPENROUTER_API_KEY in datamate/.env): same agent flow, the LLM is remote.
# Only for development / leaderboard probing: the official run must stay offline (local model).
API_PY="${API_PY:-/mnt/data/Application/miniconda3/envs/aime/bin/python}"
TEACHER_MODEL="${TEACHER_MODEL:-deepseek/deepseek-v4-flash}"
SHARDS="${SHARDS:-1}"
API_TAG="$(basename "${TEACHER_MODEL}")"

run_api() {  # run_api <data_dir> <run_dir> [extra args for teacher_generate_sft.py]
    local data_dir="$1" run_dir="$2"
    shift 2
    echo "[API] teacher=${TEACHER_MODEL} data=${data_dir} run_dir=${run_dir} shards=${SHARDS}"
    if [[ "${SHARDS}" == "1" ]]; then
        "${API_PY}" scripts/teacher_generate_sft.py --data-dir "${data_dir}" --run-dir "${run_dir}" \
            --teacher-model "${TEACHER_MODEL}" "$@"
    else
        mkdir -p "${run_dir}"
        local pids=() i
        for ((i = 0; i < SHARDS; i++)); do
            "${API_PY}" scripts/teacher_generate_sft.py --data-dir "${data_dir}" --run-dir "${run_dir}" \
                --teacher-model "${TEACHER_MODEL}" --num-shards "${SHARDS}" --shard-index "${i}" "$@" \
                > "${run_dir}/shard${i}.log" 2>&1 &
            pids+=($!)
        done
        echo "[API] logs: ${run_dir}/shard*.log"
        for p in "${pids[@]}"; do wait "${p}" || echo "[API] a shard exited with an error (re-run the same command to resume)"; done
        grep -h "\[Distill\] .*cost" "${run_dir}"/shard*.log || true
    fi
    # one complete file in questions.jsonl order (shards / resumed calls write partial submission.jsonl)
    "${API_PY}" scripts/merge_submission.py --run-dir "${run_dir}" --data-dir "${data_dir}" \
        --out "${run_dir}/submission_full.jsonl"
}

if [[ "${MODE}" == "eval_train" ]]; then
    echo "================================================================"
    echo "[Eval Train] Chạy đánh giá điểm PA trên tập Train (../data/datamate/train)"
    echo "================================================================"
    python3 scripts/evaluate_train.py \
        --train-dir ../data/datamate/train \
        --output-dir outputs/train_eval \
        --config configs/baseline.yaml \
        "$@"
elif [[ "${MODE}" == "predict_public" ]]; then
    echo "================================================================"
    echo "[Predict Public Test] Sinh file outputs/public_test/submission.jsonl để nộp Leaderboard"
    echo "================================================================"
    ./predict.sh ../data/datamate/public_test outputs/public_test
    echo "Hoàn tất! File nộp bài tại: outputs/public_test/submission.jsonl"
elif [[ "${MODE}" == "predict_public_api" ]]; then
    RUN_DIR="${RUN_DIR:-outputs/public_test_api/${API_TAG}}"
    echo "================================================================"
    echo "[Predict Public Test / API] ${TEACHER_MODEL} -> ${RUN_DIR}/submission_full.jsonl"
    echo "================================================================"
    run_api ../data/datamate/public_test "${RUN_DIR}" "$@"
    echo "Hoàn tất! File nộp bài tại: ${RUN_DIR}/submission_full.jsonl"
elif [[ "${MODE}" == "eval_train_api" ]]; then
    RUN_DIR="${RUN_DIR:-outputs/train_eval_api/${API_TAG}}"
    echo "================================================================"
    echo "[Eval Train / API] ${TEACHER_MODEL} trên tập Train -> ${RUN_DIR} (in PA ở cuối)"
    echo "================================================================"
    run_api ../data/datamate/train "${RUN_DIR}" "$@"
else
    echo "Cách dùng:"
    echo "  ./scripts/run_eval_and_predict.sh eval_train [--limit 50]"
    echo "  ./scripts/run_eval_and_predict.sh predict_public"
    echo "  ./scripts/run_eval_and_predict.sh predict_public_api [--limit 20] [--reasoning low|medium|high|off] [--max-cost-usd 5]"
    echo "  ./scripts/run_eval_and_predict.sh eval_train_api     [--limit 50] ..."
    echo "    env: TEACHER_MODEL=deepseek/deepseek-v4-flash (mặc định) | deepseek/deepseek-v4.1-flash | ..."
    echo "         SHARDS=4 (chạy song song theo business), RUN_DIR=..., chạy lại cùng lệnh để resume"
    exit 1
fi
