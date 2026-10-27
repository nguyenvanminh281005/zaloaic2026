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
else
    echo "Cách dùng:"
    echo "  ./scripts/run_eval_and_predict.sh eval_train [--limit 50]"
    echo "  ./scripts/run_eval_and_predict.sh predict_public"
    exit 1
fi
