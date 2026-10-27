#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

export PYTHONPATH="${ROOT_DIR}"
export TOKENIZERS_PARALLELISM=false

BASE_MODEL="${BASE_MODEL:-models/Qwen2.5-Coder-14B-Instruct-AWQ}"
TRAIN_DATA="${TRAIN_DATA:-outputs/sft_data/sft_train_verified.jsonl}"
OUTPUT_LORA_DIR="${OUTPUT_LORA_DIR:-models/datamate-qwen-lora}"

echo "================================================================"
echo "[Step 2] Huấn luyện LoRA SFT cho ${BASE_MODEL} trên RTX 5060 Ti 16GB"
echo "         Dữ liệu: ${TRAIN_DATA}"
echo "         Lưu adapter tại: ${OUTPUT_LORA_DIR}"
echo "================================================================"

python3 scripts/train_sft_lora.py \
    --base-model "${BASE_MODEL}" \
    --train-data "${TRAIN_DATA}" \
    --output-dir "${OUTPUT_LORA_DIR}" \
    --epochs 2 \
    --max-seq-length 4096 \
    --lr 1e-4 \
    "$@"
