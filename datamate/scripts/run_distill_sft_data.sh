#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

export PYTHONPATH="${ROOT_DIR}"

# Mặc định dùng deepseek/deepseek-chat qua OpenRouter (đọc OPENROUTER_API_KEY từ file .env)
# Truyền tham số --limit 100 nếu muốn chạy thử 100 câu đầu tiên trước, hoặc bỏ --limit để chạy cả 3000 câu
TEACHER_MODEL="${TEACHER_MODEL:-deepseek/deepseek-chat}"
OUTPUT_FILE="${OUTPUT_FILE:-outputs/sft_data/sft_train_verified.jsonl}"

echo "================================================================"
echo "[Step 1] Sinh dữ liệu SFT QueryPlan từ Teacher (${TEACHER_MODEL})"
echo "         Chỉ giữ lại các câu SQL chạy trên DuckDB khớp 100% (+1) với answers.jsonl!"
echo "================================================================"

python3 scripts/generate_sft_data.py \
    --train-dir ../data/datamate/train \
    --output-file "${OUTPUT_FILE}" \
    --teacher-model "${TEACHER_MODEL}" \
    "$@"
