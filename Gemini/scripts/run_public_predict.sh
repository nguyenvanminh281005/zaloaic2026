#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
PYTHON_BIN="${PYTHON_BIN:-.venv-qwen35/bin/python}"
ADAPTER="${ADAPTER:-results/qwen35/current-data/adapter}"
MODEL_REPO="${MODEL_REPO:-}"
MODEL_REVISION="${MODEL_REVISION:-main}"
OUTPUT="${OUTPUT:-results/qwen35/public-test-$(date +%Y%m%d-%H%M%S)}"
if [[ -n "$MODEL_REPO" ]]; then
  MODEL_ARGS=(--model-repo "$MODEL_REPO" --model-revision "$MODEL_REVISION")
else
  MODEL_ARGS=(--adapter "$ADAPTER")
fi
exec "$PYTHON_BIN" -u -m qwen_react.predict \
  --config configs/qwen35_public_predict.json \
  "${MODEL_ARGS[@]}" \
  --data-root public_test \
  --rag-corpus results/rag_train_steps_v1/chunks.jsonl \
  --sampling-config configs/qwen35_multiplan.json \
  --output "$OUTPUT" "$@"
