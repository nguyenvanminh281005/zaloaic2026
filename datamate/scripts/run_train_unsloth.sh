#!/usr/bin/env bash
# bf16 LoRA SFT of Qwen3.5-4B with Unsloth on outputs/sft_data/sft_{train,val}.jsonl
# (produced by scripts/run_teacher_distill.sh).  Extra arguments go to scripts/train_unsloth_lora.py.
#   scripts/run_train_unsloth.sh --dry-run      # token stats only, no GPU
#   scripts/run_train_unsloth.sh --merge        # train + merged bf16 model for vLLM
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}"
export TOKENIZERS_PARALLELISM=false

PY="${PY:-/mnt/data/Application/miniconda3/envs/aime/bin/python}"
BASE_MODEL="${BASE_MODEL:-models/Qwen3.5-4B}"
OUTPUT_LORA_DIR="${OUTPUT_LORA_DIR:-models/datamate-qwen35-4b-lora}"

nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true
"${PY}" scripts/train_unsloth_lora.py --base-model "${BASE_MODEL}" --output-dir "${OUTPUT_LORA_DIR}" "$@"
