#!/usr/bin/env bash
# Build the shipped LLM, v18 = the equal weight average of two merged models (v8_full_synth12 and v17_full_aug), from their LoRA files.
#
#   bash scripts/build_v18.sh <v8 lora_final.pt> <v17 lora_final.pt>        -> models/lifemate-v18 (run from lifemate/, needs the Qwen3.5-4B in the HF cache)
#
# v8  = LoRA trained on 1,545 train rows + 5,988 synthetic rows (training/README.md, "Rebuild order").
# v17 = the same recipe with the friend's 630 augmentation rows added (training/aug_exp.sh).
# Both are merged at strength 1.0 into the base layout, then averaged tensor by tensor (scripts/soup.py: the 248 tensors with a LoRA are averaged,
# the other 490 are identical and copied). The parameter count is that of the base model (4.66B). Public: v8 65.54, v17 66.14, v18 66.60 (same ASR).
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,10p "$0"; exit 2; }
export PYTHONPATH="${PYTHONPATH:-.}"
PY="${PYTHON:-python}"
"$PY" scripts/merge_lora.py --lora "$1" --lam 1.0 --out models/lifemate-v8 --overwrite
"$PY" scripts/merge_lora.py --lora "$2" --lam 1.0 --out models/lifemate-v17 --overwrite
"$PY" scripts/soup.py --models models/lifemate-v8 models/lifemate-v17 --out models/lifemate-v18 --overwrite
echo "done: models/lifemate-v18 (config: configs/qwen3.5-4b-sft-v18.json)"
