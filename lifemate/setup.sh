#!/usr/bin/env bash
# One-command setup on a rented Linux GPU machine (run from lifemate/):
#   bash setup.sh                     # libs + default models + checks
#   MODELS="Qwen/Qwen3.5-4B" bash setup.sh
#   DATA_URL=<direct link to a zip of data/lifemate> bash setup.sh
# Code and data come from the local machine via experiments/legacy/sync_vast.sh (the repo is private); DATA_URL is an alternative for the data.
set -euo pipefail
cd "$(dirname "$0")"

# first two are enough for a first submission; the rest are only for comparisons
MODELS=${MODELS:-"openai/whisper-large-v3-turbo Qwen/Qwen3.5-4B Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3-ASR-0.6B-hf vinai/PhoWhisper-medium"}
DATA=../data/lifemate
export HF_HOME=${HF_HOME:-$PWD/models/hf}  # Vast images preset HF_HOME=/workspace/.hf_home; models/ is git-ignored in lifemate/

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== Python env (.venv, Python 3.12)"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-gpu.txt
.venv/bin/python -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), '| vllm', vllm.__version__, '| transformers', transformers.__version__)"

echo "== Models -> $HF_HOME"
for m in $MODELS; do
  .venv/bin/python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$m"
done

echo "== Data"  # last: models download while the data is still being pushed from the local machine
if [ ! -f "$DATA/train/train.jsonl" ]; then
  if [ -z "${DATA_URL:-}" ]; then
    echo "No data at $DATA. From the local machine run:  bash experiments/legacy/sync_vast.sh push-data"
    echo "or rerun with DATA_URL=<zip link>."
    exit 1
  fi
  mkdir -p "$DATA"
  if [[ "$DATA_URL" == *drive.google.com* ]]; then
    uv pip install --python .venv/bin/python -q gdown
    .venv/bin/gdown --fuzzy "$DATA_URL" -O /tmp/lifemate_data.zip
  else
    curl -L --fail "$DATA_URL" -o /tmp/lifemate_data.zip
  fi
  unzip -q -o /tmp/lifemate_data.zip -d /tmp/lifemate_unzip
  rm -rf /tmp/lifemate_unzip/__MACOSX
  src=$(dirname "$(find /tmp/lifemate_unzip -name train.jsonl | head -1)")/..
  cp -r "$src"/. "$DATA"/
  rm -rf /tmp/lifemate_data.zip /tmp/lifemate_unzip
fi
ls "$DATA"

echo "== Checks"
PYTHONPATH=. .venv/bin/python -m pytest -q
echo "Setup done. export HF_HOME=$HF_HOME before running the scripts."
