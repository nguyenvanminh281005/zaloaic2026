#!/usr/bin/env bash
# Shared settings. Every script of run/ sources this file; override any value by exporting it before the call,
# e.g.  VLLM_URL=http://127.0.0.1:9000/v1 bash run.sh public
RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR

# Hugging Face cache shared on the server. Files already in it are used as they are, nothing is downloaded again.
export HF_HOME="${HF_HOME:-/data/home/xdep/jupyterhub/users/data/cache}"
# export HF_HUB_OFFLINE=1   # uncomment when the cache is complete and the server cannot reach the Hub

export MODEL="${MODEL:-Qwen/Qwen3.5-4B}"             # name the vLLM server serves (--served-model-name)
export TOKENIZER="${TOKENIZER:-Qwen/Qwen3.5-4B}"     # tokenizer + chat template (also for a fine-tuned model: it keeps the base tokenizer)
export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-4B}"   # what sft/train_lora.py starts from
export VLLM_PORT="${VLLM_PORT:-62555}"
export VLLM_URL="${VLLM_URL:-http://127.0.0.1:$VLLM_PORT/v1}"
export GPU_UTIL="${GPU_UTIL:-0.22}"                   # share of the card for vLLM (serve_vllm.sh)
export MAX_SEQS="${MAX_SEQS:-32}"                     # sequences vLLM runs at once; with 0.22 of 80 GB the KV cache is small (vLLM prints its real size at start-up), so keep it low
export CONC="${CONC:-32}"                             # requests in flight from the client (the episodes of one step are sent together; vLLM queues the rest)

# The conda environment of the server (python 3, torch 2.13, transformers 5.15, vllm 0.28): when it exists, its bin/ goes first in PATH so that
# `python3` and `vllm` come from it whatever the shell has activated, and PYTHON points at it. CONDA_ENV=/other/env uses another one;
# CONDA_ENV= (empty) turns this off and keeps the python3 / vllm of your shell (the laptop has no such folder: the fallback is the same).
# PYTHON=/path/to/python still wins (asr_kfold.sh: a separate environment for packages you do not want in this one).
CONDA_ENV="${CONDA_ENV-/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr}"
if [ -n "$CONDA_ENV" ] && [ -x "$CONDA_ENV/bin/python" ]; then
  case "$PATH" in "$CONDA_ENV/bin:"*) ;; *) export PATH="$CONDA_ENV/bin:$PATH" ;; esac   # not again if it is already first (scripts source this file one inside the other)
  export PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
fi
export PYTHON="${PYTHON:-python3}"

# The physical GPU for everything started from these scripts (vLLM and any python): number 7. Inside a process it shows up as cuda:0.
# Forced on purpose (a CUDA_VISIBLE_DEVICES set by the shell or the hub is overridden); use GPU_ID=3 bash ... to pick another one.
export GPU_ID="${GPU_ID:-7}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

export PYTHONDONTWRITEBYTECODE=1                     # never write __pycache__ next to the data
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1                           # progress lines appear at once, also through tee
export TOKENIZERS_PARALLELISM=false
