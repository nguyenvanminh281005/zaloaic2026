#!/usr/bin/env bash
set -euo pipefail

# Cài đặt vLLM tương thích chuẩn với torch==2.11.0+cu128 & torchvision==0.26.0+cu128
# Tuyệt đối không nâng cấp sang torch 2.13 CPU!
pip install "vllm==0.26.0" --extra-index-url https://download.pytorch.org/whl/cu128 \
    duckdb openpyxl rapidfuzz sqlglot pytest openai python-dotenv peft accelerate datasets bitsandbytes trl

SITE_PKGS="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="${SITE_PKGS}/nvidia/cu13/lib:${SITE_PKGS}/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"
python3 -c "import torch, vllm; print('SUCCESS! torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| vllm:', vllm.__version__)"
