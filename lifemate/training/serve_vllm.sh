#!/usr/bin/env bash
# A fine-tuned model:  MODEL_PATH=outputs/sft/v1/merged MODEL=lifemate-sft bash serve_vllm.sh   (served under the name lifemate-sft)
# Starts the vLLM server the way run.sh expects it (port $VLLM_PORT, default 62555, GPU share $GPU_UTIL, default 0.22 of the card).
# If you host vLLM yourself, make sure of the same points:
#   - the served model name equals $MODEL (default Qwen/Qwen3.5-4B)
#   - context 16384 (the competition limit; our longest prompt is about 11.2k tokens plus 384 generated)
#   - no image / video input (Qwen3.5 ships a vision encoder that is not used)
#   - prefix caching on, if your vLLM supports it for this hybrid model (each sample re-sends its whole prompt at every step)
# The model comes from the HF cache in env.sh; HF_HUB_OFFLINE=1 here so that nothing is looked up or downloaded (set it to 0 to allow it).
# Flag names change between vLLM versions: put what your version wants into EXTRA_ARGS, e.g.
#   EXTRA_ARGS="--limit-mm-per-prompt image=0,video=0" bash serve_vllm.sh
#   EXTRA_ARGS="--enforce-eager" bash serve_vllm.sh        # if the start-up runs out of memory (no CUDA graphs: less memory, slower decode)
#   MM_LIMIT='{"image":0}' bash serve_vllm.sh              # the media limit (default: no image, no video; a model without video input wants only image)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
MM_LIMIT="${MM_LIMIT:-}"; [ -n "$MM_LIMIT" ] || MM_LIMIT='{"image":0,"video":0}'
echo "vLLM serves ${MODEL_PATH:-$MODEL} as $MODEL on physical GPU $GPU_ID (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES), port $VLLM_PORT, share $GPU_UTIL, model $MODEL"
nvidia-smi -i "$GPU_ID" --query-gpu=index,name,memory.used,memory.total --format=csv 2>/dev/null || true
exec vllm serve "${MODEL_PATH:-$MODEL}" \
  --served-model-name "$MODEL" \
  --host "${VLLM_HOST:-127.0.0.1}" --port "$VLLM_PORT" \
  --max-model-len 16384 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-num-seqs "$MAX_SEQS" \
  --enable-prefix-caching \
  --seed 0 \
  --limit-mm-per-prompt "$MM_LIMIT" \
  ${EXTRA_ARGS:-}
