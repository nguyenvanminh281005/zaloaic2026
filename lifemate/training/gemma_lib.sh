#!/usr/bin/env bash
# Serve Gemma 4 31B with vLLM 0.28 on this machine (OpenAI-compatible, Gemma 4 tool-call and reasoning parsers). Sourced by gemma_eval.sh and
# synth_data.sh after env.sh; needs GEMMA (HF id), GPU_ID, VLLM_PORT.
#   gemma_serve LOG      start it, wait until it answers (exports MODEL=gemma-4-31b and VLLM_URL); vllm_stop (serve_lib.sh) stops it, also on exit
# Settings measured on 8/11 (H100 80 GB, bf16 weights 59 GiB):
#   - env.sh set GPU_UTIL / MAX_SEQS for the 4B: Gemma has its own GEMMA_GPU_UTIL (0.95) and GEMMA_MAX_SEQS (16).
#   - Gemma 4 takes images and video: both off, or vLLM reserves memory for them.
#   - The KV cache of Gemma 4 is large (~0.84 MiB per token in bf16): at 0.90 one 16k request did not fit (10.4 GiB left, 13.76 needed), so the
#     KV cache is fp8 by default (GEMMA_KV=auto keeps bf16; with FP8 weights, e.g. GEMMA=RedHatAI/gemma-4-31B-it-FP8-block, bf16 fits).
#   - An fp8 KV cache makes vLLM pick FlashInfer, which refuses Gemma 4's sliding-window layers on SM90: Triton attention instead (GEMMA_ATTN).
GEMMA="${GEMMA:-google/gemma-4-31B-it}"

gemma_serve() {  # log
  export MODEL=gemma-4-31b GPU_UTIL="${GEMMA_GPU_UTIL:-0.95}" MAX_SEQS="${GEMMA_MAX_SEQS:-16}" MM_LIMIT='{"image":0,"video":0}'
  local attn=""; [ "${GEMMA_KV:-fp8}" = auto ] || attn="--attention-backend ${GEMMA_ATTN:-TRITON_ATTN}"
  export EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 --chat-template $RUN_DIR/templates/tool_chat_template_gemma4.jinja --kv-cache-dtype ${GEMMA_KV:-fp8} $attn ${GEMMA_ARGS:-}"
  export VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1"
  source "$RUN_DIR/serve_lib.sh"
  vllm_check_free
  if command -v nvidia-smi >/dev/null 2>&1; then
    local free_gb need_gb
    free_gb=$(( $(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ') / 1024 ))
    need_gb=$(awk -v u="$GPU_UTIL" 'BEGIN{print int(u * 80 + 0.5)}')
    echo "GPU $GPU_ID: $free_gb GB free"
    [ "$free_gb" -ge "$need_gb" ] || { echo "GPU $GPU_ID has $free_gb GB free, GEMMA_GPU_UTIL $GPU_UTIL needs ~$need_gb (pick another GPU_ID, or GEMMA=...FP8... with GEMMA_GPU_UTIL=0.6)"; exit 2; }
  fi
  mkdir -p "$(dirname "$1")"
  vllm_start "$GEMMA" "$1"
}
