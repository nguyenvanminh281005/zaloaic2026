#!/usr/bin/env bash
# Model soup: the weight average of v8_full_synth12 and v17_full_aug (two fine-tunes of the same base; they disagree on 50% of the public
# samples that call a new tool, 20% elsewhere), then the public run with the settings of the 66.14 / 65.54 submissions. No training.
#
#   unset VLLM_URL; GPU_ID=<card> setsid nohup bash soup_exp.sh all > outputs/soup_exp.log 2>&1 < /dev/null &     ~25 minutes (soup ~5 min CPU, run ~15 min)
#   GPU_ID=<card> bash soup_exp.sh soup | eval | report        one stage (each skips what is done)
#   W="0.3 0.7" SFT_NAME=v18_soup_w37 bash soup_exp.sh all     other weights (v8 first, v17 second), under another name
#   ASR_TAG=D_e8_tta bash soup_exp.sh all                      another ASR set (default g1f2_tta7)
#
# Verdict = the portal: submit outputs/public_<name>_asr_g1f2_tta7_guards_flags/submission.jsonl, compare with 66.14 (v17) and 65.54 (v8).
# Under ~1.5 points is noise. Both parents are FULL models, so dev measures nothing. Needs ~10 GB free disk and RAM.
set -euo pipefail
unset VLLM_URL
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
VE="${VE:-/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr}"
FE="${FE:-/xserver/xapps/conda-envs/tanpn-py310-paddle}"
export CONDA_ENV="$VE" GPU_ID="${GPU_ID:-0}" VLLM_PORT="${VLLM_PORT:-62597}"
export VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
OUT="$RUN_DIR/outputs"
N="${SFT_NAME:-v18_soup_v8_v17}"
A="${SOUP_A:-v8_full_synth12}"; B="${SOUP_B:-v17_full_aug}"
TAG="${ASR_TAG:-g1f2_tta7}"
FLAGS="--recheck_new --opt_keep_said"
say() { echo; echo "######## $(date '+%m-%d %H:%M') $*"; }

stage_soup() {
  say "soup $A + $B -> $N (weights ${W:-equal})"
  for m in "$A" "$B"; do [ -f "$OUT/sft/$m/merged/config.json" ] || { echo "no $OUT/sft/$m/merged"; exit 2; }; done
  [ -f "$OUT/sft/$N/merged/config.json" ] && { echo "skip: $OUT/sft/$N/merged exists"; return; }
  mkdir -p "$OUT/sft/$N"
  # shellcheck disable=SC2086
  "$FE/bin/python" sft/soup.py --models "$OUT/sft/$A/merged" "$OUT/sft/$B/merged" --out "$OUT/sft/$N/merged" ${W:+--weights $W} | tee "$OUT/sft/$N/soup.log"
}

stage_eval() {
  say "public run of $N, $TAG + guards + $FLAGS"
  [ -f "$OUT/sft/$N/merged/config.json" ] || { echo "no $OUT/sft/$N/merged: run the soup stage"; exit 2; }
  [ -s "$OUT/public_${N}_asr_${TAG}_guards_flags/submission.jsonl" ] \
    || LLM_FLAGS="$FLAGS" MODEL_NAME="$N" SUFFIX=_guards_flags ONLY=public TAGS="$TAG" bash asr_friend_pub.sh | tail -n 4
}

stage_report() {
  say "report"
  local s="$OUT/public_${N}_asr_${TAG}_guards_flags"
  st() { grep -E "^(calls per sample|sys.ask_missing_info|empty submission|stopped as stuck)" "$1/stats.txt" 2>/dev/null | tr -s ' ' | tr '\n' ';'; }
  {
    echo "== soup $N = $A + $B (weights ${W:-equal}), public, ASR $TAG, guards + $FLAGS, $(date '+%m-%d %H:%M')"
    for m in "$A" "$B"; do echo "$m: $(st "$OUT/public_${m}_asr_${TAG}_guards_flags")"; done
    echo "$N: $(st "$s")"
    echo "validate: $(tail -n 1 "$s/validate.txt" 2>/dev/null)"
    for m in "$A" "$B"; do
      p="$OUT/public_${m}_asr_${TAG}_guards_flags"
      [ -f "$p/preds_pub.jsonl" ] && [ -f "$s/preds_pub.jsonl" ] && { "$PYTHON" tools/public_diff.py "$p" "$s" --names "$m" "$N" --examples 0 | head -n 12 || true; }
    done
    echo "submission: $s/submission.jsonl   (portal: v17 66.14, v8 65.54 on g1f2_tta7)"
  } 2>&1 | tee "$OUT/soup_exp_report.txt"
}

case "${1:-}" in
  soup) stage_soup ;;
  eval) stage_eval ;;
  report) stage_report ;;
  all) stage_soup; stage_eval; stage_report ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac
