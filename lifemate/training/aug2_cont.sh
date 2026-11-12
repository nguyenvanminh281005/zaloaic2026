#!/usr/bin/env bash
# CONTINUE v17's training with the friend's round-2 augmentation (the from-scratch version is aug2_exp.sh: ~5 h). No retraining from the base:
# v17's LoRA (outputs/sft/v17_full_aug/lora_final.pt) is the starting point, trained further on the 700 new rows + a replay of old rows.
#
#   unset VLLM_URL; GPU_ID=<card> setsid nohup bash aug2_cont.sh all > outputs/aug2_cont.log 2>&1 < /dev/null &     ~1.5 hours on one H100 (train ~1 h)
#   GPU_ID=<card> bash aug2_cont.sh import | data | train | eval | soup | report                                  one stage (each skips what is done)
#   REPLAY=2800 LR=3e-5 EPOCHS=1 SFT_NAME=v19c_lr3 GPU_ID=<card> bash aug2_cont.sh all                           other settings, under another name
#   SOUP_MODELS="v8_full_synth12 v17_full_aug v19c_cont_aug2" SOUP_NAME=v20c_soup3 bash aug2_cont.sh soup          (these are the defaults, with the names below)
#
# Data: the v19 sample file (v17's 8,163 samples + the 700 new rows, built exactly like v17's: FULL, synth12aug2, GOLD_SHARE 0.25, loo examples),
# of which the 700 rows (id aug_r2v2_*) + REPLAY random other samples (default 1,400 = 2 per new row, fixed seed) are trained on, EPOCHS times
# (default 2): 2,100 samples x 2 = about 4,200 sample passes = a quarter of v17's. LR 5e-5 (half of v17's 1e-4), a fresh AdamW with the usual warmup
# + cosine. Without replay the model would drift to the new rows only (rare tools, paraphrases); LoRA rank 16 / alpha 32 as v17 (checked on loading).
# It is not the same model as aug2_exp.sh's v19 (that one sees every old row twice again): a faster, cheaper approximation. Merge into the base by
# train_lora.py itself (lora_final.pt -> merged/). Verdict = public score, same settings as 66.14 / 66.60 (g1f2_tta7, guards, --recheck_new
# --opt_keep_said); differences under ~1.5 points are noise. FULL: dev measures nothing.
# Needs: inputs/augmentation_r2v2/ (the friend's round2_v2 folder), outputs/synth/synth12aug (aug_exp.sh import), outputs/sft/v17_full_aug/lora_final.pt,
# outputs/asr_kfold/asr_train_kfold.json.
set -euo pipefail
unset VLLM_URL
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
VE="${VE:-/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr}"
FE="${FE:-/xserver/xapps/conda-envs/tanpn-py310-paddle}"
export CONDA_ENV="$VE" GPU_ID="${GPU_ID:-0}" VLLM_PORT="${VLLM_PORT:-62601}"
export VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
OUT="$RUN_DIR/outputs"
N="${SFT_NAME:-v19c_cont_aug2}"
INIT="${INIT_LORA:-$OUT/sft/v17_full_aug/lora_final.pt}"
SRC="${AUG2_SRC:-inputs/augmentation_r2v2}"
BASE="$OUT/synth/synth12aug"
SY="$OUT/synth/synth12aug2"
FULLNAME="${DATA_NAME:-v19_full_aug2}"            # the name of the full data file (shared with aug2_exp.sh)
FULLDATA="$OUT/sft/data/train_$FULLNAME.jsonl"
MIX="$OUT/sft/data/train_${N}_mix.jsonl"
REPLAY="${REPLAY:-1400}"; LR="${LR:-5e-5}"; EPOCHS="${EPOCHS:-2}"
TAG="${ASR_TAG:-g1f2_tta7}"
SOUP_MODELS="${SOUP_MODELS:-v8_full_synth12 v17_full_aug $N}"
SOUP_NAME="${SOUP_NAME:-v20c_soup3}"
FLAGS="--recheck_new --opt_keep_said"
say() { echo; echo "######## $(date '+%m-%d %H:%M') $*"; }
st() { grep -E "^(calls per sample|sys.ask_missing_info|empty submission|stopped as stuck)" "$1/stats.txt" 2>/dev/null | tr -s ' ' | tr '\n' ';'; }
pubdir() { echo "$OUT/public_${1}_asr_${TAG}_guards_flags"; }

stage_import() {
  say "import round 2 into synth12aug -> synth12aug2"
  [ -f "$SRC/train/train.jsonl" ] && [ -f "$SRC/manifest.jsonl" ] || { echo "no $SRC/train/train.jsonl or manifest.jsonl: sync Downloads/augmentation_round2_v2/augmentation/round2_v2 to run/$SRC on the server"; exit 2; }
  [ -s "$BASE/ids_keep.txt" ] || { echo "no $BASE: run 'bash aug_exp.sh import' first"; exit 2; }
  [ -s "$SY/ids_keep.txt" ] && { echo "skip: $SY exists"; return; }
  "$PYTHON" tools/synth_import.py --src "$SRC" --name aug_r2v2 --base "$BASE" --out "$SY"
  [ "$(grep -c . "$SY/ids_keep.txt")" -eq 7318 ] || echo "NOTE: expected 7,318 kept rows, got $(grep -c . "$SY/ids_keep.txt")"
}

stage_data() {
  stage_import
  say "data: the full v19 sample file, then the mix (new rows + $REPLAY replayed)"
  if [ ! -s "$FULLDATA" ]; then
    FULL=1 SYNTH=synth12aug2 SFT_NAME="$FULLNAME" GOLD_SHARE=0.25 LAMS=1.0 CONDA_ENV="$VE" bash noisy_sft.sh data
  fi
  [ -s "$MIX" ] && { echo "skip: $MIX exists"; return; }
  "$PYTHON" - "$FULLDATA" "$MIX" "$REPLAY" <<'PY'
import json, random, sys
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [l for l in open(src, encoding="utf-8") if l.strip()]
ids = [json.loads(l)["id"] for l in rows]
new = [l for l, i in zip(rows, ids) if i.startswith("aug_r2v2_")]
old = [l for l, i in zip(rows, ids) if not i.startswith("aug_r2v2_")]
if len(new) != 700:
    sys.exit(f"expected 700 rows with id aug_r2v2_*, found {len(new)} in {src}")
rep = random.Random(2026).sample(old, min(k, len(old)))
mix = new + rep
random.Random(7).shuffle(mix)
open(dst, "w", encoding="utf-8").writelines(mix)
print(f"{len(new)} new + {len(rep)} replayed of {len(old)} old = {len(mix)} samples -> {dst}")
PY
}

stage_train() {
  stage_data
  say "train $N from $INIT (lr $LR, $EPOCHS epochs over the mix)"
  [ -f "$INIT" ] || { echo "no $INIT (v17's lora_final.pt)"; exit 2; }
  if [ -s "$OUT/sft/$N/lora_final.pt" ] && [ -f "$OUT/sft/$N/merged/config.json" ]; then echo "skip: $N is trained and merged"; return; fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    free_mb=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "GPU $GPU_ID: $((free_mb / 1024)) GB free"
    [ "$((free_mb / 1024))" -ge "${NEED_GB:-50}" ] || { echo "GPU $GPU_ID has less than ${NEED_GB:-50} GB free; pick another card with GPU_ID=..."; exit 2; }
  fi
  mkdir -p "$OUT/sft/$N"
  if [ ! -s "$OUT/sft/$N/lora_final.pt" ]; then
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$FE/bin/python" sft/train_lora.py --model "${BASE_MODEL:-Qwen/Qwen3.5-4B}" --data "$MIX" --out "$OUT/sft/$N" \
      --init_lora "$INIT" --lr "$LR" --epochs "$EPOCHS" 2>&1 | tee "$OUT/sft/$N/train.log"
  fi
  [ -f "$OUT/sft/$N/merged/config.json" ] || env -u PYTHON GPU_ID="$GPU_ID" SFT_NAME="$N" CONDA_ENV="$FE" bash run.sh sft_merge
}

public_run() {
  [ -f "$OUT/sft/$1/merged/config.json" ] || { echo "no $OUT/sft/$1/merged"; exit 2; }
  [ -s "$(pubdir "$1")/submission.jsonl" ] || LLM_FLAGS="$FLAGS" MODEL_NAME="$1" SUFFIX=_guards_flags ONLY=public TAGS="$TAG" bash asr_friend_pub.sh | tail -n 4
}

stage_eval() { say "public run of $N, $TAG + guards + $FLAGS"; public_run "$N"; }

stage_soup() {
  say "soup $SOUP_NAME = equal average of: $SOUP_MODELS"
  local dirs=() m
  for m in $SOUP_MODELS; do [ -f "$OUT/sft/$m/merged/config.json" ] || { echo "no $OUT/sft/$m/merged"; exit 2; }; dirs+=("$OUT/sft/$m/merged"); done
  if [ ! -f "$OUT/sft/$SOUP_NAME/merged/config.json" ]; then
    mkdir -p "$OUT/sft/$SOUP_NAME"
    "$FE/bin/python" sft/soup.py --models "${dirs[@]}" --out "$OUT/sft/$SOUP_NAME/merged" | tee "$OUT/sft/$SOUP_NAME/soup.log"
  else echo "skip: $OUT/sft/$SOUP_NAME/merged exists"; fi
  public_run "$SOUP_NAME"
}

stage_report() {
  say "report"
  {
    echo "== v17 continued with round 2 (+ soup), public, ASR $TAG, guards + $FLAGS, $(date '+%m-%d %H:%M')"
    for m in v8_full_synth12 v17_full_aug v18_soup_v8_v17 "$N" "$SOUP_NAME"; do
      [ -d "$(pubdir "$m")" ] && echo "$m: $(st "$(pubdir "$m")")   $(tail -n 1 "$(pubdir "$m")/validate.txt" 2>/dev/null)"
    done
    for m in "$N" "$SOUP_NAME"; do
      for ref in v17_full_aug v18_soup_v8_v17; do
        [ -f "$(pubdir "$ref")/preds_pub.jsonl" ] && [ -f "$(pubdir "$m")/preds_pub.jsonl" ] && { "$PYTHON" tools/public_diff.py "$(pubdir "$ref")" "$(pubdir "$m")" --names "$ref" "$m" --examples 0 | head -n 6 || true; }
      done
      echo "submission $m: $(pubdir "$m")/submission.jsonl"
    done
    echo "portal references on g1f2_tta7: v8 65.54, v17 66.14, v18 soup 66.60"
  } 2>&1 | tee "$OUT/aug2_cont_report.txt"
}

case "${1:-}" in
  import) stage_import ;;
  data) stage_data ;;
  train) stage_train ;;
  eval) stage_eval ;;
  soup) stage_soup ;;
  report) stage_report ;;
  all) stage_train; stage_eval; stage_soup; stage_report ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac
