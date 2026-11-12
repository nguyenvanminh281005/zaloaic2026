#!/usr/bin/env bash
# FROM SCRATCH (the other script, aug2_cont.sh, continues v17's LoRA instead: ~1 h).
# The friend's round-2 augmentation (inputs/augmentation_r2v2/, = Downloads/augmentation_round2_v2/augmentation/round2_v2: 700 text-only rows,
# 117 paraphrase + 380 entity + 203 both, from 178 train sources, 250 of them "rare" tool groups) added to the v17 recipe, then a soup.
#
#   unset VLLM_URL; GPU_ID=<card> setsid nohup bash aug2_exp.sh all > outputs/aug2_exp.log 2>&1 < /dev/null &     ~5.5 hours on one H100 (train ~4.9 h)
#   GPU_ID=<card> bash aug2_exp.sh import | train | eval | soup | report                                        one stage (each skips what is done)
#   ASR_TAG=D_e8_tta GPU_ID=<card> bash aug2_exp.sh eval                                                        another ASR set (default g1f2_tta7)
#   SOUP_MODELS="v8_full_synth12 v17_full_aug v19_full_aug2" SOUP_NAME=v20_soup3 bash aug2_exp.sh soup          which models the soup averages (these are the defaults)
#
# v19_full_aug2 = v17_full_aug's data (v8_full_synth12 + the 630 rows of round 1) + the 700 rows of round 2: 8,863 samples. The friend's README: add round 2
# to train + round 1, and never together with the older round 2. FULL: dev and unseen_apps are in the training data (168 of the 700 rows come from dev
# sources), so dev measures nothing; the verdict is the public score with the settings of the 66.14 / 66.60 submissions (guards + --recheck_new
# --opt_keep_said). Compare: v17 66.14, v8 65.54, v18 soup 66.60 (all g1f2_tta7). Differences under ~1.5 points are noise (public +-1.4).
# The soup is the equal average of the models in SOUP_MODELS (sft/soup.py), no training, public run ~15 minutes.
#
# Import (tools/synth_import.py): every row is replayed through ToolEnv and must give the friend's results; "src" = "ext:aug_r2v2", "src_real" = its train
# source (kept out of its own BM25 examples). These rows have no augmentation.state_hash (the replay of the tool results is the check).
# Needs outputs/synth/synth12aug (made by aug_exp.sh import), outputs/asr_kfold/asr_train_kfold.json, the Qwen3.5-4B in the HF cache.
set -euo pipefail
unset VLLM_URL
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
VE="${VE:-/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr}"
FE="${FE:-/xserver/xapps/conda-envs/tanpn-py310-paddle}"
export CONDA_ENV="$VE" GPU_ID="${GPU_ID:-0}" VLLM_PORT="${VLLM_PORT:-62599}"
export VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
OUT="$RUN_DIR/outputs"
N="${SFT_NAME:-v19_full_aug2}"
SRC="${AUG2_SRC:-inputs/augmentation_r2v2}"
BASE="$OUT/synth/synth12aug"
SY="$OUT/synth/synth12aug2"
TAG="${ASR_TAG:-g1f2_tta7}"
SOUP_MODELS="${SOUP_MODELS:-v8_full_synth12 v17_full_aug $N}"
SOUP_NAME="${SOUP_NAME:-v20_soup3}"
FLAGS="--recheck_new --opt_keep_said"
say() { echo; echo "######## $(date '+%m-%d %H:%M') $*"; }
st() { grep -E "^(calls per sample|sys.ask_missing_info|empty submission|stopped as stuck)" "$1/stats.txt" 2>/dev/null | tr -s ' ' | tr '\n' ';'; }
pubdir() { echo "$OUT/public_${1}_asr_${TAG}_guards_flags"; }

stage_import() {
  say "import round 2 into synth12aug -> synth12aug2"
  [ -f "$SRC/train/train.jsonl" ] && [ -f "$SRC/manifest.jsonl" ] || { echo "no $SRC/train/train.jsonl or manifest.jsonl (sync Downloads/augmentation_round2_v2/augmentation/round2_v2 to run/$SRC)"; exit 2; }
  [ -s "$BASE/ids_keep.txt" ] || { echo "no $BASE: run 'bash aug_exp.sh import' first"; exit 2; }
  [ -s "$SY/ids_keep.txt" ] && { echo "skip: $SY exists"; return; }
  "$PYTHON" tools/synth_import.py --src "$SRC" --name aug_r2v2 --base "$BASE" --out "$SY"
  [ "$(grep -c . "$SY/ids_keep.txt")" -eq 7318 ] || echo "NOTE: expected 6,618 (synth12aug) + 700 = 7,318 kept rows, got $(grep -c . "$SY/ids_keep.txt")"
}

stage_train() {
  stage_import
  say "train $N (FULL, synth12aug2)"
  common=(FULL=1 SYNTH=synth12aug2 SFT_NAME="$N" GOLD_SHARE=0.25 LAMS=1.0)
  [ -s "$OUT/sft/data/train_$N.jsonl" ] || env "${common[@]}" CONDA_ENV="$VE" bash noisy_sft.sh data
  grep -E "synthetic samples" "$OUT/sft/data/build_$N.log" || true
  [ -s "$OUT/sft/$N/lora_final.pt" ] || env -u PYTHON "${common[@]}" CONDA_ENV="$FE" bash noisy_sft.sh train
  [ -f "$OUT/sft/$N/merged/config.json" ] || env -u PYTHON GPU_ID="$GPU_ID" SFT_NAME="$N" CONDA_ENV="$FE" bash run.sh sft_merge
}

public_run() {  # $1 = model name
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
    echo "== round-2 augmentation + soup, public, ASR $TAG, guards + $FLAGS, $(date '+%m-%d %H:%M')"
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
  } 2>&1 | tee "$OUT/aug2_exp_report.txt"
}

case "${1:-}" in
  import) stage_import ;;
  train) stage_train ;;
  eval) stage_eval ;;
  soup) stage_soup ;;
  report) stage_report ;;
  all) stage_train; stage_eval; stage_soup; stage_report ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac
