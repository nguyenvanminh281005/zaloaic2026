#!/usr/bin/env bash
# The friend's augmentation of the failed train cases (inputs/augmentation/, built from run/outputs/train_errors_v8_gold.html: 123 train rows
# v8 still got wrong, 630 variants: paraphrases, other names / brands / rooms, other numbers and dates) added to the v8 recipe.
#
#   unset VLLM_URL; GPU_ID=7 setsid nohup bash aug_exp.sh all > outputs/aug_exp.log 2>&1 < /dev/null &      ~4.5 hours on one H100 (train ~3.9 h)
#   GPU_ID=7 bash aug_exp.sh import | train | eval | report                                                  one stage (each skips what is done)
#   GPU_ID=7 bash aug_exp.sh latest                the trained v17 on the newest ASR (ASR_TAG=g1f2_tta7, the friend's G1F2DM1_optuna_tta7), ~15 minutes, no training;
#                                                  report outputs/aug_exp_latest_report.txt (v17 against v8 on the same ASR: v8 + g1f2_tta7 = portal 65.54)
#
# v17_full_aug = v8_full_synth12 (FULL, synth12, GOLD_SHARE 0.25) + the 630 rows: 8,163 samples (1,545 real + 6,618 synthetic). FULL: dev and unseen_apps are in the
# training data, so dev measures nothing; the verdict is the public score, same settings as the 64.38 submission (D_e8_tta + guards +
# --recheck_new --opt_keep_said): submit outputs/public_v17_full_aug_asr_D_e8_tta_guards_flags/submission.jsonl and compare with 64.38 (v8).
# Differences under ~1.5 points are noise (public +-1.4). The report also counts how many samples' state differs from the v8 run.
#
# Import (tools/synth_import.py, own environments of the friend's rows): every row is replayed through ToolEnv and must give the friend's
# results; "src" = "ext:aug_v8" (a synthetic row: its request and history are its own text, the history is not read from the k-fold ASR of
# its source, because the names in it changed), "src_real" = the train row it came from, which the BM25 examples must never offer it
# (offered, every one of the first 40 rows copies the answer of its own source).
# Needs outputs/synth/synth12 (ids_keep.txt, data/shot_results.json), outputs/asr_kfold/asr_train_kfold.json, the Qwen3.5-4B in the HF cache.
set -euo pipefail
unset VLLM_URL
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
VE="${VE:-/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr}"
FE="${FE:-/xserver/xapps/conda-envs/tanpn-py310-paddle}"
export CONDA_ENV="$VE" GPU_ID="${GPU_ID:-0}" VLLM_PORT="${VLLM_PORT:-62595}"
export VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
OUT="$RUN_DIR/outputs"
N="${SFT_NAME:-v17_full_aug}"
SY="$OUT/synth/synth12aug"
FLAGS="--recheck_new --opt_keep_said"
say() { echo; echo "######## $(date '+%m-%d %H:%M') $*"; }

stage_import() {
  say "import the augmentation into synth12 -> synth12aug"
  [ -f inputs/augmentation/output/train/train.jsonl ] || { echo "no inputs/augmentation/output/train/train.jsonl (sync inputs/augmentation/)"; exit 2; }
  [ -s "$SY/ids_keep.txt" ] && { echo "skip: $SY exists"; return; }
  "$PYTHON" tools/synth_import.py --src inputs/augmentation/output --name aug_v8 --base "$OUT/synth/synth12" --out "$SY"
  [ "$(grep -c . "$SY/ids_keep.txt")" -eq 6618 ] || echo "NOTE: expected 5,988 (synth12) + 630 = 6,618 kept rows, got $(grep -c . "$SY/ids_keep.txt")"
}

stage_train() {
  stage_import
  say "train $N (FULL, synth12aug)"
  common=(FULL=1 SYNTH=synth12aug SFT_NAME="$N" GOLD_SHARE=0.25 LAMS=1.0)
  [ -s "$OUT/sft/data/train_$N.jsonl" ] || env "${common[@]}" CONDA_ENV="$VE" bash noisy_sft.sh data
  grep -E "synthetic samples" "$OUT/sft/data/build_$N.log" || true
  [ -s "$OUT/sft/$N/lora_final.pt" ] || env -u PYTHON "${common[@]}" CONDA_ENV="$FE" bash noisy_sft.sh train
  [ -f "$OUT/sft/$N/merged/config.json" ] || env -u PYTHON SFT_NAME="$N" CONDA_ENV="$FE" bash run.sh sft_merge
}

stage_eval() {
  say "public run, D_e8_tta + guards + $FLAGS"
  [ -f "$OUT/sft/$N/merged/config.json" ] || { echo "no $OUT/sft/$N/merged: run the train stage"; exit 2; }
  [ -s "$OUT/public_${N}_asr_D_e8_tta_guards_flags/submission.jsonl" ] \
    || LLM_FLAGS="$FLAGS" MODEL_NAME="$N" SUFFIX=_guards_flags ONLY=public TAGS=D_e8_tta bash asr_friend_pub.sh | tail -n 4
}

stage_report() {
  say "report"
  v8="$OUT/public_v8_full_synth12_asr_D_e8_tta_guards_flags"; a="$OUT/public_${N}_asr_D_e8_tta_guards_flags"
  st() { grep -E "^(calls per sample|sys.ask_missing_info|empty submission|stopped as stuck)" "$1/stats.txt" 2>/dev/null | tr -s ' ' | tr '\n' ';'; }
  {
    echo "== v8 + the augmentation of the failed train cases ($N), public, D_e8_tta + guards + $FLAGS, $(date '+%m-%d %H:%M')"
    echo "v8_full_synth12 (portal 64.38): $(st "$v8")"
    echo "$N (portal: submit and read it): $(st "$a")"
    echo "validate: $(tail -n 1 "$a/validate.txt" 2>/dev/null)"
    [ -f "$v8/preds_pub.jsonl" ] && [ -f "$a/preds_pub.jsonl" ] && "$PYTHON" tools/public_diff.py "$v8" "$a" --names v8 "$N" --examples 0 | head -n 40 || true
    echo "submission: $a/submission.jsonl"
  } 2>&1 | tee "$OUT/aug_exp_report.txt"
}

stage_latest() {  # no training: the finished v17 on another ASR set (inputs/asr_pub_$ASR_TAG.json must exist: asr_friend_pub.sh makes it from inputs/asr_friend/)
  local tag="${ASR_TAG:-g1f2_tta7}"
  say "public run of $N, $tag + guards + $FLAGS"
  [ -f "$OUT/sft/$N/merged/config.json" ] || { echo "no $OUT/sft/$N/merged: run the train stage"; exit 2; }
  [ -s "$OUT/public_${N}_asr_${tag}_guards_flags/submission.jsonl" ] \
    || LLM_FLAGS="$FLAGS" MODEL_NAME="$N" SUFFIX=_guards_flags ONLY=public TAGS="$tag" bash asr_friend_pub.sh | tail -n 4
  local v8="$OUT/public_v8_full_synth12_asr_${tag}_guards_flags" a="$OUT/public_${N}_asr_${tag}_guards_flags" old="$OUT/public_${N}_asr_D_e8_tta_guards_flags"
  st() { grep -E "^(calls per sample|sys.ask_missing_info|empty submission|stopped as stuck)" "$1/stats.txt" 2>/dev/null | tr -s ' ' | tr '\n' ';'; }
  {
    echo "== $N on ASR $tag, public, guards + $FLAGS, $(date '+%m-%d %H:%M')"
    echo "v8_full_synth12 on $tag (portal 65.54 for g1f2_tta7): $(st "$v8")"
    echo "$N on $tag (portal: submit and read it):             $(st "$a")"
    echo "$N on D_e8_tta (portal: your reading):               $(st "$old")"
    echo "validate: $(tail -n 1 "$a/validate.txt" 2>/dev/null)"
    echo "-- $N against v8 on the same ASR (same transcripts: the calls that differ are the models' own)"
    [ -f "$v8/preds_pub.jsonl" ] && [ -f "$a/preds_pub.jsonl" ] && "$PYTHON" tools/public_diff.py "$v8" "$a" --names v8 "$N" --examples 0 | head -n 40 || true
    echo "submission: $a/submission.jsonl"
  } 2>&1 | tee "$OUT/aug_exp_latest_report.txt"
}

case "${1:-}" in
  import) stage_import ;;
  train) stage_train ;;
  eval) stage_eval ;;
  report) stage_report ;;
  latest) stage_latest ;;
  all) stage_train; stage_eval; stage_report ;;
  *) sed -n 2,24p "$0"; exit 2 ;;
esac
