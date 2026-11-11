#!/usr/bin/env bash
# The best LLM so far (v6_synth1, public 61.83 with our medium ASR) on other transcripts: a public submission and a dev score per transcript set.
#
#   GPU_ID=3 bash asr_friend_pub.sh                       the friend's D_specaug_e8 and D_specaug_e8_tta, public + dev
#   ONLY=dev GPU_ID=3 bash asr_friend_pub.sh               dev only (ONLY=public: public only)
#   TAGS="D_e8_tta" GPU_ID=3 bash asr_friend_pub.sh        one of them (avg_tta = avg_D_M1_tta, g1f2_tta7 = G1F2DM1_optuna_tta7, 11/11: public only, no train__ file)
#   SUFFIX=_guards ONLY=public TAGS="D_e8_tta" ...           public run into outputs/public_<MODEL>_asr_<TAG>_guards (run.sh guards are on since 9/11)
#   MODEL_NAME=v7_full_synth1 GPU_ID=3 bash asr_friend_pub.sh    another merged model (outputs/sft/<MODEL_NAME>/merged); its dev part needs
#                                                         outputs/asrgap_<MODEL_NAME>_lam1.0_medium_holdout (a FULL model has no fair dev)
#
# Transcripts: tools/asr_import.py turns the friend's jsonl ({"audio", "text"} per clip, inputs/asr_friend/public_test__*.jsonl and
# train__*.jsonl) into inputs/asr_pub_<TAG>.json and inputs/asr_dev_<TAG>.json (done here when missing). The friend's D_specaug model never
# trained on the dev clips (dev WER 8.3-8.4% against ~0% on the clips it learned), so its dev score is fair.
# Public: outputs/public_<MODEL_NAME>_asr_<TAG>/ (submission.jsonl validated, stats.txt, diff_medium.txt against the medium-ASR run).
# Dev: outputs/asrgap_<MODEL_NAME>_asr_<TAG>/ with the ASR run only (the gold-transcript run is copied from the medium-ASR folder of the same
# model), asr_gap.txt, and compare_medium.txt: paired against the same model on our medium ASR (the dev number of the 61.83 submission).
# Own vLLM on GPU_ID (port VLLM_PORT, default 62561), ~10 minutes per public run, ~5 per dev run. Parameter budget: the LLM is 4.65B, so the
# ASR must stay under ~1.35B (PhoWhisper-medium 0.77B fits, large 1.55B does not).
set -euo pipefail
export VLLM_PORT="${VLLM_PORT:-62561}"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
OUT="${OUT:-$RUN_DIR/outputs}"
NAME="${MODEL_NAME:-v6_synth1}"
TAGS="${TAGS:-D_e8 D_e8_tta}"
ONLY="${ONLY:-all}"
declare -A SUF=([D_e8]=D_specaug_e8 [D_e8_tta]=D_specaug_e8_tta [avg_tta]=avg_D_M1_tta [g1f2_tta7]=G1F2DM1_optuna_tta7)
export MODEL=lifemate-sft
source "$RUN_DIR/serve_lib.sh"
ref_dev="$OUT/asrgap_${NAME}_lam1.0_medium_holdout"

for t in $TAGS; do
  suf="${SUF[$t]:-}"
  if [ "$ONLY" != dev ] && [ ! -f "inputs/asr_pub_$t.json" ]; then
    [ -n "$suf" ] && [ -f "inputs/asr_friend/public_test__$suf.jsonl" ] || { echo "no inputs/asr_pub_$t.json and no inputs/asr_friend/public_test__$suf.jsonl"; exit 2; }
    "$PYTHON" tools/asr_import.py --jsonl "inputs/asr_friend/public_test__$suf.jsonl" --out "inputs/asr_pub_$t.json" --ref inputs/asr_pub_medium_all.json
  fi
  if [ "$ONLY" != public ] && [ ! -f "inputs/asr_dev_$t.json" ]; then
    [ -n "$suf" ] && [ -f "inputs/asr_friend/train__$suf.jsonl" ] || { echo "no inputs/asr_dev_$t.json and no inputs/asr_friend/train__$suf.jsonl"; exit 2; }
    "$PYTHON" tools/asr_import.py --split train --ids inputs/splits/dev.txt --jsonl "inputs/asr_friend/train__$suf.jsonl" --out "inputs/asr_dev_$t.json" --ref inputs/asr_dev_medium_holdout.json
  fi
done
[ "$ONLY" = public ] || [ -f "$ref_dev/preds_gold.jsonl" ] || { echo "no $ref_dev/preds_gold.jsonl (the dev run of $NAME with the medium ASR); ONLY=public skips dev"; exit 2; }
dir="$OUT/sft/$NAME/merged"
[ -f "$dir/config.json" ] || { echo "no $dir (the merged model; noisy_sft.sh eval makes it)"; exit 2; }
vllm_check_free
vllm_start "$dir" "$OUT/vllm_asr_friend_$NAME.log"
ref="$OUT/public_${NAME}_lam1.0_medium_all"
for t in $TAGS; do
  if [ "$ONLY" != dev ]; then
    label="public_${NAME}_asr_$t${SUFFIX:-}"   # SUFFIX=_guards: a new folder instead of overwriting an earlier run
    ASR_PUB="$RUN_DIR/inputs/asr_pub_$t.json" bash run.sh public "$label"
    if [ -f "$ref/preds_pub.jsonl" ]; then
      "$PYTHON" tools/public_diff.py "$ref" "$OUT/$label" --names medium "$t" --out "$OUT/$label/diff_medium.txt" | head -8
    fi
  fi
  if [ "$ONLY" != public ]; then
    d="$OUT/asrgap_${NAME}_asr_$t"; mkdir -p "$d"
    cp "$ref_dev"/preds_gold.jsonl "$ref_dev"/preds_gold_scores.json "$d"/
    [ -f "$ref_dev/preds_gold_report.json" ] && cp "$ref_dev/preds_gold_report.json" "$d"/
    # CODE_GUARDS= : the reference dev run (medium ASR) had no time/money guards, so this run has none either: the difference is the ASR alone
    CODE_GUARDS= MODES=asr ASR_DEV="$RUN_DIR/inputs/asr_dev_$t.json" bash run.sh asr_dev "${NAME}_asr_$t"
    { echo "== dev, $NAME: our medium ASR (holdout) -> $t, paired on the same 300 samples"
      "$PYTHON" tools/compare.py "$ref_dev/preds_asr_scores.json" "$d/preds_asr_scores.json" --names medium "$t"; } | tee "$d/compare_medium.txt"
  fi
done
vllm_stop
echo
for t in $TAGS; do
  [ "$ONLY" = dev ] || echo "submission ($t): $OUT/public_${NAME}_asr_$t${SUFFIX:-}/submission.jsonl"
  [ "$ONLY" = public ] || echo "dev ($t): $OUT/asrgap_${NAME}_asr_$t/compare_medium.txt"
done
