#!/usr/bin/env bash
# The best model on the TRAIN rows that are not dev (1,245 = all_train minus dev): score and a page of the failed cases.
#
#   GPU_ID=7 bash train_eval.sh                                   v8_full_synth12, submission flags (guards + --recheck_new --opt_keep_said)
#   MODEL_NAME=v6_synth1 GPU_ID=7 bash train_eval.sh              another merged model (outputs/sft/<MODEL_NAME>/merged)
#   ASR=inputs/... TAG=x GPU_ID=7 bash train_eval.sh              other transcripts (default: the k-fold ASR, every clip by a model that never heard it)
#   LLM_FLAGS="" GPU_ID=7 bash train_eval.sh                      without the two flags
#   ALL=1 MODEL_NAME=v17_full_aug GPU_ID=7 bash train_eval.sh     ALL 1,545 train rows (dev included; folder train_eval_<MODEL_NAME>_all): every
#                                                                 failed case of the best model -> errors.html (ASR text), errors_gold.html (gold text),
#                                                                 failed_ids.txt (failed in either run). ~15-20 minutes on an H100.
#
# Two runs on the same ids, example pool = every other train row (what a public run has, minus the sample itself):
#   gold text   -> what the LLM gets wrong on clean text
#   ASR text    -> what the transcript adds
# Output outputs/train_eval_<MODEL_NAME>[_<TAG>]/: preds_{gold,asr}.jsonl + _scores.json, report.txt, errors.html (competition data: keep local).
# CAUTION: v8 (FULL) and every FULL model trained on these very rows (75% of them on this k-fold ASR text), so the score is a training-set
# score: optimistic. Its failures are what the model did NOT learn (inconsistent labels, conventions the data does not teach, hard cases);
# v6_synth1 trained on 1,061 of the 1,245 (sft_train; the other 184 = unseen_apps).
# Own vLLM on GPU_ID (port VLLM_PORT, default 62570); ~10-15 minutes on an H100 for the two runs.
set -euo pipefail
export VLLM_PORT="${VLLM_PORT:-62570}"
export VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1"     # always from VLLM_PORT (a VLLM_URL left in the shell would point elsewhere)
export LLM_FLAGS="${LLM_FLAGS---recheck_new --opt_keep_said}"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
OUT="$RUN_DIR/outputs"
NAME="${MODEL_NAME:-v8_full_synth12}"
ASR="${ASR:-$OUT/asr_kfold/asr_train_kfold.json}"
D="$OUT/train_eval_${NAME}${ALL:+_all}${TAG:+_$TAG}"
dir="$OUT/sft/$NAME/merged"
[ -f "$dir/config.json" ] || { echo "no $dir (the merged model)"; exit 2; }
[ -f "$ASR" ] || { echo "no $ASR"; exit 2; }
mkdir -p "$D"
if [ -n "${ALL:-}" ]; then sort inputs/splits/all_train.txt > "$D/ids.txt"; else comm -23 <(sort inputs/splits/all_train.txt) <(sort inputs/splits/dev.txt) > "$D/ids.txt"; fi
echo "$(grep -c . "$D/ids.txt") train ids (${ALL:+all rows, dev included}${ALL:-all_train minus dev}), model $NAME, ASR $ASR, flags: ${LLM_FLAGS:-none}"
export MODEL=lifemate-sft
source "$RUN_DIR/serve_lib.sh"
if [ ! -f "$D/preds_asr_scores.json" ] || [ ! -f "$D/preds_gold_scores.json" ]; then
  vllm_check_free
  vllm_start "$dir" "$D/vllm.log"
  bash run.sh trainset "$D" "$D/ids.txt" "$ASR" | grep -E "REPORT|^\[score|samples" | tail -n 4 || true
  vllm_stop
fi
"$PYTHON" tools/dev_error_report.py --asr_run "$D" --gold_run "$D" --asr_file "$ASR" \
  --name "$NAME trên $(grep -c . "$D/ids.txt") mẫu train (không dev), ASR $(basename "$ASR"), flags: ${LLM_FLAGS:-none}" --out "$D/errors.html" 2>&1 | tee "$D/report.txt"
# the same page for the gold-text run (the report reads preds_asr*: a folder of links where the gold run stands in for it)
mkdir -p "$D/gold_view"
for f in preds_gold.jsonl preds_gold_scores.json; do ln -sfn "../$f" "$D/gold_view/$f"; ln -sfn "../$f" "$D/gold_view/${f/gold/asr}"; done
"$PYTHON" tools/dev_error_report.py --asr_run "$D/gold_view" --gold_run "$D/gold_view" --asr_file "$ASR" \
  --name "$NAME trên $(grep -c . "$D/ids.txt") mẫu train, VĂN BẢN GOLD (cột ASR = lần chạy gold), flags: ${LLM_FLAGS:-none}" --out "$D/errors_gold.html" > "$D/report_gold.txt" 2>&1 || tail -n 5 "$D/report_gold.txt"
"$PYTHON" - "$D" <<'PY'
import json, sys
d = sys.argv[1]
f = {k: {s["id"]: s["score"] for s in json.load(open(f"{d}/preds_{k}_scores.json"))["per_sample"]} for k in ("gold", "asr")}
bad = sorted(i for i in f["asr"] if f["asr"][i] < 1 - 1e-9 or f["gold"].get(i, 1) < 1 - 1e-9)
open(f"{d}/failed_ids.txt", "w").write("".join(f"{i}\t{f['gold'].get(i, float('nan')):.3f}\t{f['asr'][i]:.3f}\n" for i in bad))
n = len(f["asr"])
print(f"failed: ASR text {sum(v < 1 - 1e-9 for v in f['asr'].values())} of {n}, gold text {sum(v < 1 - 1e-9 for v in f['gold'].values())}, either {len(bad)} -> {d}/failed_ids.txt (id, gold score, ASR score)")
PY
echo "== $D/report.txt, $D/errors.html (ASR text), $D/errors_gold.html (gold text)"
