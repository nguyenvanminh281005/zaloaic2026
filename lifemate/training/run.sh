#!/usr/bin/env bash
# Runs against the vLLM server (start it first: bash serve_vllm.sh, or your own; check with: bash check.sh).
#
#   bash run.sh smoke          8 bench samples, about a minute: is the whole chain alive?
#   bash run.sh public         634 public samples, rules v5 config, examples as arrows  -> outputs/public/submission.jsonl
#   bash run.sh public_turns   the same with examples as real chat turns (run it when bench says turns is better)
#   bash run.sh bench          300 bench samples, both example formats, scored and compared -> outputs/bench_*/
#                              (LATENCY_N=20 bash run.sh bench also times 20 samples one at a time; off by default)
#   bash run.sh all            smoke, public, bench
#   bash run.sh exps           cheap prompt experiments on the bench (thinking, 5 examples, no nudge), each compared with bench_arrows
#   bash run.sh eval LABEL     dev (300) + unseen_apps (144) with the model vLLM serves now -> outputs/eval_LABEL/ (run "eval base" first)
#   bash run.sh sft_data       SFT data (CPU) -> outputs/sft/data/{train,dev}.jsonl
#   bash run.sh sft_train      LoRA fine-tune + merge on GPU $GPU_ID (stop vLLM first: needs ~40-50 GB) -> outputs/sft/$SFT_NAME/merged
#   bash run.sh sft_all        FINAL model on all 1,545 rows, 1 epoch (data + train + merge, about 4.5 h) -> outputs/sft/v2_all/merged
#   bash run.sh sft_merge      merge the trained LoRA again into a copy of the base checkpoint (CPU, a few minutes)
#   bash run.sh public NAME    the public run under another name (e.g. after MODEL=lifemate-sft): outputs/NAME/submission.jsonl
#   bash run.sh eval LABEL --rename 1     extra lifemate.py llm flags go after the name (also for public): --rename 1 (unfamiliar tool
#                                         names, offline), --recheck (second look when the first answer has no tool call)
#   bash run.sh sft_rn         P1c: LoRA data with renamed apps + neutral empty reply, 1 epoch -> outputs/sft/v3_rn/merged (about 3 h)
#   bash p1.sh ab | c          P1 end to end with its own vLLM (see p1.sh)
#   bash run.sh asr_dev LABEL  dev from gold transcripts and from the friend's ASR transcripts, same server: the score ASR costs -> outputs/asrgap_LABEL/
#   bash asr_gap.sh            the same with its own vLLM on GPU 0, on the best model so far (v1 at LAM 0.75)
#   bash eval_variant.sh LABEL [flags]   one eval of that model with an extra flag (e.g. --opt_filter 0), own vLLM on GPU 0, compared with eval_sft_lam0.75
#   API_MODEL=... bash api_eval.sh   reference run of an external LLM API on dev and unseen_apps only (never public_test); dry run unless GO=1
#                                    BACKEND=complete bash api_eval.sh: our HAYLM via POST /llm/complete (run on the server)
#   bash asr_large.sh                the best model on the friend's PhoWhisper-large transcripts: public submission + dev score (own vLLM on GPU 0)
#                                    other transcripts for any run: ASR_PUB=inputs/asr_pub_large.json ASR_DEV=inputs/asr_dev_large.json bash run.sh public NAME
#   DATA=/path/to/train+public_test bash asr_kfold.sh   k-fold PhoWhisper-medium: ASR transcripts with real errors for every train clip (needs the audio)
#   GPU_ID=5 bash noisy_sft.sh all   train the LLM on ASR transcripts with real errors (from asr_kfold.sh) instead of gold ones, then measure it against v1 on dev
#
# Everything lands in outputs/<name>/ (run.log, predictions, scores, stats). Sync outputs/ back to read the results.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
DATA="$RUN_DIR/data"
OUT="$RUN_DIR/outputs"
ASR_PUB="${ASR_PUB:-$RUN_DIR/inputs/asr_pub.json}"   # other ASR transcripts: ASR_PUB=inputs/asr_pub_large.json, ASR_DEV=inputs/asr_dev_large.json
ASR_DEV="${ASR_DEV:-$RUN_DIR/inputs/asr_dev.json}"
mkdir -p "$OUT"

# same settings as the measured v5 config: English prompt, BM25 3-shot, optional-argument filter 0.2, guards, code rules, no thinking
COMMON=(--data "$DATA" --model "$MODEL" --backend vllm --vllm_url "$VLLM_URL" --tokenizer "$TOKENIZER" --concurrency "$CONC"
        --lang "${PROMPT_LANG:-en4}" --shots 3 --opt_filter 0.2 --guards --rules --template_kwargs '{"enable_thinking": false}' ${CODE_GUARDS---timeguard --moneyguard}
        ${NBEST:+--nbest $NBEST} ${LLM_FLAGS:-})   # NBEST=K: K-1 other ASR hypotheses after the request (the ASR files need "alts"); LLM_FLAGS: extra flags
# CODE_GUARDS (9/11): the time and money guards (timeguard.py, moneyguard.py) are on by default: replayed on v6 dev, +2.0 with gold transcripts
# (78.60 -> 80.60) and with ASR (68.88 -> 70.88), 0 gold calls changed on all 1,545 train rows. CODE_GUARDS= bash run.sh ... turns them off.
TURNS=(--shot_format turns --shot_cache "$RUN_DIR/inputs/shot_results.json")

public() {  # name [extra llm args]
  local name=$1 d="$OUT/$1"; shift
  mkdir -p "$d"
  echo "=== public run '$name' -> $d"
  "$PYTHON" lifemate.py llm "${COMMON[@]}" --split public_test --mode asr --asr "$ASR_PUB" --out "$d/preds_pub.jsonl" "$@" 2>&1 | tee "$d/run.log"
  "$PYTHON" lifemate.py submission --data "$DATA" --split public_test --preds "$d/preds_pub.jsonl" --out "$d/submission.jsonl" | tee "$d/submission.txt"
  PYTHONPATH="$DATA/public_test" "$PYTHON" -m zaic_tools --split public_test --root "$DATA" --validate "$d/submission.jsonl" | tee "$d/validate.txt"
  "$PYTHON" tools/stats.py "$d/preds_pub.jsonl" --split public_test --data "$DATA" --label "$name" --out "$d/stats.txt"
  echo "=== submission: $d/submission.jsonl"
}

bench() {  # name [extra llm args]
  local name=$1 d="$OUT/$1"; shift
  mkdir -p "$d"
  echo "=== bench run '$name' -> $d"
  "$PYTHON" lifemate.py llm "${COMMON[@]}" --mode gold --latency_n "${LATENCY_N:-0}" --out "$d/preds_gold.jsonl" "$@" 2>&1 | tee "$d/run.log"
  "$PYTHON" tools/stats.py "$d/preds_gold.jsonl" --split train --data "$DATA" --label "$name" --out "$d/stats.txt"
}

evalset() {  # label: dev and unseen_apps; the example pool is the SFT training set in both (see inputs/splits)
  local label=$1 d="$OUT/eval_$1" S="$RUN_DIR/inputs/splits"; shift
  mkdir -p "$d/dev" "$d/unseen"
  echo "=== eval '$label' with model $MODEL -> $d"
  "$PYTHON" lifemate.py llm "${COMMON[@]}" --mode gold --select "$S/dev.txt" --pool unseen --exclude "$S/hold_for_dev.txt" --out "$d/dev/preds_gold.jsonl" "$@" 2>&1 | tee "$d/dev/run.log"
  "$PYTHON" lifemate.py llm "${COMMON[@]}" --mode gold --select "$S/unseen_apps.txt" --pool unseen --exclude "$S/hold_for_unseen.txt" --out "$d/unseen/preds_gold.jsonl" "$@" 2>&1 | tee "$d/unseen/run.log"
  if [ "$label" != base ] && [ -d "$OUT/eval_base" ]; then
    { for part in dev unseen; do
        echo "== $part: base -> $label"
        "$PYTHON" tools/compare.py "$OUT/eval_base/$part/preds_gold_scores.json" "$d/$part/preds_gold_scores.json" --names base "$label"; echo
      done; } | tee "$d/compare_with_base.txt"
  fi
}

case "${1:-}" in
  smoke)
    bench smoke --limit 8 ;;
  public)
    public "${2:-public}" "${@:3}" ;;
  exps)
    [ -f "$OUT/bench_arrows/preds_gold_scores.json" ] || bench bench_arrows
    bench bench_think --template_kwargs '{"enable_thinking": true}' --max_new 3000
    bench bench_k5 --shots 5
    bench bench_nonudge --no_nudge
    { for x in think k5 nonudge; do
        echo "== bench_arrows -> bench_$x"
        "$PYTHON" tools/compare.py "$OUT/bench_arrows/preds_gold_scores.json" "$OUT/bench_$x/preds_gold_scores.json" --names arrows "$x"; echo
      done; } | tee "$OUT/exps_compare.txt" ;;
  eval)
    [ -n "${2:-}" ] || { echo "usage: bash run.sh eval LABEL (base for the model as it is)"; exit 2; }
    evalset "$2" "${@:3}" ;;
  sft_data)
    mkdir -p "$OUT/sft/data"
    "$PYTHON" sft/build_data.py --ids inputs/splits/sft_train.txt --hold inputs/splits/hold_all.txt --out "$OUT/sft/data/train.jsonl" --tokenizer "$TOKENIZER" | tee "$OUT/sft/data/build.log"
    "$PYTHON" sft/build_data.py --ids inputs/splits/dev.txt --hold inputs/splits/hold_all.txt --out "$OUT/sft/data/dev.jsonl" --tokenizer "$TOKENIZER" | tee -a "$OUT/sft/data/build.log" ;;
  sft_train)
    name="${SFT_NAME:-v1}"; mkdir -p "$OUT/sft/$name"
    "$PYTHON" sft/train_lora.py --model "$BASE_MODEL" --data "$OUT/sft/data/train.jsonl" --eval_data "$OUT/sft/data/dev.jsonl" --out "$OUT/sft/$name" ${SFT_ARGS:-} 2>&1 | tee "$OUT/sft/$name/train.log" ;;
  sft_data_all)  # final model: every one of the 1,545 train rows; examples from every other row, as a public run has them
    mkdir -p "$OUT/sft/data"
    "$PYTHON" sft/build_data.py --ids inputs/splits/all_train.txt --pool loo --out "$OUT/sft/data/train_all.jsonl" --tokenizer "$TOKENIZER" | tee "$OUT/sft/data/build_all.log" ;;
  sft_train_all)  # one epoch, no held-out set (dev and unseen_apps are in the training data now) -> outputs/sft/v2_all/merged
    name="${SFT_NAME:-v2_all}"; mkdir -p "$OUT/sft/$name"
    "$PYTHON" sft/train_lora.py --model "$BASE_MODEL" --data "$OUT/sft/data/train_all.jsonl" --out "$OUT/sft/$name" --epochs 1 ${SFT_ARGS:-} 2>&1 | tee "$OUT/sft/$name/train.log" ;;
  sft_all)
    bash "$0" sft_data_all; bash "$0" sft_train_all ;;
  sft_merge)  # merge an already trained LoRA again (e.g. after a failed merge): SFT_NAME=v1 [LORA=lora_epoch1.0.pt] bash run.sh sft_merge
    name="${SFT_NAME:-v1}"
    "$PYTHON" sft/merge_lora.py --base "$BASE_MODEL" --lora "$OUT/sft/$name/${LORA:-lora_final.pt}" --out "$OUT/sft/$name/merged" --overwrite ;;
  sft_rn)  # P1c: same rows and dev as v1; half of the samples show renamed apps; empty-gold samples close with "Vâng ạ."
    mkdir -p "$OUT/sft/data"
    "$PYTHON" sft/build_data.py --ids inputs/splits/sft_train.txt --hold inputs/splits/hold_all.txt --out "$OUT/sft/data/train_rn.jsonl" \
      --tokenizer "$TOKENIZER" --rename_p 0.5 --empty_reply "Vâng ạ." | tee "$OUT/sft/data/build_rn.log"
    [ -f "$OUT/sft/data/dev.jsonl" ] || "$PYTHON" sft/build_data.py --ids inputs/splits/dev.txt --hold inputs/splits/hold_all.txt --out "$OUT/sft/data/dev.jsonl" --tokenizer "$TOKENIZER"
    name="${SFT_NAME:-v3_rn}"; mkdir -p "$OUT/sft/$name"
    "$PYTHON" sft/train_lora.py --model "$BASE_MODEL" --data "$OUT/sft/data/train_rn.jsonl" --eval_data "$OUT/sft/data/dev.jsonl" --out "$OUT/sft/$name" \
      --epochs 1 ${SFT_ARGS:-} 2>&1 | tee "$OUT/sft/$name/train.log" ;;
  asr_dev)  # how much does ASR cost? dev (300, clips the friend's ASR never heard) from gold transcripts and from its transcripts, same server
    [ -f "$ASR_DEV" ] || { echo "no $ASR_DEV (the friend's ASR on the dev audio: the Kaggle kernel lifemate-asr-dev)"; exit 2; }
    [ -n "${2:-}" ] || { echo "usage: bash run.sh asr_dev LABEL   (LABEL names the model being measured)"; exit 2; }
    d="$OUT/asrgap_$2"; S="$RUN_DIR/inputs/splits"; mkdir -p "$d"
    for m in ${MODES:-gold asr}; do   # MODES=asr: only the ASR run (the gold run is then expected in the folder already: asr_large.sh copies it)
      extra=(); [ "$m" = asr ] && extra=(--asr "$ASR_DEV")
      "$PYTHON" lifemate.py llm "${COMMON[@]}" --mode "$m" "${extra[@]}" --select "$S/dev.txt" --pool unseen --exclude "$S/hold_for_dev.txt" \
        --out "$d/preds_$m.jsonl" "${@:3}" 2>&1 | tee "$d/run_$m.log"
    done
    "$PYTHON" tools/asr_gap.py "$d" --asr "$ASR_DEV" --data "$DATA" | tee "$d/asr_gap.txt" ;;
  devasr)  # one dev run (300 samples, the asr_dev setup) on given transcripts: bash run.sh devasr OUTDIR ASR_JSON [extra llm args]
    [ -n "${3:-}" ] && [ -f "$3" ] || { echo "usage: bash run.sh devasr OUTDIR ASR_JSON [extra lifemate.py llm args]"; exit 2; }
    S="$RUN_DIR/inputs/splits"; mkdir -p "$2"
    "$PYTHON" lifemate.py llm "${COMMON[@]}" --mode asr --asr "$3" --select "$S/dev.txt" --pool unseen --exclude "$S/hold_for_dev.txt" \
      --out "$2/preds_asr.jsonl" "${@:4}" 2>&1 | tee "$2/run.log" ;;
  trainset)  # the train rows (not dev) with the example pool of a public run: bash run.sh trainset OUTDIR IDS_FILE ASR_JSON [extra llm args]
    [ -n "${4:-}" ] && [ -f "$3" ] && [ -f "$4" ] || { echo "usage: bash run.sh trainset OUTDIR IDS_FILE ASR_JSON [extra lifemate.py llm args]"; exit 2; }
    mkdir -p "$2"
    for m in ${MODES:-gold asr}; do
      extra=(); [ "$m" = asr ] && extra=(--asr "$4")
      "$PYTHON" lifemate.py llm "${COMMON[@]}" --mode "$m" "${extra[@]}" --select "$3" --pool loo --out "$2/preds_$m.jsonl" "${@:5}" 2>&1 | tee "$2/run_$m.log"
    done ;;
  public_turns)
    public public_turns "${TURNS[@]}" ;;
  bench)
    bench bench_arrows
    bench bench_turns "${TURNS[@]}"
    {
      echo "== vLLM server: arrows -> turns (same machine, same server)"
      "$PYTHON" tools/compare.py "$OUT/bench_arrows/preds_gold_scores.json" "$OUT/bench_turns/preds_gold_scores.json" --names arrows turns
      echo
      echo "== Kaggle T4 (HF fp16) rules run -> vLLM arrows: how much the engine alone moves the score"
      "$PYTHON" tools/compare.py "$RUN_DIR/baselines/t4_arrows_rules_scores.json" "$OUT/bench_arrows/preds_gold_scores.json" --names T4_arrows vllm_arrows
    } | tee "$OUT/bench_compare.txt" ;;
  all)
    bash "$0" smoke; bash "$0" public; bash "$0" bench ;;
  *)
    sed -n 2,31p "$0"; exit 2 ;;
esac
