#!/usr/bin/env bash
# Train the LLM on ASR transcripts WITH real errors instead of the gold transcripts, then measure it against v1 on dev.
#
#   bash noisy_sft.sh data        CPU, a minute: the SFT data (outputs/sft/data/train_<SFT_NAME>.jsonl and dev_noisy.jsonl)
#   bash noisy_sft.sh train       GPU, ~6-7 hours at v1's settings (2 epochs): LoRA training -> outputs/sft/<SFT_NAME>/ (lora_epoch1.0.pt after the first epoch)
#   bash noisy_sft.sh eval        GPU, ~20 minutes per LAM: merge, own vLLM, dev three ways, compared with v1 -> outputs/noisy_sft_<SFT_NAME>.txt
#   bash noisy_sft.sh all         data + train + eval
#
#   GPU_ID=5 bash noisy_sft.sh all                  which card (default 0); training needs ~50 GB free, the eval vLLM ~20 GB (GPU_UTIL 0.22)
#   SFT_NAME=v4_mix25 GOLD_SHARE=0.25 bash noisy_sft.sh all     variant C: a quarter of the samples (chosen by id) keep the gold transcript
#   SUBSET=0.5 SFT_NAME=v4_mix25_half GOLD_SHARE=0.25 LAMS=1.0 bash noisy_sft.sh all
#                                                   learning curve: the same recipe as variant C on a random half of the 1,061 samples (SUBSET_SEED picks which half;
#                                                   the example pool, the dev loss file and the evaluation do not change). Half the samples also means half the steps (~2 h)
#   FULL=1 SFT_NAME=v5_full_mix25 bash noisy_sft.sh all          (FULL defaults GOLD_SHARE to 0.25 = variant C; GOLD_SHARE=0 would be variant A)
#                                                   the FINAL model: the variant C recipe on all 1,545 train samples (dev and unseen_apps included), 2 epochs, ~6 h.
#                                                   Examples of each sample come from every OTHER train row (build_data --pool loo, the sample itself is skipped); no dev
#                                                   loss file and no dev evaluation (dev is training data now, it could only show how well the model memorised it).
#                                                   `all` = data + train (+ merge, left in outputs/sft/<SFT_NAME>/merged) + the public run with the shipped ASR at LAM 1.0:
#                                                   outputs/public_<SFT_NAME>_lam1.0_medium_all/submission.jsonl. Details and the nohup command: run/README.md
#   SYNTH=synth1 SFT_NAME=v6_synth1 GOLD_SHARE=0.25 LAMS=1.0 bash noisy_sft.sh all
#                                                   variant C + the kept synthetic rows of synth_data.sh (outputs/synth/synth1/ids_keep.txt), measured on dev like C
#   FULL=1 SYNTH=synth12 SYNTH_NOISE=1 SFT_NAME=v11_full_synth12_noise bash noisy_sft.sh all
#                                                   the synthetic rows' requests get ASR-like errors (tools/asr_noise.py, WER of the k-fold ASR, a quarter
#                                                   keep the clean text like the real rows); everything else as without it. SYNTH_NOISE_WER=0.11 sets the WER
#   OVERWRITE=1                                     train over an existing outputs/sft/<SFT_NAME>/lora_final.pt (without it the train stage stops, so a finished model is never lost)
#   LAMS="0.75 1.0" bash noisy_sft.sh eval          the strengths to measure (W + LAM * B A * scale); v1's best was 0.75, a model trained on noise may want more
#   LORA=lora_epoch1.0.pt TAG=ep1 bash noisy_sft.sh eval        measure the checkpoint after epoch 1 (~3 h in) while epoch 2 trains: the learning rate has
#                                                   not decayed yet, so read it as an early signal, not as the final model
#   PUBLIC=1 bash noisy_sft.sh eval                 also the public run with the shipped ASR (inputs/asr_pub_medium_all.json) for each LAM: submission.jsonl
#   SFT_NAME=v6_synth1 GOLD_SHARE=0.25 LAMS=1.0 bash noisy_sft.sh public
#                                                   only the public run (no dev), for any trained model: outputs/public_<SFT_NAME>_lam<LAM>_medium_all/submission.jsonl,
#                                                   compared with v1, A and C; report outputs/noisy_sft_<SFT_NAME>_public.txt (the dev report is left alone)
#
# Variant A (default): every sample reads the k-fold ASR transcript (outputs/asr_kfold/asr_train_kfold.json: transcripts of clips the ASR never heard,
# WER 11.2%) for its final request, its user history turns and the BM25 query of the 3 examples; the learned calls are the gold ones, the example
# pool keeps the gold text of its rows (as at inference). Everything else is v1's: sft_train.txt (1,061 samples, dev and unseen_apps held out),
# hold_all.txt, en4 prompt, 3 BM25 examples, optional-argument filter, guards, rules, LoRA r16 / alpha 32 / lr 1e-4 / 2 epochs / accum 8 on Qwen3.5-4B.
# So the only difference with v1 is the text of the requests.
#
# Eval (per LAM, one vLLM): dev (300 samples, never trained on) three ways, all compared with v1 at LAM 0.75 on the same ids:
#   1. the ASR that never heard dev (inputs/asr_dev_medium_holdout.json, the Kaggle holdout run)  <- the main number; v1: 66.07
#   2. the friend's ASR (inputs/asr_dev.json)                                                       v1: 67.83
#   3. the gold transcripts (the ceiling; checks the noise-trained model did not get worse on clean text)   v1: 77.86
# Reads outputs/asrgap_v1_lam0.75{,_medium_holdout}/ (made by asr_gap.sh and asr_large.sh). Stop your own vLLM on that card first. Run it in tmux.
set -euo pipefail
export GPU_ID="${GPU_ID:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RUN_DIR"
OUT="${OUT:-$RUN_DIR/outputs}"
RUNNER="${RUNNER:-bash $RUN_DIR/run.sh}"
S="$RUN_DIR/inputs/splits"
SFT_NAME="${SFT_NAME:-v4_noisy}"
ASR_TRAIN="${ASR_TRAIN:-$OUT/asr_kfold/asr_train_kfold.json}"
FULL="${FULL:-0}"                             # 1 = the final model: every train sample, examples from every other row (see the header)
if [ "$FULL" = 1 ]; then GOLD_SHARE="${GOLD_SHARE:-0.25}"; else GOLD_SHARE="${GOLD_SHARE:-0}"; fi   # FULL defaults to the variant C recipe (a quarter keeps the gold text)
if [ "$FULL" = 1 ]; then IDS_FILE="${IDS_FILE:-$S/all_train.txt}"; else IDS_FILE="${IDS_FILE:-$S/sft_train.txt}"; fi   # the samples to learn from (default: v1's 1,061; dev and unseen_apps stay out)
SYNTH="${SYNTH:-}"                            # name of a synthetic set (synth_data.sh, outputs/synth/<name>): its kept rows join the training ids
SYNTH_NOISE="${SYNTH_NOISE:-0}"               # 1 = ASR-like errors in the synthetic rows' requests (tools/asr_noise.py; table outputs/asr_kfold/noise_table.json)
SUBSET="${SUBSET:-1}"                         # a share of IDS_FILE (0.5 = half, chosen at random by SUBSET_SEED); 1 = all of it
SUBSET_SEED="${SUBSET_SEED:-0}"
ASR_HOLD="${ASR_HOLD:-$RUN_DIR/inputs/asr_dev_medium_holdout.json}"
ASR_FRIEND="${ASR_FRIEND:-$RUN_DIR/inputs/asr_dev.json}"
ASR_PUB_SHIPPED="${ASR_PUB_SHIPPED:-$RUN_DIR/inputs/asr_pub_medium_all.json}"
if [ "$FULL" = 1 ]; then LAMS="${LAMS:-1.0}"; else LAMS="${LAMS:-0.75 1.0}"; fi
LORA="${LORA:-lora_final.pt}"
TAG="${TAG:-}"
NEED_GB="${NEED_GB:-50}"
DATA_TRAIN="$OUT/sft/data/train_$SFT_NAME.jsonl"
PROMPT_LANG="${PROMPT_LANG:-en4}"             # en4j: JSON context and request (json_exp.sh); run.sh reads it too. The dev loss data is per prompt language
DATA_DEV="$OUT/sft/data/dev_noisy$([ "$PROMPT_LANG" = en4 ] || echo "_$PROMPT_LANG").jsonl"
REPORT="$OUT/noisy_sft_${SFT_NAME}${TAG:+_$TAG}.txt"
V1_FRIEND="$OUT/asrgap_v1_lam0.75" V1_HOLD="$OUT/asrgap_v1_lam0.75_medium_holdout"

stage_data() {
  [ -f "$ASR_TRAIN" ] || { echo "no $ASR_TRAIN (bash asr_kfold.sh makes it)"; exit 2; }
  [ "$FULL" = 1 ] || [ -f "$ASR_HOLD" ] || { echo "no $ASR_HOLD (the Kaggle holdout ASR on dev: inputs/asr_dev_medium_holdout.json)"; exit 2; }
  mkdir -p "$OUT/sft/data"
  ids_used="$IDS_FILE"
  if [ "$SUBSET" != 1 ]; then
    # a seeded random part of the ids (learning curve: how much does the recipe gain from the number of samples?)
    ids_used="$OUT/sft/data/ids_$SFT_NAME.txt"
    "$PYTHON" - "$IDS_FILE" "$SUBSET" "$SUBSET_SEED" "$ids_used" <<'PY'
import random, sys
src, frac, seed, out = sys.argv[1:]
ids = sorted(l.strip() for l in open(src) if l.strip())
random.Random(seed).shuffle(ids)
n = round(len(ids) * float(frac))
open(out, "w").write("\n".join(sorted(ids[:n])) + "\n")
print(f"SUBSET {frac} (seed {seed}) of {src}: {n} of {len(ids)} ids -> {out}")
PY
  fi
  data_args=()
  if [ -n "$SYNTH" ]; then
    # kept synthetic rows (synth_data.sh): they live in their own data root (real rows + synthetic rows), with their own tool results
    sd="$OUT/synth/$SYNTH"
    [ -f "$sd/ids_keep.txt" ] && [ -f "$sd/data/shot_results.json" ] || { echo "no $sd/ids_keep.txt or $sd/data/shot_results.json (bash synth_data.sh select)"; exit 2; }
    cat "$ids_used" "$sd/ids_keep.txt" > "$OUT/sft/data/ids_${SFT_NAME}_with_synth.txt"
    ids_used="$OUT/sft/data/ids_${SFT_NAME}_with_synth.txt"
    data_args=(--data "$sd/data" --cache "$sd/data/shot_results.json")
    echo "SYNTH $SYNTH: + $(grep -c . "$sd/ids_keep.txt") synthetic rows ($sd), $(grep -c . "$ids_used") ids in all"
    if [ "$SYNTH_NOISE" = 1 ]; then
      table="$OUT/asr_kfold/noise_table.json"
      [ -f "$table" ] || "$PYTHON" tools/asr_noise.py table --asr "$ASR_TRAIN" --out "$table"
      data_args+=(--synth_noise "$table"); [ -z "${SYNTH_NOISE_WER:-}" ] || data_args+=(--synth_noise_wer "$SYNTH_NOISE_WER")
    fi
  fi
  data_args+=(--lang "$PROMPT_LANG")
  [ -z "${NBEST:-}" ] || data_args+=(--nbest "$NBEST")   # NBEST=K: ASR_TRAIN (and the eval transcripts) must carry "alts"; run.sh reads NBEST too
  if [ "$FULL" = 1 ]; then
    # the final model learns from everything: nothing is held out, so dev cannot measure it. Examples: every other train row (the pool a public run has, minus the sample itself)
    echo "FULL: $(grep -c . "$ids_used") ids from $ids_used (dev and unseen_apps included), example pool = every other train row (--pool loo)"
    "$PYTHON" sft/build_data.py --ids "$ids_used" --pool loo --asr "$ASR_TRAIN" --gold_share "$GOLD_SHARE" ${data_args[@]+"${data_args[@]}"} \
        --out "$DATA_TRAIN" --tokenizer "$TOKENIZER" | tee "$OUT/sft/data/build_$SFT_NAME.log"
    return
  fi
  # dev must stay out of the LLM's training data: the whole point of measuring on it
  "$PYTHON" - "$S" "$ids_used" <<'PY'
import sys
S, used = sys.argv[1:]
ids = lambda f: {l.strip().split("__")[0] for l in open(f) if l.strip()}   # a synthetic row "<src>__p0" counts as its source
both = ids(used) & (ids(f"{S}/dev.txt") | ids(f"{S}/unseen_apps.txt"))
sys.exit(f"{len(both)} dev/unseen_apps ids are in {used}, e.g. {sorted(both)[:3]}") if both else print(f"{used} ({len(ids(used))} ids) shares no id with dev or unseen_apps")
PY
  "$PYTHON" sft/build_data.py --ids "$ids_used" --hold "$S/hold_all.txt" --asr "$ASR_TRAIN" --gold_share "$GOLD_SHARE" ${data_args[@]+"${data_args[@]}"} \
      --out "$DATA_TRAIN" --tokenizer "$TOKENIZER" | tee "$OUT/sft/data/build_$SFT_NAME.log"
  # the loss check on dev reads the ASR that never heard dev: noise like the real one, the same file for every variant
  [ -f "$DATA_DEV" ] || "$PYTHON" sft/build_data.py --ids "$S/dev.txt" --hold "$S/hold_all.txt" --asr "$ASR_HOLD" --lang "$PROMPT_LANG" --out "$DATA_DEV" --tokenizer "$TOKENIZER" | tee -a "$OUT/sft/data/build_$SFT_NAME.log"
}

stage_train() {
  if [ -f "$OUT/sft/$SFT_NAME/lora_final.pt" ] && [ "${OVERWRITE:-0}" != 1 ]; then
    echo "$OUT/sft/$SFT_NAME/lora_final.pt exists: a finished model is not trained over (pick another SFT_NAME, or OVERWRITE=1)"; exit 2
  fi
  if [ "$FULL" = 1 ]; then [ -f "$DATA_TRAIN" ] || stage_data; else [ -f "$DATA_TRAIN" ] && [ -f "$DATA_DEV" ] || stage_data; fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    free_mb=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "GPU $GPU_ID: $((free_mb / 1024)) GB free"
    [ "$((free_mb / 1024))" -ge "$NEED_GB" ] || { echo "GPU $GPU_ID has less than $NEED_GB GB free (NEED_GB=...); stop what runs on it or pick another card with GPU_ID=..."; exit 2; }
  fi
  mkdir -p "$OUT/sft/$SFT_NAME"
  eval_arg=(--eval_data "$DATA_DEV"); [ "$FULL" != 1 ] || eval_arg=()   # FULL: dev is in the training data, its loss would say nothing
  "$PYTHON" sft/train_lora.py --model "$BASE_MODEL" --data "$DATA_TRAIN" ${eval_arg[@]+"${eval_arg[@]}"} --out "$OUT/sft/$SFT_NAME" ${SFT_ARGS:-} 2>&1 | tee "$OUT/sft/$SFT_NAME/train.log"
}

cmp_line() {  # title ref_scores new_scores ref_name new_name
  echo "== $1"
  if [ -f "$2" ]; then "$PYTHON" tools/compare.py "$2" "$3" --names "$4" "$5"; else echo "(no $2 to compare with)"; fi
  echo
}

stage_public() {  # FULL (or the public stage): merge (LAM 1.0 reuses the merged model of the training), own vLLM, the public run with the shipped ASR
  [ "$FULL" = 1 ] || REPORT="${REPORT%.txt}_public.txt"   # keep the dev report of a non-FULL model
  [ -f "$OUT/sft/$SFT_NAME/$LORA" ] || { echo "no $OUT/sft/$SFT_NAME/$LORA (the trained LoRA)"; exit 2; }
  [ -f "$ASR_PUB_SHIPPED" ] || { echo "no $ASR_PUB_SHIPPED"; exit 2; }
  export MODEL=lifemate-sft
  source "$RUN_DIR/serve_lib.sh"
  vllm_check_free
  : > "$REPORT"
  base="${SFT_NAME}${TAG:+_$TAG}"
  for lam in $LAMS; do
    name="${base}_lam$lam"; dir="$OUT/sft/$name"
    if [ "$lam" = 1.0 ] && [ "$LORA" = lora_final.pt ] && [ -f "$OUT/sft/$SFT_NAME/merged/config.json" ] && [ -z "$TAG" ]; then
      dir="$OUT/sft/$SFT_NAME"
    elif [ ! -f "$dir/merged/config.json" ]; then
      mkdir -p "$dir"
      "$PYTHON" sft/merge_lora.py --base "$BASE_MODEL" --lora "$OUT/sft/$SFT_NAME/$LORA" --out "$dir/merged" --lam "$lam" --overwrite
    fi
    echo; echo "=================== LAM $lam ($name), public run"
    vllm_start "$dir/merged" "$OUT/vllm_noisy_$name.log"
    ASR_PUB="$ASR_PUB_SHIPPED" $RUNNER public "public_${name}_medium_all"
    vllm_stop
    {
      echo "################ $name  ($SFT_NAME $LORA, LAM $lam; FULL $FULL, GOLD_SHARE $GOLD_SHARE${SYNTH:+, SYNTH $SYNTH}): public run, submission: $OUT/public_${name}_medium_all/submission.jsonl"
      for pair in v1:public_v1_lam0.75_medium_all A:public_v4_noisy_lam1.0_medium_all C:public_v4_mix25_pub_lam1.0_medium_all; do
        ref="${pair#*:}"; [ -f "$OUT/$ref/preds_pub.jsonl" ] || continue
        echo "-- against ${pair%%:*} ($ref)"; "$PYTHON" tools/public_diff.py "$OUT/$ref" "$OUT/public_${name}_medium_all" --names "${pair%%:*}" "$name" --out "$OUT/public_${name}_medium_all/diff_${pair%%:*}.txt" | head -8
      done
    } 2>&1 | tee -a "$REPORT"
  done
  echo "== report: $REPORT"
}

stage_eval() {
  [ "$FULL" != 1 ] || { stage_public; return; }
  [ -f "$OUT/sft/$SFT_NAME/$LORA" ] || { echo "no $OUT/sft/$SFT_NAME/$LORA (the trained LoRA)"; exit 2; }
  [ -f "$ASR_HOLD" ] && [ -f "$ASR_FRIEND" ] || { echo "need $ASR_HOLD and $ASR_FRIEND"; exit 2; }
  export MODEL=lifemate-sft
  source "$RUN_DIR/serve_lib.sh"
  vllm_check_free
  : > "$REPORT"
  base="${SFT_NAME}${TAG:+_$TAG}"
  for lam in $LAMS; do
    name="${base}_lam$lam"; dir="$OUT/sft/$name"
    if [ "$lam" = 1.0 ] && [ "$LORA" = lora_final.pt ] && [ -f "$OUT/sft/$SFT_NAME/merged/config.json" ] && [ -z "$TAG" ]; then
      dir="$OUT/sft/$SFT_NAME"        # training already left the full-strength model there
    elif [ ! -f "$dir/merged/config.json" ]; then
      mkdir -p "$dir"
      "$PYTHON" sft/merge_lora.py --base "$BASE_MODEL" --lora "$OUT/sft/$SFT_NAME/$LORA" --out "$dir/merged" --lam "$lam" --overwrite
    fi
    echo; echo "=================== LAM $lam ($name)"
    vllm_start "$dir/merged" "$OUT/vllm_noisy_$name.log"
    h="$OUT/asrgap_${name}_medium_holdout" f="$OUT/asrgap_$name"
    # 1 + 3: the held-out ASR and the gold transcripts (run.sh asr_dev runs gold and asr, then writes asr_gap.txt)
    ASR_DEV="$ASR_HOLD" $RUNNER asr_dev "${name}_medium_holdout"
    # 2: the friend's ASR; the gold run is the same model on the same ids, so it is copied instead of run again
    mkdir -p "$f"
    for x in preds_gold.jsonl preds_gold_scores.json preds_gold_report.json; do [ -f "$f/$x" ] || cp "$h/$x" "$f/$x"; done
    ASR_DEV="$ASR_FRIEND" MODES=asr $RUNNER asr_dev "$name"
    if [ "${PUBLIC:-0}" = 1 ]; then
      [ -f "$ASR_PUB_SHIPPED" ] || { echo "no $ASR_PUB_SHIPPED for PUBLIC=1"; exit 2; }
      ASR_PUB="$ASR_PUB_SHIPPED" $RUNNER public "public_${name}_medium_all"
      [ ! -f "$OUT/public_v1_lam0.75_medium_all/preds_pub.jsonl" ] || "$PYTHON" tools/public_diff.py "$OUT/public_v1_lam0.75_medium_all" "$OUT/public_${name}_medium_all" --names v1 "$name" --out "$OUT/public_${name}_medium_all/public_diff.txt" | head -8
    fi
    vllm_stop
    {
      echo "################ $name  ($SFT_NAME $LORA, LAM $lam; GOLD_SHARE $GOLD_SHARE) against v1 at LAM 0.75"
      cmp_line "dev, the ASR that never heard dev (v1 66.07): main number" "$V1_HOLD/preds_asr_scores.json" "$h/preds_asr_scores.json" v1 "$name"
      cmp_line "dev, the friend's ASR (v1 67.83)" "$V1_FRIEND/preds_asr_scores.json" "$f/preds_asr_scores.json" v1 "$name"
      cmp_line "dev, gold transcripts (v1 77.86): did clean text get worse?" "$V1_FRIEND/preds_gold_scores.json" "$h/preds_gold_scores.json" v1 "$name"
      echo "== the cost of the ASR for this model (gold -> held-out ASR)"; sed -n 1,5p "$h/asr_gap.txt"; echo
    } 2>&1 | tee -a "$REPORT"
  done
  echo "== report: $REPORT"
}

case "${1:-}" in
  data)  stage_data ;;
  train) stage_train ;;
  eval)  stage_eval ;;
  public) stage_public ;;
  all)   stage_data; stage_train; stage_eval ;;
  *)     sed -n 2,41p "$0"; exit 2 ;;
esac
