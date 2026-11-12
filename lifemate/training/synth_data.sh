#!/usr/bin/env bash
# Synthetic training data from TRAIN samples, labelled by two solvers that must agree (development only; the models used here never ship):
#   1. gen          Gemma 4 31B writes, per source sample, paraphrases of its last request and new requests in the same situation (tools/synth_gen.py)
#   2. build        a data root outputs/synth/<NAME>/data with the real rows + the synthetic rows, each on its source's environment (CPU, seconds)
#   3. label_gemma  Gemma 4 31B runs our agent (same prompt, guards, rules, ToolEnv) on every synthetic row
#   4. label_c      our fine-tuned model (C, which never saw dev) runs the same agent on them
#   5. select       paraphrases kept when both reach the source gold's final state (label = the source's gold calls); new requests kept when
#                   both reach the same final state AND (RULE=strict, the default) make the same calls when nothing is written, or the same
#                   write calls otherwise (label = C's calls); writes outputs/synth/<NAME>/ids_keep.txt and select.txt (CPU)
#   merge           one data root from several rounds: MERGE="synth1 synth2" NAME=synth12 bash synth_data.sh merge (then noisy_sft.sh SYNTH=synth12)
# Hand-written rows (tools/claude_synth.py, no Gemma): gen.jsonl and label_claude/ come from the laptop, then
#   NAME=claude1 TAG=cl bash synth_data.sh build; GPU_ID=5 NAME=claude1 bash synth_data.sh label_c; NAME=claude1 B_LABEL=label_claude bash synth_data.sh select
# Then the A/B on dev: train variant C + the kept rows and compare with C (see the end of this header).
#
#   bash synth_data.sh all                        1-5 on one GPU (GPU_ID), one after the other; a whole H100 for Gemma (~59 GiB bf16)
#   bash synth_data.sh gen | build | label_gemma | label_c | select       one stage
#   GPU_ID=3 bash synth_data.sh label_c &  GPU_ID=5 bash synth_data.sh label_gemma      the two labelling runs on two cards at once
#   LIMIT=20 NAME=s_test bash synth_data.sh all   a small trial first (20 sources)
#
# Round 2 for the final model (every train sample as a source, other kinds, nothing repeated from round 1; ~6-7 h on one H100):
#   GPU_ID=5 NAME=synth2 TAG=s2 ALL_SRC=1 SEED=1 N_NEW=3 AVOID=outputs/synth/synth1/gen.jsonl C_MODEL=outputs/sft/v7_full_synth1/merged \
#     KINDS="multi:2,text:2,time:2,money:2,cond:1,missing:1,simple:1,back:1" setsid nohup bash synth_data.sh all > outputs/synth2.log 2>&1 < /dev/null &
#   ALL_SRC=1: sources = inputs/splits/all_train.txt (dev and unseen_apps too), examples from every other train row (--pool loo, as the final
#   model sees them). Dev then measures nothing: only for models trained with FULL=1. TAG (ids <src>__<TAG>p0), SEED (sampling, 0), KINDS
#   (weights, see tools/synth_gen.py), AVOID (gen.jsonl files of earlier rounds), GEN_MAX_TOKENS (900).
#
# Variables: NAME (synth1), SRC_IDS (source ids, default inputs/splits/sft_train.txt: the 1,061 samples C learned from, never dev or unseen_apps,
# so the A/B on dev stays clean), N_PARA (1) and N_NEW (2) texts per source, LIMIT (first K sources), RULE (strict | agree | hybrid; round 1 used agree), C_MODEL (the merged
# model of solver a, default outputs/sft/v4_mix25/merged), CONC_GEN (16), plus the Gemma settings of gemma_lib.sh (GEMMA, GEMMA_GPU_UTIL, GEMMA_KV...).
# Time on one H100, guessed from the dev runs (300 samples: Gemma ~13.5 min, C a few minutes): 1,061 sources x 3 texts = ~3,200 rows ->
# gen ~20-30 min, label_gemma ~2-2.5 h, label_c ~20-30 min. Each stage resumes nothing except gen (an existing gen.jsonl is continued) and the labelling
# stages with LABEL_CHUNK=N (N rows per run, finished chunks are kept and skipped on a rerun; invent_data.sh uses it).
#
# A/B on dev afterwards (variant C recipe on the 1,061 samples + the kept synthetic rows, ~45 min with the fla env, then the usual dev eval):
#   GPU_ID=5 VLLM_PORT=62556 SYNTH=synth1 SFT_NAME=v6_synth1 GOLD_SHARE=0.25 LAMS=1.0 \
#     setsid nohup bash -c 'CONDA_ENV=/xserver/xapps/conda-envs/tanpn-py310-paddle bash noisy_sft.sh train && CONDA_ENV=/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr bash noisy_sft.sh eval' \
#     > outputs/synth_ab.log 2>&1 < /dev/null &
set -euo pipefail
export VLLM_PORT="${VLLM_PORT:-62557}"
export CONDA_ENV="${SYNTH_CONDA_ENV:-/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr}"   # vLLM 0.28 for both servers
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "$(dirname "${BASH_SOURCE[0]}")/gemma_lib.sh"
cd "$RUN_DIR"
OUT="${OUT:-$RUN_DIR/outputs}"
NAME="${NAME:-synth1}"
D="$OUT/synth/$NAME"
ROOT_DATA="$D/data"
S="$RUN_DIR/inputs/splits"
ALL_SRC="${ALL_SRC:-0}"
if [ "$ALL_SRC" = 1 ]; then SRC_IDS="${SRC_IDS:-$S/all_train.txt}"; POOL_ARGS=(--pool loo); else SRC_IDS="${SRC_IDS:-$S/sft_train.txt}"; POOL_ARGS=(--pool unseen --exclude "$S/hold_all.txt"); fi
C_MODEL="${C_MODEL:-$OUT/sft/v4_mix25/merged}"
C_GPU_UTIL="$GPU_UTIL" C_MAX_SEQS="$MAX_SEQS"   # the 4B's settings from env.sh, before gemma_serve exports its own
mkdir -p "$D"
echo "python: $PYTHON | synthetic set: $D"

check_src() {  # the sources must stay out of dev and unseen_apps, or the A/B on dev measures nothing
  if [ "$ALL_SRC" = 1 ]; then echo "ALL_SRC=1: $(grep -c . "$SRC_IDS") sources from $SRC_IDS, dev and unseen_apps included: for FULL=1 models only, dev measures nothing"; return; fi
  "$PYTHON" - "$S" "$SRC_IDS" <<'PY'
import sys
S, src = sys.argv[1:]
ids = lambda f: {l.strip() for l in open(f) if l.strip()}
both = ids(src) & (ids(f"{S}/dev.txt") | ids(f"{S}/unseen_apps.txt"))
sys.exit(f"{len(both)} dev/unseen_apps ids are in {src}, e.g. {sorted(both)[:3]}") if both else print(f"{src}: {len(ids(src))} sources, none in dev or unseen_apps")
PY
}

label_run() {  # out_dir, then the backend flags
  local d=$1; shift
  mkdir -p "$d"
  local ids="$D/ids_synth.txt" chunk="${LABEL_CHUNK:-0}"
  local common=(--data "$ROOT_DATA" --mode gold "${POOL_ARGS[@]}" --lang en4 --shots 3 --opt_filter 0.2 --guards --rules --template_kwargs '{"enable_thinking": false}')
  if [ "$chunk" -le 0 ]; then  # one run over every row; the predictions are written at the end, so an interrupted run starts again
    "$PYTHON" lifemate.py llm "${common[@]}" --select "$ids" --out "$d/preds_gold.jsonl" "$@" 2>&1 | grep --line-buffered -v "^\[gold\]   " | tee "$d/run.log"
    return
  fi
  # LABEL_CHUNK=N: N rows per run, each chunk's predictions kept in $d/chunks/cNNN/ when it finishes; a rerun skips the finished chunks, so an
  # interruption costs at most one chunk. A chunk counts as finished only with one prediction line per id. Afterwards the chunks are joined in
  # order into $d/preds_gold.jsonl (what `select` reads); that file is only written once every chunk is complete.
  local cd="$d/chunks"
  mkdir -p "$cd"
  if [ -f "$cd/ids.copy" ] && ! cmp -s "$cd/ids.copy" "$ids"; then
    echo "$ids changed since the chunks of $d were made: delete $cd (and $d/preds_gold.jsonl) to label again from the start"; exit 2
  fi
  if [ ! -f "$cd/ids.copy" ]; then
    rm -f "$cd"/c*.ids
    split -l "$chunk" -d -a 3 --additional-suffix=.ids "$ids" "$cd/c"
    cp "$ids" "$cd/ids.copy"
  fi
  local f b total=0 skipped=0 n_chunks
  n_chunks=$(ls "$cd"/c*.ids | wc -l)
  for f in "$cd"/c*.ids; do
    b="${f%.ids}"
    total=$((total + 1))
    if [ -s "$b/preds_gold.jsonl" ] && [ "$(grep -c . "$b/preds_gold.jsonl")" -eq "$(grep -c . "$f")" ]; then skipped=$((skipped + 1)); continue; fi
    echo "[label] chunk $total/$n_chunks ($(grep -c . "$f") rows, $skipped already done) -> $b"
    mkdir -p "$b"
    "$PYTHON" lifemate.py llm "${common[@]}" --select "$f" --out "$b/preds_gold.jsonl" "$@" 2>&1 | grep --line-buffered -v "^\[gold\]   " | tee -a "$d/run.log"
    [ "$(grep -c . "$b/preds_gold.jsonl" 2>/dev/null || echo 0)" -eq "$(grep -c . "$f")" ] || { echo "chunk $b incomplete: see $d/run.log"; exit 1; }
  done
  cat "$cd"/c*/preds_gold.jsonl > "$d/preds_gold.jsonl.tmp"
  [ "$(grep -c . "$d/preds_gold.jsonl.tmp")" -eq "$(grep -c . "$ids")" ] || { echo "joined predictions: wrong line count"; exit 1; }
  mv "$d/preds_gold.jsonl.tmp" "$d/preds_gold.jsonl"
  echo "[label] $d/preds_gold.jsonl: $(grep -c . "$d/preds_gold.jsonl") rows from $n_chunks chunks"
}

stage_gen() {
  check_src
  gemma_serve "$D/vllm_gen.log"
  "$PYTHON" tools/synth_gen.py --data "$RUN_DIR/data" --ids "$SRC_IDS" --url "$VLLM_URL" --model "$MODEL" --n_para "${N_PARA:-1}" --n_new "${N_NEW:-2}" \
    --seed "${SEED:-0}" --max_tokens "${GEN_MAX_TOKENS:-900}" ${KINDS:+--kinds "$KINDS"} ${AVOID:+--avoid $AVOID} \
    --concurrency "${CONC_GEN:-16}" ${LIMIT:+--limit "$LIMIT"} --out "$D/gen.jsonl" 2>&1 | tee -a "$D/gen.log"
  vllm_stop
}

stage_build() {
  [ -f "$D/gen.jsonl" ] || { echo "no $D/gen.jsonl (stage gen)"; exit 2; }
  "$PYTHON" tools/synth_build.py build --gen "$D/gen.jsonl" --dir "$D" --data "$RUN_DIR/data" --tag "${TAG:-}" | tee "$D/build.log"
}

stage_label_gemma() {
  [ -f "$D/ids_synth.txt" ] || { echo "no $D/ids_synth.txt (stage build)"; exit 2; }
  gemma_serve "$D/vllm_label_gemma.log"
  GEMMA_LOCAL_KEY=local label_run "$D/label_gemma" --model api --backend api --api_base_url "$VLLM_URL" --api_model "$MODEL" \
    --api_key_env GEMMA_LOCAL_KEY --api_concurrency "${CONC:-16}" --api_temperature 0 --max_new 512
  vllm_stop
}

stage_label_c() {
  [ -f "$D/ids_synth.txt" ] || { echo "no $D/ids_synth.txt (stage build)"; exit 2; }
  [ -f "$C_MODEL/config.json" ] || { echo "no $C_MODEL (C_MODEL: the merged model of variant C)"; exit 2; }
  export MODEL=lifemate-sft VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1" GPU_UTIL="$C_GPU_UTIL" MAX_SEQS="$C_MAX_SEQS" MM_LIMIT= EXTRA_ARGS="${C_EXTRA_ARGS:-}"
  source "$RUN_DIR/serve_lib.sh"
  vllm_check_free
  vllm_start "$C_MODEL" "$D/vllm_label_c.log"
  label_run "$D/label_c" --model "$MODEL" --backend vllm --vllm_url "$VLLM_URL" --tokenizer "$TOKENIZER" --concurrency "${CONC:-32}"
  vllm_stop
}

stage_select() {
  local b="${B_LABEL:-label_gemma}"   # solver b: Gemma's run, or label_claude (hand-written solutions, tools/claude_synth.py)
  for x in label_c "$b"; do [ -f "$D/$x/preds_gold.jsonl" ] || { echo "no $D/$x/preds_gold.jsonl (stage $x)"; exit 2; }; done
  "$PYTHON" tools/synth_build.py select --dir "$D" --a "$D/label_c/preds_gold.jsonl" --b "$D/$b/preds_gold.jsonl" --rule "${RULE:-strict}"
}

stage_merge() {
  [ -n "${MERGE:-}" ] || { echo "MERGE=\"synth1 synth2\": the rounds to merge into outputs/synth/$NAME"; exit 2; }
  local dirs=() x
  for x in $MERGE; do [ -f "$OUT/synth/$x/ids_keep.txt" ] || { echo "no $OUT/synth/$x/ids_keep.txt (stage select of $x)"; exit 2; }; dirs+=("$OUT/synth/$x"); done
  "$PYTHON" tools/synth_build.py merge --dirs "${dirs[@]}" --out "$D" --data "$RUN_DIR/data"
}

case "${1:-}" in
  gen) stage_gen ;;
  build) stage_build ;;
  label_gemma) stage_label_gemma ;;
  label_c) stage_label_c ;;
  select) stage_select ;;
  merge) stage_merge ;;
  all) stage_gen; stage_build; stage_label_gemma; stage_label_c; stage_select ;;
  *) sed -n 2,36p "$0"; exit 2 ;;
esac
