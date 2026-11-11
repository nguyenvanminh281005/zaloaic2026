#!/usr/bin/env bash
# The two branches of 9/11 (run/README.md, "Vòng 2" and "Teacher Qwen3.5-27B"):
#   a (v8): synth1 re-selected with RULE=strict; round 2 synth2 (every train sample as a source, labeller v7 + Gemma 4 31B, RULE=strict);
#           merged into synth12; the 4B trained on it with FULL=1 (v8_full_synth12); public run with the shipped ASR
#   b (v9): Qwen3.5-27B fine-tuned with the variant C recipe on the 1,061 sft_train samples (t27_mix25) and measured on dev like C; if its
#           dev score on gold transcripts reaches GATE, it relabels the texts of synth1 and synth2 as solver a (Gemma's runs from branch a
#           are the check, RULE=strict) into synth1t / synth2t, merged into synth12t; the 4B trained on it with FULL=1 (v9_full_synth12t); public run
#
#   GPU_A=5 GPU_B=3 bash plan_v8_v9.sh a        branch a on GPU_A (~10 h)
#   GPU_A=5 GPU_B=3 bash plan_v8_v9.sh b        branch b on GPU_B: teacher ~3.5-4 h (training ~2.5 h, merge, dev three ways), then it waits
#                                               for branch a's synth2 (outputs/synth/synth2/select.txt), relabels (~2 h), v9 (~4.5 h)
#   GPU_A=5 GPU_B=5 bash plan_v8_v9.sh serial   one card: b's teacher, then a, then b's relabel and v9 (~20 h)
#   bash plan_v8_v9.sh teacher | relabel        one part of b alone (GPU_B)
#
# Each branch needs a whole H100 (Gemma 4 31B ~0.95 of it, the 27B training peaks at 65 GB). Run each with setsid nohup (see run/README.md).
# A step whose result exists is skipped, so after a failure the same command continues where it stopped.
# Variables: GPU_A, GPU_B, PORT_A (62556), PORT_B (62558), GATE (81.0: the teacher's dev score on gold transcripts must reach it; C 77.90,
# Gemma 4 31B untuned 79.83), FORCE_TEACHER=1 (relabel even below GATE), WAIT_H (hours branch b waits for branch a's synth2, 16).
set -euo pipefail
RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RUN_DIR"
OUT="${OUT:-$RUN_DIR/outputs}"
VLLM_ENV=/xserver/xapps/conda-envs/tanpn-vllm-unlimited-ocr
FLA_ENV=/xserver/xapps/conda-envs/tanpn-py310-paddle          # flash-linear-attention + causal-conv1d: ~8x faster training
GPU_A="${GPU_A:-5}" GPU_B="${GPU_B:-3}" PORT_A="${PORT_A:-62556}" PORT_B="${PORT_B:-62558}"
GATE="${GATE:-81.0}" WAIT_H="${WAIT_H:-16}"
SY="$OUT/synth"
T27="t27_mix25"
KINDS2="multi:2,text:2,time:2,money:2,cond:1,missing:1,simple:1,back:1"
PY="$VLLM_ENV/bin/python"
say() { echo; echo "######## $(date '+%m-%d %H:%M') $*"; }
have() { if [ -f "$1" ]; then echo "skip: $1 exists"; return 0; fi; return 1; }

train_4b() {  # sft_name synth_name gpu port: data, training (fla env), public run; FULL=1 (every train sample + the kept synthetic rows)
  local name=$1 synth=$2 gpu=$3 port=$4
  say "4B $name on $synth (GPU $gpu)"
  have "$OUT/sft/data/train_$name.jsonl" || GPU_ID=$gpu FULL=1 SYNTH=$synth SFT_NAME=$name CONDA_ENV=$VLLM_ENV bash noisy_sft.sh data
  have "$OUT/sft/$name/lora_final.pt" || GPU_ID=$gpu FULL=1 SYNTH=$synth SFT_NAME=$name CONDA_ENV=$FLA_ENV bash noisy_sft.sh train
  have "$OUT/public_${name}_lam1.0_medium_all/submission.jsonl" \
    || GPU_ID=$gpu VLLM_PORT=$port FULL=1 SYNTH=$synth SFT_NAME=$name CONDA_ENV=$VLLM_ENV bash noisy_sft.sh eval
  echo "submission: $OUT/public_${name}_lam1.0_medium_all/submission.jsonl"
}

branch_a() {
  export GPU_ID=$GPU_A VLLM_PORT=$PORT_A
  say "a1: synth1 re-selected with RULE=strict (round 1 used agree; its files are kept as *_agree.txt)"
  [ -f "$SY/synth1/ids_keep_agree.txt" ] || cp "$SY/synth1/ids_keep.txt" "$SY/synth1/ids_keep_agree.txt"
  [ -f "$SY/synth1/select_agree.txt" ] || cp "$SY/synth1/select.txt" "$SY/synth1/select_agree.txt"
  if head -1 "$SY/synth1/select.txt" | grep -q "^select (strict)"; then echo "skip: synth1 already strict"; else NAME=synth1 RULE=strict bash synth_data.sh select; fi
  say "a2: round 2 (synth2)"
  have "$SY/synth2/select.txt" || NAME=synth2 TAG=s2 ALL_SRC=1 SEED=1 N_NEW=3 AVOID="$SY/synth1/gen.jsonl" C_MODEL="$OUT/sft/v7_full_synth1/merged" \
    KINDS="$KINDS2" RULE=strict bash synth_data.sh all
  say "a3: merge synth1 + synth2 -> synth12"
  have "$SY/synth12/merge.txt" || MERGE="synth1 synth2" NAME=synth12 bash synth_data.sh merge
  train_4b v8_full_synth12 synth12 "$GPU_A" "$PORT_A"
}

teacher() {
  say "b1: Qwen3.5-27B, variant C recipe on the 1,061 sft_train samples (GPU $GPU_B)"
  local common=(GPU_ID=$GPU_B VLLM_PORT=$PORT_B BASE_MODEL=Qwen/Qwen3.5-27B SFT_NAME=$T27 GOLD_SHARE=0.25 LAMS=1.0 NEED_GB=75)
  have "$OUT/sft/$T27/lora_final.pt" || env "${common[@]}" CONDA_ENV=$FLA_ENV bash noisy_sft.sh train
  # the 27B in vLLM: 0.9 of the card (weights ~54 GB), not the 0.22 of the 4B
  have "$OUT/noisy_sft_$T27.txt" || env "${common[@]}" GPU_UTIL=0.9 MAX_SEQS=16 CONDA_ENV=$VLLM_ENV bash noisy_sft.sh eval
}

gate() {  # the teacher's dev score on gold transcripts against GATE
  "$PY" - "$OUT/asrgap_${T27}_lam1.0_medium_holdout/preds_gold_scores.json" "$GATE" "${FORCE_TEACHER:-0}" <<'PY'
import json, sys
path, gate, force = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "1"
s = json.load(open(path))["report"]["all"]["score"]
print(f"teacher dev (gold transcripts): {s:.2f}  | GATE {gate} | C 77.90, Gemma 4 31B untuned 79.83")
if s >= gate:
    print("passed: the teacher relabels synth1 and synth2")
elif force:
    print("below GATE, FORCE_TEACHER=1: relabel anyway")
else:
    sys.exit("below GATE: no relabelling (FORCE_TEACHER=1 to relabel anyway); branch a's v8 stays the candidate")
PY
}

relabel() {
  gate
  local waited=0
  until [ -f "$SY/synth2/select.txt" ]; do  # branch a's round 2 done: its texts and Gemma's runs on them are final
    [ "$waited" -lt $((WAIT_H * 3600)) ] || { echo "waited ${WAIT_H} h for $SY/synth2/select.txt (branch a); stopping"; exit 2; }
    [ "$waited" -gt 0 ] || echo "waiting for branch a's synth2 ($SY/synth2/select.txt), checking every 5 min ..."
    sleep 300; waited=$((waited + 300))
  done
  local x tag all d
  for spec in "synth1::0" "synth2:s2:1"; do  # name : id tag : ALL_SRC (the example pool Gemma's runs used)
    IFS=: read -r x tag all <<<"$spec"
    d="$SY/${x}t"
    say "b2: $x relabelled by the teacher -> ${x}t (same texts and ids, Gemma's runs copied from $x)"
    if [ ! -f "$d/select.txt" ]; then
      mkdir -p "$d"
      cp "$SY/$x/gen.jsonl" "$d/gen.jsonl"
      have "$d/ids_synth.txt" || GPU_ID=$GPU_B NAME=${x}t TAG=$tag bash synth_data.sh build
      [ -d "$d/label_gemma" ] || cp -r "$SY/$x/label_gemma" "$d/label_gemma"
      have "$d/label_c/preds_gold_scores.json" || GPU_ID=$GPU_B VLLM_PORT=$PORT_B NAME=${x}t ALL_SRC=$all C_MODEL="$OUT/sft/$T27/merged" \
        GPU_UTIL=0.9 MAX_SEQS=16 bash synth_data.sh label_c
      NAME=${x}t RULE=strict bash synth_data.sh select
    else
      echo "skip: $d/select.txt exists"
    fi
  done
  say "b3: merge synth1t + synth2t -> synth12t"
  have "$SY/synth12t/merge.txt" || MERGE="synth1t synth2t" NAME=synth12t bash synth_data.sh merge
  train_4b v9_full_synth12t synth12t "$GPU_B" "$PORT_B"
}

case "${1:-}" in
  a) branch_a ;;
  b) teacher; relabel ;;
  teacher) teacher ;;
  relabel) relabel ;;
  serial) teacher; branch_a; relabel ;;
  *) sed -n 2,21p "$0"; exit 2 ;;
esac
