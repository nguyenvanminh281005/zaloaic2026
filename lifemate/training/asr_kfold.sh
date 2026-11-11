#!/usr/bin/env bash
# k-fold fine-tuning of PhoWhisper-medium on the server: an ASR transcript with realistic errors for every train clip, to train the LLM on.
#
#   bash asr_kfold.sh                       3 folds on GPU 0, one after the other
#   GPUS="0 1 2" bash asr_kfold.sh          the 3 folds at the same time, one per card (fold i goes to the (i mod number of cards)-th card)
#   K=5 GPUS="0 1" bash asr_kfold.sh        5 folds: each model trains on 80% of the samples instead of 67% (noise closer to the shipped ASR); more runs
#   PLAN_ONLY=1 bash asr_kfold.sh           write the folds and print their sizes, nothing else (a second, no GPU)
#   ONLY_FOLDS="1" bash asr_kfold.sh        only fold 1 (to redo one that failed); FORCE=1 redoes folds that are finished
#   SPLITS="train_fit unseen_apps" bash asr_kfold.sh     leave the dev samples out of the folds altogether (default: all 1,545 samples)
#   NBEST=3 OUT=outputs/asr_kfold_nb bash asr_kfold.sh     also "alts": up to 2 other beam hypotheses per clip (lifemate.py asr --nbest; for --nbest LLM training)
#   KEEP_MODELS=1 bash asr_kfold.sh         keep the fold weights (3 GB each; by default they are deleted after the transcription)
#
# Why: the ASR we ship has heard every train clip and copies the gold text back (0.5% WER on clips it trained on), so the LLM never sees the kind of
# error the real ASR makes on clips it has not heard (~10% WER: "Nguyễn Thị Lan" -> "Nguyễn Hữu Lan", "tầng hai" -> "đèn hẹ"). Here each sample is
# transcribed by a model that trained without it: the samples are split in K folds, fold i's model trains on the other folds and transcribes fold i.
# Details and the file layout are in sft/asr_kfold.py.
#
# Per fold: sft/asr_kfold.py train (3 epochs, lr 1e-5, effective batch 16, AdamW, fp16 autocast: the recipe that reproduced the friend's dev WER on
# Kaggle; the model sits on one card, ~15-20 GB) then lifemate.py asr (fp16, greedy, language vi, 200 tokens: the decoding of every ASR file so far),
# so the noise is the production ASR's. Not timed on the H100 yet: on two T4s one fold's training took ~2 hours (4,094 clips, 3 epochs); an H100 is
# several times faster, so expect tens of minutes per fold.
#
# Output (OUT, default outputs/asr_kfold/):
#   folds.json, foldN_heldout.txt, foldN_train.txt     which samples each fold held out (the plan is refused if it changes under existing folds)
#   foldN/summary.json, foldN/train.log, foldN/asr.log WER of 150 held-out clips after each epoch; training and transcription logs
#   asr_foldN.json                                     the fold's held-out transcripts (layout of inputs/asr_dev.json)
#   asr_train_kfold.json                               all folds together: the file to train the LLM on, with a transcript for every clip
#   asr_kfold_report.txt                               WER per fold, how many requests are transcribed exactly, examples of said / heard
#
# Needs: the competition AUDIO of the train samples in data/train/audio/ (771 MB; it goes up with the rsync of run/; DATA=/other/folder points at another
# folder that holds train/ with train.jsonl and audio/), inputs/splits/, torch + transformers + a GPU, the base model vinai/PhoWhisper-medium in $HF_HOME (or the Hub
# reachable; ASR_BASE=/path/to/PhoWhisper-medium points at a local copy). Do not pip install into the vLLM environment: if its transformers is older than
# 4.56 the script still works (it falls back to torch_dtype=), and a separate environment is PYTHON=/path/to/other/python bash asr_kfold.sh.
# Each card needs ~NEED_GB (default 24) GB free. Stop nothing else: a vLLM using 0.22 of another card does not matter. Run it in tmux.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"   # HF_HOME, PYTHON; its forced CUDA_VISIBLE_DEVICES is replaced per job below
cd "$RUN_DIR"
OUT="${OUT:-$RUN_DIR/outputs/asr_kfold}"
DATA="${DATA:-$RUN_DIR/data}"
SPLITS_DIR="${SPLITS_DIR:-$RUN_DIR/inputs/splits}"
K="${K:-3}"
SEED="${SEED:-0}"
SPLITS="${SPLITS:-train_fit unseen_apps dev}"
GPUS="${GPUS:-0}"
NEED_GB="${NEED_GB:-24}"
EVAL_CLIPS="${EVAL_CLIPS:-150}"
FORCE="${FORCE:-0}"
KEEP_MODELS="${KEEP_MODELS:-0}"
ONLY_FOLDS="${ONLY_FOLDS:-$(seq -s ' ' 0 $((K - 1)))}"
TRAIN_ARGS=()
[ -z "${EPOCHS:-}" ] || TRAIN_ARGS+=(--epochs "$EPOCHS")
[ -z "${LR:-}" ] || TRAIN_ARGS+=(--lr "$LR")
[ "$FORCE" != 1 ] || TRAIN_ARGS+=(--force)
COMMON=(--out "$OUT" --data "$DATA" --splits-dir "$SPLITS_DIR" --seed "$SEED")
read -r -a GPU_LIST <<<"$GPUS"
mkdir -p "$OUT"

# 1. the folds (CPU)
"$PYTHON" sft/asr_kfold.py plan "${COMMON[@]}" --k "$K" --splits $SPLITS
[ "${PLAN_ONLY:-0}" != 1 ] || exit 0

# 2. checks
"$PYTHON" - "$DATA" <<'PY'
import json, os, sys
d = sys.argv[1]
r = json.loads(open(os.path.join(d, "train", "train.jsonl"), encoding="utf-8").readline())
p = os.path.join(d, "train", r["audio"])
if not os.path.isfile(p):
    sys.exit(f"no audio at {p}\ndata/train/audio/ is missing: it goes up with the rsync of run/ (771 MB); or point DATA at another folder that holds train/ with "
             f"train.jsonl and audio/, e.g. DATA=/path/to/train+public_test bash asr_kfold.sh")
print(f"audio found under {d}/train/audio")
PY
echo; echo "== environment"
"$PYTHON" - <<'E'
import torch, transformers
print(f"torch {torch.__version__}, transformers {transformers.__version__}, {torch.cuda.device_count()} visible card(s) in this shell")
E
if command -v nvidia-smi >/dev/null 2>&1; then
  for g in "${GPU_LIST[@]}"; do
    free_mb=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "GPU $g: $((free_mb / 1024)) GB free"
    [ "$((free_mb / 1024))" -ge "$NEED_GB" ] || { echo "GPU $g has less than $NEED_GB GB free (NEED_GB=...); pick another card with GPUS=..."; exit 2; }
  done
fi
if [ ! -d "${ASR_BASE:-}" ]; then
  "$PYTHON" - "${ASR_BASE:-vinai/PhoWhisper-medium}" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
base = sys.argv[1]
try:
    snapshot_download(base, local_files_only=True)
    print(f"base model {base} found in the local cache")
except Exception:
    try:
        HfApi().model_info(base, timeout=10)
        print(f"base model {base} is not in the cache but the Hub answers: the first fold downloads it (~3 GB)")
    except Exception as e:
        sys.exit(f"base model {base} is not in the cache and the Hub does not answer ({type(e).__name__}).\n"
                 f"Put a copy of vinai/PhoWhisper-medium on the server and run with ASR_BASE=/path/to/PhoWhisper-medium bash asr_kfold.sh")
PY
fi

# 3. train + transcribe each fold; cards in parallel, the folds of one card one after the other
run_fold() {  # fold gpu
  local f="$1" g="$2" d="$OUT/fold$1"
  if [ -f "$OUT/asr_fold$f.json" ] && [ "$FORCE" != 1 ]; then echo "[fold $f] asr_fold$f.json exists: skipped (FORCE=1 redoes it)"; return 0; fi
  mkdir -p "$d"
  echo "[fold $f] GPU $g: training ($(date +%H:%M))"
  CUDA_VISIBLE_DEVICES="$g" "$PYTHON" sft/asr_kfold.py train "${COMMON[@]}" --fold "$f" --eval-clips "$EVAL_CLIPS" "${TRAIN_ARGS[@]}" 2>&1 | tee "$d/train.log" | grep --line-buffered -E "^(fold|torch|epoch|base:|\{)|done|Error|Traceback|Retry|Connection" | sed -u "s/^/[fold $f] /" || true
  [ -f "$d/done.json" ] || { echo "[fold $f] training did not finish: see $d/train.log"; return 1; }
  echo "[fold $f] GPU $g: transcribing the held-out samples ($(date +%H:%M))"
  CUDA_VISIBLE_DEVICES="$g" "$PYTHON" lifemate.py asr --data "$DATA" --model "$d/phowhisper-medium-ft" --language vi --max_new 200 \
      --select "$OUT/fold${f}_heldout.txt" ${NBEST:+--nbest "$NBEST"} --out "$OUT/asr_fold$f.json.tmp" 2>&1 | tee "$d/asr.log" | grep --line-buffered -E "done|Error|Traceback" | sed -u "s/^/[fold $f] /" || true
  [ -s "$OUT/asr_fold$f.json.tmp" ] || { echo "[fold $f] transcription failed: see $d/asr.log"; return 1; }
  mv "$OUT/asr_fold$f.json.tmp" "$OUT/asr_fold$f.json"
  [ "$KEEP_MODELS" = 1 ] || rm -rf "$d/phowhisper-medium-ft"
  echo "[fold $f] done ($(date +%H:%M))"
}

pids=()
for idx in "${!GPU_LIST[@]}"; do
  (
    for f in $ONLY_FOLDS; do
      [ $((f % ${#GPU_LIST[@]})) -eq "$idx" ] || continue
      run_fold "$f" "${GPU_LIST[$idx]}" || exit 1
    done
  ) &
  pids+=($!)
done
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
[ "$bad" = 0 ] || { echo "a fold failed; the others finished. Fix it and run again (finished folds are skipped)"; exit 1; }

# 4. gather
echo; echo "== merge"
"$PYTHON" sft/asr_kfold.py merge "${COMMON[@]}"
