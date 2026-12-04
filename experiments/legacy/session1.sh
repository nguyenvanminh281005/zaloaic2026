#!/usr/bin/env bash
# First GPU session, the unattended part (run from lifemate/ inside tmux after setup.sh):
#   tmux new -s s1 'bash experiments/legacy/session1.sh 2>&1 | tee outputs/logs/session1.log'
# A. WER of each ASR model on the dev audios   B. zero-shot score + time of each LLM on dev with gold transcripts
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=. HF_HOME=${HF_HOME:-$PWD/models/hf}
PY=.venv/bin/python
ASR_MODELS=${ASR_MODELS:-"openai/whisper-large-v3-turbo vinai/PhoWhisper-medium Qwen/Qwen3-ASR-0.6B-hf"}
LLM_CONFIGS=${LLM_CONFIGS:-"configs/qwen3.5-4b.json configs/qwen3-4b-2507.json"}
mkdir -p outputs/logs

for m in $ASR_MODELS; do
  echo "=== ASR $m"
  $PY scripts/transcribe.py --split train --ids splits/dev.txt --model "$m" --out "outputs/transcripts/dev__${m//\//__}.jsonl" || echo "ASR $m FAILED"
done

for c in $LLM_CONFIGS; do
  name=$(basename "$c" .json)
  echo "=== LLM $name (gold transcripts)"
  $PY scripts/predict.py --split train --ids splits/dev.txt --llm "$c" --transcripts gold --out "outputs/dev_${name}_gold/submission.jsonl" \
    && $PY scripts/evaluate.py --pred "outputs/dev_${name}_gold/submission.jsonl" --ids splits/dev.txt --report-json "outputs/dev_${name}_gold/report.json" \
    || echo "LLM $name FAILED"
done
echo "=== session1 done"
