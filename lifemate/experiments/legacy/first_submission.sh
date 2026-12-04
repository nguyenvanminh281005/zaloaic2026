#!/usr/bin/env bash
# Fastest path to a public submission (run from lifemate/ inside tmux after setup.sh):
#   tmux new -s v0 'bash experiments/legacy/first_submission.sh 2>&1 | tee outputs/logs/v0.log'
# whisper-large-v3-turbo transcripts for dev + public_test -> 50 dev samples as a sanity check -> full public_test.
set -euxo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
PY=.venv/bin/python
ASR=${ASR:-openai/whisper-large-v3-turbo}
LLM=${LLM:-configs/qwen3.5-4b.json}
NAME=$(basename "$LLM" .json)
T_DEV=outputs/transcripts/train__${ASR//\//__}.jsonl
T_PUB=outputs/transcripts/public_test__${ASR//\//__}.jsonl
mkdir -p outputs/logs

$PY scripts/transcribe.py --split train --ids splits/dev.txt --model "$ASR" --batch-size 32
$PY scripts/transcribe.py --split public_test --model "$ASR" --batch-size 32

head -50 splits/dev.txt > outputs/dev50.txt
$PY scripts/predict.py --ids outputs/dev50.txt --llm "$LLM" --transcripts "$T_DEV" --out "outputs/dev50_${NAME}_asr/submission.jsonl"
$PY scripts/evaluate.py --pred "outputs/dev50_${NAME}_asr/submission.jsonl" --ids outputs/dev50.txt --report-json "outputs/dev50_${NAME}_asr/report.json"

$PY scripts/predict.py --split public_test --llm "$LLM" --transcripts "$T_PUB" --out "outputs/public_${NAME}_v0/submission.jsonl"
echo "=== first submission: outputs/public_${NAME}_v0/submission.jsonl"
