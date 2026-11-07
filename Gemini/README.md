# DataMate: Qwen3.5 + BM25 + three-plan ReAct

Vietnamese business-data prediction with a fine-tuned Qwen3.5-9B LoRA adapter.
Model weights/tokenizer: https://huggingface.co/ZRT235/datamate-qwen35-lora . This repository includes runtime
source, the 3,000-document RAG corpus and public_test only; it contains no raw
training split, SFT training file, tokenized training data or optimizer state.

## Run on Linux / WSL with a CUDA GPU

Use the existing training environment, or install the CUDA/Unsloth environment
with `bash scripts/setup_qwen35.sh`. See docs/RUN_PUBLIC_TEST.md for details.
For a private model repository, authenticate using `hf auth login` first.

```bash
export PYTHON_BIN=.venv-qwen35/bin/python
export MODEL_REPO=ZRT235/datamate-qwen35-lora
export MODEL_REVISION=e1733befdb58a06c6f77b418ad588f8d506c7ab9
bash scripts/run_public_predict.sh --limit 1

set -o pipefail
bash scripts/run_public_predict.sh 2>&1 | tee public-test-predict.log
```

Set MODEL_REVISION to a specific Hub commit for reproducible downloads.
Alternatively unset MODEL_REPO and set ADAPTER to a local adapter directory.
Output directories are timestamped under results/qwen35/.

## Prediction behavior

- BM25 scores question text only and retrieves up to 3 matching questions;
  SQL/reasoning are attached only after ranking. Exact self/duplicate questions
  are excluded. Examples do not supply answers or observations.
- Three independent sampled ReAct rollouts use separate database/workspaces.
  At least two completed plans must agree on the final JSON; otherwise abstain.
- Console and progress.json show progress/ETA and cumulative abstain, exact
  two-plan agreement and three-plan agreement counts. summary.json records totals.
- submission.jsonl contains predictions; trajectories.jsonl records all plans.
  Context overflow is reported without silently truncating the prompt.

Source business tables and rulebook for public_test are provided in public_test/.
RAG text contains worked examples derived from train but no gold answer values.
Do not index evaluation questions themselves when reporting held-out accuracy.
