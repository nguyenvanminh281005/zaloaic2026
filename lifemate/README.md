# LifeMate — Offline Vietnamese Voice-to-Action Agent

Agent for **Zalo AI Challenge 2026 — LifeMate**: a spoken Vietnamese request goes in, a list of tool calls on the simulated apps (`zaic_tools`) and the final `state_hash` come out. Scored per sample as 0 when the final state is wrong, otherwise F1 over tool calls; final score = 100 / N × Σ score.

Constraints: whole system < 6B parameters (LLM < 5B, context ≤ 16,384), ≤ 30 s per sample on 1 × A30, fully offline, deterministic decoding. See [ROADMAP.md](ROADMAP.md) for the plan and progress.

## Data

Put the organisers' package at `../data/lifemate/` (git-ignored):

```
data/lifemate/
├── train/         # train.jsonl, train_tools_catalog.json, train_environment/, audio/, zaic_tools/
└── public_test/
```

Each split ships its own `zaic_tools`; one process can only import one split's copy (`src/data.py: import_zaic_tools`).

## Quick Start

```bash
cd lifemate
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux: .venv/bin/python

# 1. Unit tests (scorer rules + gold replay = 100 on train)
PYTHONPATH=. .venv/Scripts/python -m pytest -v

# 2. Dev / unseen-app splits (already committed in splits/)
PYTHONPATH=. .venv/Scripts/python scripts/make_splits.py

# 3. Score a submission on train, optionally on a subset
PYTHONPATH=. .venv/Scripts/python scripts/evaluate.py --pred outputs/dev/submission.jsonl --ids splits/dev.txt

# 4. Run the agent (MockLLM replays gold: pipeline check, must score 100) and score it
PYTHONPATH=. .venv/Scripts/python scripts/predict.py --ids splits/dev.txt --llm mock --out outputs/dev_mock/submission.jsonl
PYTHONPATH=. .venv/Scripts/python scripts/evaluate.py --pred outputs/dev_mock/submission.jsonl --ids splits/dev.txt

# 5. Organisers' schema check of a submission (run from data/lifemate)
PYTHONUTF8=1 PYTHONPATH=public_test python -m zaic_tools --split public_test --root . --validate submission.jsonl
```

On Windows set `PYTHONUTF8=1` when printing Vietnamese to the console.

## GPU machine (Vast.ai)

The team repo is private, so code and data are sent from the local machine over ssh (host alias `vast`):

```bash
bash scripts/sync_vast.sh push-data      # once: ../data/lifemate (~1.1 GB)
bash scripts/sync_vast.sh push           # code
ssh vast 'cd zaloaic2026/lifemate && bash setup.sh'   # venv (Python 3.12, uv), requirements-gpu.txt, models -> models/hf, pytest

# on the GPU box (inside tmux), with HF_HOME=$PWD/models/hf
PYTHONPATH=. .venv/bin/python scripts/transcribe.py --split train --ids splits/dev.txt --model openai/whisper-large-v3-turbo
PYTHONPATH=. .venv/bin/python scripts/predict.py --ids splits/dev.txt --llm configs/qwen3.5-4b.json --transcripts gold --out outputs/dev_qwen35/submission.jsonl
bash scripts/session1.sh                 # first session: ASR WER comparison + LLM zero-shot comparison on dev

bash scripts/sync_vast.sh pull           # outputs/ back to the local machine
```

GPU stack: vllm 0.31.0, torch 2.13.0 (CUDA 13.0, NVIDIA driver >= 580), transformers 5.17.0. LLM backends are JSON configs in `configs/`
(`engine`: `vllm` or `hf`; `tool_mode`: `native` passes the tools to the chat template, `text` lists them compactly in the system prompt).

## Splits

| File | Samples | Use |
|---|---|---|
| `splits/train_fit.txt` | 1,101 | prompt examples, fine-tuning |
| `splits/dev.txt` | 300 | main local metric (exec 232 / ask 44 / oos 24) |
| `splits/unseen_apps.txt` | 144 | samples using door_lock, medication, bike_rental, library, podcast_radio — kept out of training to estimate generalisation to unseen tools |
