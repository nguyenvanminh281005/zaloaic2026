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

## Splits

| File | Samples | Use |
|---|---|---|
| `splits/train_fit.txt` | 1,101 | prompt examples, fine-tuning |
| `splits/dev.txt` | 300 | main local metric (exec 232 / ask 44 / oos 24) |
| `splits/unseen_apps.txt` | 144 | samples using door_lock, medication, bike_rental, library, podcast_radio — kept out of training to estimate generalisation to unseen tools |
