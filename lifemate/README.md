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

# 4. Run the agent (MockLLM replays gold: pipeline check, scores 100 with the filter and repeat blocking off) and score it
PYTHONPATH=. .venv/Scripts/python scripts/predict.py --ids splits/dev.txt --llm mock --opt-filter 0 --no-block-repeats --out outputs/dev_mock/submission.jsonl
PYTHONPATH=. .venv/Scripts/python scripts/evaluate.py --pred outputs/dev_mock/submission.jsonl --ids splits/dev.txt

# 5. Organisers' schema check of a submission (run from data/lifemate)
PYTHONUTF8=1 PYTHONPATH=public_test python -m zaic_tools --split public_test --root . --validate submission.jsonl
```

On Windows set `PYTHONUTF8=1` when printing Vietnamese to the console.

## Agent options (v3)

`scripts/predict.py` defaults to the measured setup; each piece can be switched off to compare:

| Flag | Default | Meaning |
|---|---|---|
| `--prompt en\|vi` | `en` | English rules, 23-row date table with week labels, date hints computed from the request (`src/prompts.py`, `src/dates.py`); `vi` is the original Vietnamese prompt |
| `--opt-filter T` | `0.2` | drop optional arguments that gold passes in fewer than `T` of a tool's calls (`src/optfilter.py`); `0` = off |
| `--guards` / `--no-guards` | on | send a plain-text question back once (the LLM must call `sys.ask_missing_info`), list the tools when a missing one is called, hint on empty look-ups, stop after two dead steps |
| `--rules` / `--no-rules` | on | `src/rules.py`: no query on `contacts.search` for a mail draft or after an empty answer, no date range on `list_events` without a date in the request, tool-specific hints for empty results, a tool is blocked after two empty answers |
| `--offset-hints` | off | with rules: spell out "before / after N minutes" in the request (no measured gain) |
| `--block-repeats` / `--no-block-repeats` | on | skip any exact repeat of an executed call (off: only reads since the last write) |
| `--timeguard` / `--no-timeguard` | on | `src/timeguard.py`: when the request states exactly one clock time (or one "N phút nữa") and the call has another, the time of the call is fixed before it runs |
| `--moneyguard` / `--no-moneyguard` | on | `src/moneyguard.py`: for "(nếu) không đủ thì lấy tiết kiệm / ngân hàng" requests the paying account follows the balances the agent has already read |
| `--recheck-new` / `--no-recheck-new` | on | one second look (the RECHECK message) when the first answer calls no tool and an installed app has no labelled call in the example bank; `--recheck` does it for every sample |
| `--opt-keep-said` / `--no-opt-keep-said` | on | the optional-argument filter keeps a value the user said word for word |
| `--ask-ends-run` | off | `sys.ask_missing_info` ends the sample; by default the LLM goes on with the other parts of the request |
| `--bank-ids all` | `splits/train_fit.txt` | the examples and the filter statistics come from every train sample; use it for public/private runs, never when scoring on train |

## Best configuration so far: v18 (soup of v8 and v17) + the friend's ASR (public 66.60)

Qwen3.5-4B (4.66B parameters, one model: no extra weights) whose weights are the **equal average of two fine-tunes**, both merged at strength 1.0:

- **v8** = LoRA on all 1,545 train rows (read through k-fold ASR transcripts, a quarter with the gold text) + 5,988 synthetic rows (train requests rewritten or invented
  by Gemma 4 31B, kept when two solvers reach the same final state);
- **v17** = the same recipe + 630 augmentation rows of the failed train cases (paraphrases, other names / brands / rooms, other numbers and dates; the friend's
  `augmentation`, imported with `training/tools/synth_import.py`).

Averaging the two (`scripts/soup.py`) costs no training and no parameters. The training code is in [training/](training/README.md) (recipe, rebuild order, what each piece
contributed). The weights are not in git. Inference code and prompt are the same as for v8: only the weights changed. Run it with every guard on (the defaults):

```bash
bash scripts/build_v18.sh <v8 lora_final.pt> <v17 lora_final.pt>      # merges both at 1.0 and averages them -> models/lifemate-v18
PYTHONPATH=. python scripts/predict.py --split public_test --llm configs/qwen3.5-4b-sft-v18.json \
    --transcripts outputs/transcripts/<asr cache>.jsonl --bank-ids all --out outputs/public_v18/submission.jsonl
```

| Public score (634 samples, noise about +-1.4; same ASR `G1F2DM1_optuna_tta7`, guards, `--recheck-new --opt-keep-said`) | |
|---|---|
| **v18 = soup of v8 and v17** | **66.60** |
| v17 (v8 + 630 augmentation rows) | 66.14 |
| v8 (`configs/qwen3.5-4b-sft-v8.json`) | 65.54 |
| v8 with ASR `D_specaug_e8_tta` 64.38; with `avg_D_M1_tta` 63.98 | |
| earlier: v6 (round 1 only) 63.85, LoRA at strength 0.75 on gold text 54.63, base model 41.09 | |

None of the differences between v8, v17 and v18 (+0.60, +0.46) is separable from public noise on its own; the soup is kept because it is not worse than either parent and
the parents disagree on 50% of the samples that call tools unseen in training (20% elsewhere), where averaging should reduce variance. Tried and dropped since: JSON prompt
60.32, invented-app synthetic data 61.95 (v6 63.85), agent-v2 data 63.01. Failure analysis and the measurements behind every default: [docs/RESULTS.md](docs/RESULTS.md),
sections "Bản tốt nhất (12/11)" and "Bản tốt nhất (11/11)".

The model was trained on the exact prompts `src/` builds, so these must stay byte-identical unless it is trained again: the system prompt and examples, the BM25
retrieval over words and word pairs (`src/examples.py`), the tool descriptions (the catalog's own text plus the x-one-of rule, no `returns`), and tool results as
`json.dumps` cut at 6,000 characters (`src/tools.py: observation`). Parity with the pipeline that produced the scores (`training/lifemate.py`) was checked on the
634 public samples by replaying the recorded raw model outputs of the v8 runs (65.54, 64.38; the prompt and the agent do not depend on the weights, so v17 and v18 use the same path) through `src/agent.py`: chat messages of every step, tool calls and
`state_hash` identical in 634 of 634 (the check needs the competition data and is not a unit test; the unit tests in `tests/` cover each guard).

The HTML reports in `docs/` explain the algorithm (`report.html`) and the task from scratch (`bai_toan.html`). The earlier model (LoRA at 0.75, public 54.63) is still
described by `configs/qwen3.5-4b-sft.json`.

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

`docs/report.html` section 2.1 shows the exact prompt of one sample; regenerate it after a prompt change with
`PYTHONPATH=. python scripts/render_prompt.py --id train_0070 --template <chat_template.jinja of Qwen/Qwen3.5-4B>` (needs `../data/lifemate`, jinja2).

## Splits

| File | Samples | Use |
|---|---|---|
| `splits/train_fit.txt` | 1,101 | prompt examples, fine-tuning |
| `splits/dev.txt` | 300 | main local metric (exec 232 / ask 44 / oos 24) |
| `splits/unseen_apps.txt` | 144 | samples using door_lock, medication, bike_rental, library, podcast_radio — kept out of training to estimate generalisation to unseen tools |
