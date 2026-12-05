# LifeMate — Offline Vietnamese Voice-to-Action Agent

Agent for **Zalo AI Challenge 2026 — LifeMate**: a spoken Vietnamese request goes in, a list of tool calls on the simulated apps (`zaic_tools`) and the final `state_hash` come out. Scored per sample as 0 when the final state is wrong, otherwise F1 over tool calls; final score = 100 / N × Σ score.

Constraints: whole system < 6B parameters (LLM < 5B, context ≤ 16,384), ≤ 30 s per sample on 1 × A30, fully offline, deterministic decoding. See [ROADMAP.md](ROADMAP.md) for the plan and progress.

## Data

Put the organisers' package at `data/lifemate/` (git-ignored):

```
data/lifemate/
├── train/         # train.jsonl, train_tools_catalog.json, train_environment/, audio/, zaic_tools/
└── public_test/
```

Each split ships its own `zaic_tools`; one process can only import one split's copy (`lifemate/tools/sandbox.py: import_zaic_tools`).

## Web demo

Speak a Vietnamese request in the browser and watch ASR → tool calls → app state → spoken reply, on a simulated 18-app household: `bash demo.sh on` (Docker; `off`, `status`, `logs`, `replay`), then open http://127.0.0.1:3636 (the model loads on the first request and gives the GPU back after 15 idle minutes). Details, timings and options (local model vs API backend): [docs/DEMO.md](docs/DEMO.md).

## Layout

```
zaloaic2026/                   # repo root (was lifemate/ until 12/2026)
├── lifemate/                  # Python package (import as `lifemate.*`, run with PYTHONPATH=.)
│   ├── data.py                # samples, catalog, splits, transcript caches
│   ├── agent/                 # tool-calling agent
│   │   ├── loop.py            # run_agent: LLM → OptFilter → rules → validate → call, guards
│   │   ├── prompts.py, dates.py, examples.py, specs.py   # prompt text (byte-identical to SFT training)
│   │   ├── rules.py, optfilter.py                         # code rules around the model
│   │   └── backends/          # base (LLM, Prompt, Reply, MockLLM) · local (vLLM / transformers) · api (OpenAI-compatible) · build_llm
│   ├── tools/                 # ToolEnv protocol · sandbox.py: the organisers' simulated apps (zaic_tools), demo World
│   ├── pipeline.py            # VoiceAgent: ASR → agent → spoken reply, multi-turn Conversation
│   ├── asr/                   # audio.py, text.py (normalisation, WER), models.py (Whisper, Qwen3-ASR), blend.py, gipformer/
│   └── eval/scorer.py         # official score formula, replayed through ToolEnv
├── scripts/                   # entry points: predict, evaluate, transcribe, make_splits, merge_lora, render_prompt
│   └── asr/                   # the submitted ASR recipe: tta → gipformer_transcribe → blend_candidates → blend_score_* → blend
├── serve/                     # FastAPI demo server + static page, run.sh (keep-alive)
├── experiments/               # training and research code (ASR fine-tune / soup / MWER / Optuna, Kaggle, Vast, branch B)
├── tests/                     # pytest; tests/golden: every agent prompt on dev, hashed (must not change)
├── configs/  splits/  docs/
```

## Quick Start

```bash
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
| `--prompt en\|vi` | `en` | English rules, 23-row date table with week labels, date hints computed from the request (`lifemate/agent/prompts.py`, `lifemate/agent/dates.py`); `vi` is the original Vietnamese prompt |
| `--opt-filter T` | `0.2` | drop optional arguments that gold passes in fewer than `T` of a tool's calls (`lifemate/agent/optfilter.py`); `0` = off |
| `--guards` / `--no-guards` | on | send a plain-text question back once (the LLM must call `sys.ask_missing_info`), list the tools when a missing one is called, hint on empty look-ups, stop after two dead steps |
| `--rules` / `--no-rules` | on | `lifemate/agent/rules.py`: no query on `contacts.search` for a mail draft or after an empty answer, no date range on `list_events` without a date in the request, tool-specific hints for empty results, a tool is blocked after two empty answers |
| `--offset-hints` | off | with rules: spell out "before / after N minutes" in the request (no measured gain) |
| `--block-repeats` / `--no-block-repeats` | on | skip any exact repeat of an executed call (off: only reads since the last write) |
| `--ask-ends-run` | off | `sys.ask_missing_info` ends the sample; by default the LLM goes on with the other parts of the request |
| `--bank-ids all` | `splits/train_fit.txt` | the examples and the filter statistics come from every train sample; use it for public/private runs, never when scoring on train |

## Best model so far: LoRA SFT at strength 0.75 (public 54.63)

Qwen3.5-4B fine-tuned with LoRA on the 1,061 `sft_train` rows (code in the team member's `run/sft/`, not in this repo), merged into the base weights at strength 0.75 (same 4.66B parameters). The weights are not in git; to rebuild them from the trained `lora_final.pt`:

```bash
PYTHONPATH=. .venv/bin/python scripts/merge_lora.py --lora <lora_final.pt>     # -> models/lifemate-sft-lam0.75 (--lam 0.75 by default)
PYTHONPATH=. .venv/bin/python scripts/predict.py --split public_test --llm configs/qwen3.5-4b-sft.json \
    --transcripts outputs/transcripts/<asr cache>.jsonl --bank-ids all --out outputs/public_sft/submission.jsonl
```

The model was trained on the exact prompts `lifemate/agent/` builds, so these must stay byte-identical unless it is trained again (`tests/test_golden.py` checks every prompt of 300 dev samples under 4 configs): the system prompt and examples, the BM25 retrieval over words and word pairs (`lifemate/agent/examples.py`), the tool descriptions (the catalog's own text plus the x-one-of rule, no `returns`), and tool results as `json.dumps` cut at 6,000 characters (`lifemate/agent/specs.py: observation`). This was checked against the pipeline that produced the scores: 300 dev samples and 634 public samples, 3,170 steps, identical text after the chat template, identical calls and `state_hash`.

Measurements, failure analysis and next steps: [docs/RESULTS.md](docs/RESULTS.md). The HTML reports in `docs/` explain the algorithm (`report.html`) and the task from scratch (`bai_toan.html`).

## GPU machine (Vast.ai)

The team repo is private, so code and data are sent from the local machine over ssh (host alias `vast`):

```bash
bash experiments/legacy/sync_vast.sh push-data      # once: data/lifemate (~1.1 GB)
bash experiments/legacy/sync_vast.sh push           # code
ssh vast 'cd zaloaic2026/lifemate && bash setup.sh'   # venv (Python 3.12, uv), requirements-gpu.txt, models -> models/hf, pytest

# on the GPU box (inside tmux), with HF_HOME=$PWD/models/hf
PYTHONPATH=. .venv/bin/python scripts/transcribe.py --split train --ids splits/dev.txt --model openai/whisper-large-v3-turbo
PYTHONPATH=. .venv/bin/python scripts/predict.py --ids splits/dev.txt --llm configs/qwen3.5-4b.json --transcripts gold --out outputs/dev_qwen35/submission.jsonl
bash experiments/legacy/session1.sh                 # first session: ASR WER comparison + LLM zero-shot comparison on dev

bash experiments/legacy/sync_vast.sh pull           # outputs/ back to the local machine
```

GPU stack: vllm 0.31.0, torch 2.13.0 (CUDA 13.0, NVIDIA driver >= 580), transformers 5.17.0. LLM backends are JSON configs in `configs/`
(`engine`: `vllm` or `hf`; `tool_mode`: `native` passes the tools to the chat template, `text` lists them compactly in the system prompt).

`docs/report.html` section 2.1 shows the exact prompt of one sample; regenerate it after a prompt change with
`PYTHONPATH=. python scripts/render_prompt.py --id train_0070 --template <chat_template.jinja of Qwen/Qwen3.5-4B>` (needs `data/lifemate`, jinja2).

## Splits

| File | Samples | Use |
|---|---|---|
| `splits/train_fit.txt` | 1,101 | prompt examples, fine-tuning |
| `splits/dev.txt` | 300 | main local metric (exec 232 / ask 44 / oos 24) |
| `splits/unseen_apps.txt` | 144 | samples using door_lock, medication, bike_rental, library, podcast_radio — kept out of training to estimate generalisation to unseen tools |
