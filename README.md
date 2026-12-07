# LifeMate: Offline Vietnamese Voice-to-Action Agent

Speak a request in Vietnamese ("Tắt đèn phòng khách rồi bật điều hoà 26 độ"), and the agent calls the right tools on a phone and smart-home simulator (alarms, calendar, messages, wallet, lights, ...) until the apps end up in the state the user wanted. Built for **Zalo AI Challenge 2026, LifeMate track**: **rank 98 of 2,200 teams**.

**Live demo:** https://zalo-aic.nvming.id.vn: speak or type, watch ASR → tool calls → app state → spoken reply, on a simulated 18-app household shown as a 3D house where a robot walks to each device the agent changes. Pick the project's fine-tuned 4B model (local GPU) or a free API model.

![LifeMate demo: one request to the fine-tuned 4B model turns off every light that is on and arms the home security; the robot in the 3D house flips each switch as the tool calls run](docs/img/demo.gif)

Constraints of the challenge: the whole system under 6B parameters (LLM under 5B, context ≤ 16k tokens), fully offline, ≤ 30 s per request on one GPU, deterministic decoding. A sample scores 0 if the final app state is wrong, otherwise the F1 of its tool calls.

## Results

Public test (634 spoken requests), each step added to the previous one:

| Step | Public score |
|---|---|
| Qwen3.5-4B zero-shot + off-the-shelf ASR | 41.09 |
| + LoRA SFT of the agent | 54.63 |
| + ASR fine-tune and model soup | 65.54 |
| + ASR blend (RNN-T ensemble, LM picks the transcript where they disagree) | **71.26** |

Agent alone, on gold transcripts (held-out dev: 300 samples; unseen apps: 144 samples using 5 apps never seen in training):

| Agent | Dev | Unseen apps |
|---|---|---|
| Qwen3.5-4B zero-shot | 56.66 | 58.51 |
| **Qwen3.5-4B + LoRA SFT** (local, 1.5–4 s per request) | **78.15** | 71.56 |
| DeepSeek V4.1 Flash via API, no reasoning | 70.97 | 73.15 |
| DeepSeek V4.1 Flash via API, reasoning | 79.44 | — |

The LoRA in this table was trained on the training split only; the submitted model (also used by the demo) was retrained on all labelled data, dev included, so it is scored only on the public test.

ASR word error rate on dev: 6.19% (fine-tuned PhoWhisper soup) → **4.54%** (blend).

## How it works

```
audio ─► ASR ─► agent loop (LLM ⇄ tools) ─► app state + tool calls ─► spoken reply
```

- **ASR:** PhoWhisper-medium fine-tuned on the challenge audio (SpecAugment, noise/speed augmentation, MWER), several runs averaged into a model soup with Optuna-chosen weights, speed TTA. For the submission it is blended with a 5-fold Gipformer RNN-T; where the two disagree, an LM scores the candidates. Details: [docs/ASR_PROGRESS.md](docs/ASR_PROGRESS.md), [docs/ASR_BLEND.md](docs/ASR_BLEND.md).
- **Agent:** Qwen3.5-4B with a LoRA trained on 1.1k tool-call traces. The prompt holds the tool schemas, a date table, and examples retrieved with BM25. Rules in code wrap the model: drop rarely used optional arguments, block repeated calls, give hints after empty look-ups, ask for missing information instead of guessing. Every call is validated against the schema before it runs.
- **Demo server:** FastAPI + vLLM in Docker, with a three.js view of the household. The default backend is a free API model (Nemotron via OpenRouter); the project's model loads on the GPU when a visitor picks it and the GPU has room (otherwise the request falls back to the API) and frees the GPU after idle minutes. Spoken replies use Piper TTS on the CPU; requests, music search and TTS have per-IP limits. Details: [docs/DEMO.md](docs/DEMO.md).

## Run

```bash
bash demo.sh on          # web demo in Docker at http://127.0.0.1:3636 (off | restart | status | logs | replay | api)
PYTHONPATH=. python -m pytest -q
```

Rerunning the competition pipeline needs the organisers' data in `data/lifemate/` (not redistributed) and the fine-tuned weights:

```bash
PYTHONPATH=. python scripts/predict.py --split public_test --llm configs/qwen3.5-4b-sft.json \
    --transcripts outputs/transcripts/<asr cache>.jsonl --bank-ids all --out outputs/public/submission.jsonl
PYTHONPATH=. python scripts/evaluate.py --pred <submission.jsonl> --ids splits/dev.txt     # score on train/dev
```

All flags, the data layout, GPU setup and how the LoRA is merged: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Repository

```
lifemate/      Python package: agent/ (loop, prompts, rules, LLM backends), asr/, tools/ (simulator), eval/ (official scorer), pipeline.py
scripts/       entry points: transcribe, predict, evaluate, merge_lora, bench_demo, ...
serve/         demo server (FastAPI) and web page
bench/         255 labelled requests on the demo household (scripts/bench_demo.py)
experiments/   ASR and agent training / research code
docs/          RESULTS.md (all measurements and error analysis), DEMO.md, ASR notes, DEVELOPMENT.md
```
