# Branch B: PhoWhisper-medium weighted fine-tuning

For the prepared second-stage N-best MWER trainer, Kaggle continuation kernel,
resume instructions, and objective details, see [MWER.md](MWER.md).

This directory is a self-contained training package for the existing Vietnamese
ASR pipeline. It fine-tunes the local **PhoWhisper-medium** baseline checkpoint
(`vinai/PhoWhisper-medium`), not an LLM or the large Whisper variant. The data,
baseline checkpoint, and output directory are supplied at runtime; none are
embedded in the package.

Use Python 3.10 or newer.

## What branch B does

1. Reads every final and historical user WAV/transcript pair in `train/train.jsonl`.
2. Decodes the complete training audio set with the baseline before epoch 1.
3. Aligns each baseline hypothesis with its reference words using Levenshtein
   edit distance. All target subword tokens belonging to a replaced or missed
   reference word receive `error_weight` (default `1.5`); other valid target
   tokens receive `1.0`. Insertions in the hypothesis do not increase any
   target-token weight.
4. Computes per-token cross-entropy, excludes padding, and divides the weighted
   loss by the sum of valid token weights.
5. After each epoch, decodes the complete train set again. Those updated
   hypotheses determine the weights for the next epoch.
6. Logs baseline and epoch WER/CER and substitution/deletion/insertion counts
   to `output-dir/metrics.jsonl`, and saves a resumable model/optimizer/
   scheduler checkpoint under `output-dir/checkpoint-epoch-NNN/`.

WER follows the existing ASR scorer: Unicode NFC, lowercase, and punctuation
removed using `\\w+`. CER uses characters of those normalized words joined by
single spaces. If `data-dir` contains a labeled `dev`, `validation`, or `valid`
split, it is decoded and scored with the same metrics after the baseline and
each epoch. Otherwise, metrics are reported on train, and the log makes the
split explicit.

## Expected data layout

Pass the directory that contains the split folders:

```text
/path/to/data/
├── train/
│   ├── train.jsonl
│   └── audio/...
└── dev/                  # optional; dev.jsonl and audio/...
    └── dev.jsonl
```

Each JSONL row must have `audio`, `audio_text`, and may have `history`; each
user history turn must have `role: "user"`, `audio`, and `audio_text`. Audio is
16-bit PCM WAV. Audio paths in JSONL are relative to the split directory.

The baseline directory must contain the local Hugging Face model, tokenizer,
and feature-extractor files for PhoWhisper-medium. This package never substitutes
a Kaggle path or downloads a baseline implicitly.

## Install on a Linux GPU server

Unzip the package, enter `asr_branch_b`, and create an environment. Install a
CUDA-enabled PyTorch build that matches the server's NVIDIA driver; for example,
use the official PyTorch selector at <https://pytorch.org/get-started/locally/>
and then install the remaining package dependencies:

```bash
cd asr_branch_b
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the CUDA build of torch for this server from the PyTorch selector.
python -m pip install -r requirements.txt
```

Check the GPU and data paths before loading the model:

```bash
nvidia-smi
bash train.sh \
  --data-dir /path/to/data \
  --checkpoint /path/to/baseline \
  --output-dir /path/to/output \
  --check-data
```

## Run a one-batch smoke test

This decodes at most two train WAVs with the baseline, performs one weighted
training batch, and does not save a model checkpoint:

```bash
bash train.sh \
  --data-dir /path/to/data \
  --checkpoint /path/to/baseline \
  --output-dir /path/to/smoke-output \
  --max-audios 2 \
  --smoke-test
```

The package's alignment/scoring tests can be run without loading a model:

```bash
python -m unittest discover -s tests -v
```

## Train

```bash
bash train.sh \
  --data-dir /path/to/data \
  --checkpoint /path/to/baseline \
  --output-dir /path/to/output
```

Defaults are read from `config.example.json` (3 epochs, batch size 2, and
error weight 1.5). Override the weight or other settings from the command line,
or copy/edit the JSON config and pass `--config /path/to/config.json`:

```bash
bash train.sh --data-dir /path/to/data --checkpoint /path/to/baseline \
  --output-dir /path/to/output --error-weight 2.0 --batch-size 1
```

For a separate labeled validation directory, pass
`--validation-dir /path/to/dev`. The directory must contain `dev/dev.jsonl` or
`dev.jsonl`.

## Resume

Pass an epoch checkpoint as `--checkpoint`. Use the same data, config, batch
size, and total epoch count as the original run; the checkpoint contains model,
optimizer, scheduler, loss-scaler, and decoded train/validation predictions:

```bash
bash train.sh \
  --data-dir /path/to/data \
  --checkpoint /path/to/output/checkpoint-epoch-001 \
  --output-dir /path/to/output
```

The saved scheduler and optimizer state continue at the next epoch, without
re-running the baseline decode. See `metrics.jsonl`, `train_predictions_*.jsonl`,
and `checkpoint-epoch-*/` inside the output directory.
