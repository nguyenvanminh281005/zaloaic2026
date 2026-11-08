# Continue CE training with MWER

Run this stage **after the cross-entropy checkpoint is complete**. The running
CE Kaggle job is unchanged. Start from `checkpoint-epoch-002` (or a CE checkpoint
selected using held-out dev WER). No external model is downloaded by this trainer.

## Objective

For each train utterance, generate a fresh greedy beam-search N-best list with
the current model (default 4 beams, no sampling). Recompute differentiable
sequence log probabilities by teacher forcing, sum lexical and EOS log
probabilities, and exclude the forced language/task prefix. No length
normalization is applied. Duplicate token sequences and unfinished beams with
no EOS are removed.

With `p = softmax(sequence_logp / temperature)`, optimize
`sum(p * word_error_count) + ce_weight * mean_reference_token_CE`.
Word error count is S + D + I using the existing Vietnamese normalization;
this is an expected **count**, not an average of per-utterance WER percentages.
Defaults: temperature 1, CE weight 0.1, AdamW learning rate 1e-6, one epoch.
These are starting settings, not a measured best configuration.

The implementation uses the exact first derivative
`p_i * (errors_i - expected_errors) / temperature` as a detached coefficient.
It rescans and backpropagates each candidate separately, avoiding keeping four
autograd graphs in memory. Dropout is disabled so the two scoring passes agree.
The reference CE gradient is added before a single clipped optimizer update.
Generation is without gradients; generation beam scores are never used as
detached substitutes for differentiable likelihoods. If fewer than two complete
beams remain, MWER has no useful gradient and CE still trains; the smoke test
requires at least two complete candidates and a finite successful update.

This follows N-best expected-word-error training:
https://research.google/pubs/minimum-word-error-rate-training-for-attention-based-sequence-to-sequence-models/

## Local/Linux GPU

From `asr_branch_b`, using the same PyTorch/Transformers environment as CE:

```bash
# Smoke: baseline evaluation on two dev clips + one MWER update, no checkpoint.
bash train_mwer.sh --data-dir /path/to/data \
  --checkpoint /path/to/checkpoint-epoch-003 --output-dir /path/to/mwer-smoke \
  --max-audios 2 --smoke-test

# Full stage (same train/dev split used by the CE Kaggle job).
bash train_mwer.sh --data-dir /path/to/data \
  --checkpoint /path/to/checkpoint-epoch-003 --output-dir /path/to/mwer \
  --epochs 1 --nbest 4 --learning-rate 1e-6 --ce-weight 0.1
```

The data root must contain `train/train.jsonl`, `dev/dev.jsonl` and referenced
audio. Dev labels are used only for evaluation and selecting the best model.
Do not train on public test. Smoke metrics on two clips are not full dev results.

CE optimizer/scheduler states are deliberately not loaded. This stage starts a
fresh low-LR optimizer. Resume **within MWER** by pointing `--checkpoint` to
`checkpoint-mwer-001` and keeping all other training arguments (including total
epochs and data paths) unchanged. Resume is at epoch boundaries, not mid-epoch.
For example, plan `--epochs 2` initially to resume epoch 2 after an interruption.
Use a new output directory for a new experiment; do not mix metrics from runs.

Every completed epoch saves model/tokenizer, `mwer_state.pt` (optimizer, scaler,
RNG and progress), and validation WER/CER in `metrics.jsonl`. `best.json` points
to the best dev checkpoint and keeps the original CE checkpoint if MWER does
not improve it. Preserve the original CE checkpoint, particularly when best
still points to it. MWER is more expensive than CE and improvement is not assured.

## Kaggle continuation

After `nhphuoc/lifemate-asr-train` finishes successfully, from the repository root:

```powershell
python scripts/prepare_kaggle_mwer.py --ce-epoch 2
```

This prepares `outputs/kaggle/mwer/kernel` without submitting a job. Its private
metadata attaches the existing ASR dataset and the CE notebook output as inputs.
The kernel embeds the current trainer, selects exactly `checkpoint-epoch-002`
from the attached output, runs the smoke test, then starts one MWER epoch.
Check the CE output contains the desired checkpoint before submitting. To use
another CE notebook pass `--ce-kernel owner/slug` to the preparation script.
Pass `--ce-epoch N` to choose another complete epoch. A failed CE run can be
used only if Kaggle preserved its complete checkpoint files in notebook output.
If Kaggle refuses the failed notebook as an input, recover the complete epoch
weights and processor into a private dataset, then prepare with
`--ce-dataset owner/checkpoint-dataset --ce-epoch 2` instead.

For the CE v4 disk-full failure, epoch 2 was recovered to
`outputs/kaggle/asr/recovered-v4/asr-model/checkpoint-epoch-002` and uploaded as
the private dataset `nhphuoc/lifemate-asr-ce-epoch2`. Its safetensors file is
3,055,544,304 bytes, matching the tensor offsets in its header. Rebuild this
MWER input configuration with:

```bash
python scripts/prepare_kaggle_mwer.py --ce-epoch 2 --ce-dataset nhphuoc/lifemate-asr-ce-epoch2
```

Using the authenticated Kaggle CLI environment:

```bash
python scripts/kaggle_cli.py kernels push -p outputs/kaggle/mwer/kernel --accelerator NvidiaTeslaT4
python scripts/kaggle_cli.py kernels logs nhphuoc/lifemate-asr-mwer --follow
python scripts/kaggle_cli.py kernels output nhphuoc/lifemate-asr-mwer -p outputs/kaggle/mwer/results
```

Outputs are under `mwer-model/`. The kernel does not automatically chain onto
the currently running CE job. Preparation and CPU math tests do not certify
GPU memory fit; its smoke test is the required first GPU check.
