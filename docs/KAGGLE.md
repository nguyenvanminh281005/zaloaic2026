# Kaggle GPU from Windows

Run commands from the LifeMate directory in PowerShell. The CLI runs inside
Ubuntu-22.04 WSL using the isolated Python 3.12 `.kaggle/cli` environment.
Kaggle executes jobs remotely; it does not expose CUDA as a local GPU.

```powershell
./experiments/kaggle/kaggle.ps1 check
./experiments/kaggle/kaggle.ps1 login
./experiments/kaggle/kaggle.ps1 init -Username YOUR_KAGGLE_USERNAME
./experiments/kaggle/kaggle.ps1 push
./experiments/kaggle/kaggle.ps1 status
./experiments/kaggle/kaggle.ps1 output
```

For modern API tokens, save only the token in `.kaggle/access_token`; the wrapper
loads it into the WSL process environment without printing it or using command-line
arguments. The login command shows the legacy credential destination. Obtain legacy API credentials
at https://www.kaggle.com/settings/api and save `kaggle.json` in the project's
`.kaggle/` directory. Do not paste credentials into chat. This directory is ignored
by Git. The wrapper sets `KAGGLE_CONFIG_DIR` for the WSL process.

`init` prepares a private notebook under `outputs/kaggle/kernel`. `push` uploads
and executes that notebook, consuming the account's available GPU quota. The
initial notebook only checks CUDA and writes `gpu-check.json`; it uploads no
project source, data or model weights. The account must be eligible for GPU use.

`output` downloads results to `outputs/kaggle/results`. Successful completion with
`gpu-check.json` confirms the remote GPU workflow works.

For ASR, the next stage is to attach private data/model datasets and package the
required project code. Do not install `requirements-gpu.txt` unchanged on Kaggle:
it targets the separate Vast.ai CUDA/vLLM stack. Inspect the allocated GPU and
preinstalled PyTorch first.

CLI reference: https://github.com/Kaggle/kaggle-cli/tree/main/docs

## ASR training

The subsequent MWER stage is prepared separately; see
[the MWER guide](../asr_branch_b/MWER.md). Generate its private kernel with
`py -3.14 experiments/kaggle/prepare_kaggle_mwer.py` after CE completes. This command
only prepares files and does not submit another GPU job.

2026-11-08: private dataset `nhphuoc/lifemate-asr-training` is ready.
Kernel `nhphuoc/lifemate-asr-train`, version 4, was submitted with
`--accelerator NvidiaTeslaT4`. Live logs confirmed epoch 1 reached batch 267
with optimizer/scheduler progress. Full epochs and final dev metrics are pending.
Version 1 expected an archive that Kaggle had already expanded; version 2 hit
the Transformers 4.46 processor's slow-tokenizer requirement. The runner now
handles expanded inputs and embeds the current trainer independently of the
uploaded dataset. Fast token offsets are retained separately for alignment.
Version 3 exhausted T4 memory at AdamW's multi-tensor update. Version 4 uses
`foreach=False`, releases logits before the optimizer step, and reuses its
completed 4,094 baseline transcripts instead of decoding them again initially.
Validation and subsequent epoch decoding remain enabled.

Read live execution progress with:

```bash
python experiments/kaggle/kaggle_cli.py kernels logs nhphuoc/lifemate-asr-train --follow
```

`experiments/kaggle/prepare_kaggle_asr.py --username nhphuoc` prepares a private dataset
and kernel under `outputs/kaggle/asr/`. It uses the labeled train audio only,
holding out the 300 IDs from `splits/dev.txt`. The kernel downloads
PhoWhisper-medium, checks a single training batch, then trains three epochs
with FP16 and batch size 1. Metrics include train/dev WER and CER. The final
resumable checkpoint is kept; older epoch checkpoints are removed after each
successful checkpoint save. The runner uses `--save-total-limit 1
--training-state-policy final` to avoid accumulating model and AdamW state
until disk space runs out. Intermediate checkpoints contain inference weights
only; exact optimizer/scheduler resume is available from the final checkpoint.
The trainer defaults remain full resumable checkpoints for every epoch.

With an authenticated current Kaggle CLI (Python 3.11+):

```bash
python experiments/kaggle/kaggle_cli.py datasets create -p outputs/kaggle/asr/dataset
python experiments/kaggle/kaggle_cli.py kernels push -p outputs/kaggle/asr/kernel --accelerator NvidiaTeslaT4
python experiments/kaggle/kaggle_cli.py kernels status nhphuoc/lifemate-asr-train
python experiments/kaggle/kaggle_cli.py kernels output nhphuoc/lifemate-asr-train -p outputs/kaggle/asr/results
```

Dataset creation is private by default; do not add `--public`. Both dataset
and kernel contain competition data and must remain private. On WSL, keep
the CLI environment and uv cache on the Linux filesystem: installing packages
under `/mnt/c` can fail with rename permission errors. Package the audio using
Windows Python if reading many files through WSL is slow.
