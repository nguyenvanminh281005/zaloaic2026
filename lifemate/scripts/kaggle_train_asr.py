"""Kaggle GPU entry point for the weighted PhoWhisper-medium trainer."""
from pathlib import Path
import os
import subprocess
import sys
import shutil
import zipfile


def run(*args, **kwargs):
    subprocess.run(list(args), check=True, **kwargs)


os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
run(sys.executable, "-m", "pip", "install", "transformers==4.46.3", "huggingface_hub<1")
import torch
from huggingface_hub import snapshot_download

if not torch.cuda.is_available():
    raise RuntimeError("Kaggle did not allocate a CUDA GPU")
print("GPU:", torch.cuda.get_device_name(), flush=True)
run("nvidia-smi")
input_root = Path("/kaggle/input")
archives = list(input_root.rglob("asr-input.zip"))
work = Path("/kaggle/working/asr-work")
if len(archives) == 1:
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(work)
    data_dir = work / "data"
elif not archives:
    # Kaggle normally expands uploaded ZIP files into the mounted dataset.
    roots = [p.parent.parent for p in input_root.rglob("train.py")
             if p.parent.name == "code" and (p.parent.parent / "data/train/train.jsonl").is_file()]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one expanded ASR dataset, found {roots}")
    data_dir = roots[0] / "data"
    shutil.copytree(roots[0] / "code", work / "code", dirs_exist_ok=True)
else:
    raise RuntimeError(f"Expected one training archive, found {archives}")
print(f"Training data: {data_dir}", flush=True)
if "TRAINER_SOURCE" in globals():
    (work / "code/train.py").write_text(TRAINER_SOURCE, encoding="utf-8")
checkpoint = snapshot_download("vinai/PhoWhisper-medium", local_dir="/kaggle/temp/phowhisper-medium", allow_patterns=["*.json", "*.txt", "*.model", "*.bin", "*.safetensors"])
common = [sys.executable, "-u", "train.py", "--data-dir", str(data_dir), "--checkpoint", checkpoint, "--precision", "fp16", "--batch-size", "1"]
if "BASELINE_PREDICTIONS" in globals():
    baseline = work / "train_predictions_baseline.jsonl"
    baseline.write_text(BASELINE_PREDICTIONS, encoding="utf-8")
    common += ["--baseline-predictions", str(baseline)]
run(*common, "--output-dir", "/kaggle/working/smoke", "--smoke-test", cwd=work / "code")
# Prune after each successful save, before the following epoch starts.
# Intermediate checkpoints contain weights; the final checkpoint also supports resume.
run(*common, "--output-dir", "/kaggle/working/asr-model", "--epochs", "3",
    "--save-total-limit", "1", "--training-state-policy", "final", cwd=work / "code")
