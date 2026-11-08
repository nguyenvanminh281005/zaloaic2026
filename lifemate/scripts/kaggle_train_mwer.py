"""Kaggle MWER stage; attach the completed CE kernel as an input."""
import os
from pathlib import Path
import subprocess
import sys
import zipfile

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.run([sys.executable, "-m", "pip", "install", "transformers==4.46.3", "huggingface_hub<1"], check=True)
import torch

if not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU is required")
print("GPU:", torch.cuda.get_device_name(), flush=True)
work = Path("/kaggle/working/mwer-code")
for relative, source in CODE_FILES.items():
    target = work / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
inputs = Path("/kaggle/input")
manifests = [p for p in inputs.rglob("train.jsonl") if p.parent.name == "train" and (p.parent.parent / "dev/dev.jsonl").is_file()]
if not manifests:
    archives = list(inputs.rglob("asr-input.zip"))
    if len(archives) != 1:
        raise RuntimeError("Attach the private ASR training dataset")
    unpacked = Path("/kaggle/working/mwer-input")
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(unpacked)
    manifests = [unpacked / "data/train/train.jsonl"]
if len(manifests) != 1:
    raise RuntimeError(f"Ambiguous ASR datasets: {manifests}")
checkpoint_name = globals().get("CE_CHECKPOINT_NAME", "checkpoint-epoch-002")
checkpoints = sorted({p.parent for p in inputs.rglob("config.json") if p.parent.name == checkpoint_name and ((p.parent / "model.safetensors").is_file() or (p.parent / "pytorch_model.bin").is_file() or (p.parent / "model.safetensors.index.json").is_file())})
if not checkpoints:
    raise RuntimeError(f"Attach CE kernel output containing {checkpoint_name}; requested weights not found")
if len(checkpoints) != 1:
    raise RuntimeError(f"Ambiguous CE outputs: {checkpoints}")
checkpoint = checkpoints[0]
print(f"Continuing CE checkpoint: {checkpoint}", flush=True)
common = [sys.executable, "-u", "train_mwer.py", "--data-dir", str(manifests[0].parent.parent), "--checkpoint", str(checkpoint), "--nbest", "4", "--learning-rate", "1e-6", "--ce-weight", "0.1", "--epochs", "1"]
subprocess.run(common + ["--output-dir", "/kaggle/working/mwer-smoke", "--max-audios", "2", "--smoke-test"], cwd=work, check=True)
subprocess.run(common + ["--output-dir", "/kaggle/working/mwer-model"], cwd=work, check=True)
