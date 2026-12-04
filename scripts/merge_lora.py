from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE = "Qwen/Qwen3.5-4B"
LAM = 0.75  # strength of the fine-tune in the best submission (public 54.63); 1.0 is the trained model, 0.0 the base model


def base_dir(name: str) -> Path:
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, local_files_only=True))


def merge(base: str, lora_path: Path, out: Path, lam: float = LAM, overwrite: bool = False) -> int:
    """Copy the base checkpoint into `out` with W + lam * B A * scale for every LoRA module; returns the number of modules merged.

    Every safetensors shard is copied tensor by tensor (save_pretrained would rename keys and drop the mtp.* layers, which vLLM then
    refuses); the update is computed in float32 and stored in the weight's own dtype; config and tokenizer files are copied unchanged.
    The parameter count does not change.
    """
    if not 0.0 <= lam <= 2.0:
        raise SystemExit(f"--lam {lam}: expected a value between 0 and 2 (1 = the trained model)")
    src = base_dir(base)
    if out.resolve() == src.resolve():
        raise SystemExit("--out is the base model folder; refusing to touch it")
    if out.is_dir() and any(out.iterdir()):
        if not overwrite:
            raise SystemExit(f"{out} is not empty; pass --overwrite to replace it")
        shutil.rmtree(out)
    lora: Dict[str, Dict[str, torch.Tensor]] = torch.load(lora_path, map_location="cpu")
    shards = sorted(p for p in src.iterdir() if p.suffix == ".safetensors")
    keys = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            keys.update({k: shard.name for k in f.keys()})
    missing = [n for n in lora if f"{n}.weight" not in keys]
    if missing:
        raise SystemExit(f"{len(missing)} LoRA modules have no '<name>.weight' in the base checkpoint, e.g. {missing[:3]}; nothing written")
    out.mkdir(parents=True, exist_ok=True)
    merged = 0
    for shard in shards:
        tensors = {}
        with safe_open(str(shard), framework="pt") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                name = k[: -len(".weight")] if k.endswith(".weight") else None
                if name in lora:
                    p = lora[name]
                    t = (t.float() + (p["b"].float() @ p["a"].float()) * (p["scale"] * lam)).to(t.dtype)
                    merged += 1
                tensors[k] = t.contiguous()
        save_file(tensors, str(out / shard.name), metadata=meta or {"format": "pt"})
        print(f"  wrote {shard.name} ({len(tensors)} tensors)", flush=True)
    for p in src.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy(p, out / p.name)
    print(f"merged {merged} of {len(lora)} LoRA modules (lam {lam}) into {out} ({len(keys)} tensors, same names as the base)")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge a trained LoRA (lora_final.pt) into a copy of the base checkpoint")
    parser.add_argument("--base", default=os.environ.get("BASE_MODEL", BASE), help="Hugging Face id (from the local cache) or a folder")
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("models/lifemate-sft-lam0.75"), help="Folder the config configs/qwen3.5-4b-sft.json points to")
    parser.add_argument("--lam", type=float, default=LAM, help="strength of the update: 1 = trained model, 0 = base model")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    merge(args.base, args.lora, args.out, args.lam, args.overwrite)


if __name__ == "__main__":
    main()
