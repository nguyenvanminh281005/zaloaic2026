"""Merge a trained LoRA (lora_*.pt from train_lora.py) into a copy of the base checkpoint, in the base checkpoint's own layout.

    python3 sft/merge_lora.py --base Qwen/Qwen3.5-4B --lora outputs/sft/v1/lora_final.pt --out outputs/sft/v1/merged

transformers' save_pretrained may rename keys or drop parts the HF class does not have (Qwen3.5: the mtp.* layers), and vLLM then refuses
the checkpoint. Here every safetensors shard of the base is copied tensor by tensor: a weight with a LoRA becomes W + B A * scale (computed in
float32, stored in the original dtype), everything else is copied unchanged, and config, index, tokenizer and processor files are copied as
they are. Every LoRA module must match a "<module>.weight" key of the base, otherwise nothing is written.

--lam scales the whole update (W + lam * B A * scale): 1.0 is the trained model, 0.0 is the base model, in between is a weaker fine-tune
(the weight-space mix of the two). The parameter count does not change.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def base_dir(name):
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(name, local_files_only=True)


def merge(base, lora_path, out, overwrite=False, lam=1.0):
    if not 0.0 <= lam <= 2.0:
        raise SystemExit(f"--lam {lam}: expected a value between 0 and 2 (1 = the trained model)")
    src = base_dir(base)
    if os.path.realpath(out) == os.path.realpath(src):
        raise SystemExit("--out is the base model folder; refusing to touch it")
    if os.path.isdir(out) and os.listdir(out):
        if not overwrite:
            raise SystemExit(f"{out} is not empty; pass --overwrite to replace it")
        shutil.rmtree(out)  # an older merge (or a save_pretrained copy) must not be mixed with the new shards
    lora = torch.load(lora_path, map_location="cpu")
    shards = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    keys = {}
    for sh in shards:
        with safe_open(os.path.join(src, sh), framework="pt") as f:
            for k in f.keys():
                keys[k] = sh
    missing = [n for n in lora if f"{n}.weight" not in keys]
    if missing:
        raise SystemExit(f"{len(missing)} LoRA modules have no '<name>.weight' in the base checkpoint, e.g. {missing[:3]}; nothing written")
    os.makedirs(out, exist_ok=True)
    done = 0
    for sh in shards:
        tensors, meta = {}, None
        with safe_open(os.path.join(src, sh), framework="pt") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                name = k[: -len(".weight")] if k.endswith(".weight") else None
                if name in lora:
                    p = lora[name]
                    t = (t.float() + (p["b"].float() @ p["a"].float()) * (p["scale"] * lam)).to(t.dtype)
                    done += 1
                tensors[k] = t.contiguous()
        save_file(tensors, os.path.join(out, sh), metadata=meta or {"format": "pt"})
        print(f"  wrote {sh} ({len(tensors)} tensors)", flush=True)
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if not f.endswith(".safetensors") and os.path.isfile(p):
            shutil.copy(p, os.path.join(out, f))
    print(f"merged {done} of {len(lora)} LoRA modules (lam {lam}) into {out} ({len(keys)} tensors, same names as the base)", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-4B"))
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--lam", type=float, default=1.0, help="strength of the update: 1 = trained model, 0 = base model")
    a = ap.parse_args()
    merge(a.base, a.lora, a.out, a.overwrite, a.lam)


if __name__ == "__main__":
    main()
