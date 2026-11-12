"""Weight average ("model soup") of merged checkpoints of the same base: out = sum_i w_i * model_i, tensor by tensor.

    python3 sft/soup.py --models outputs/sft/v8_full_synth12/merged outputs/sft/v17_full_aug/merged --out outputs/sft/v18_soup_v8_v17/merged

Every model must have the same shards, tensor names, shapes and dtypes (merge_lora.py keeps the base layout, so merged models of one base do).
Tensors equal in all models (everything without a LoRA) are copied from the first; the others are averaged in float32 and stored in the
original dtype. Config, tokenizer and the other files are copied from the first model. --weights default: equal. The parameter count does
not change. CPU, a few minutes, about 10 GB of RAM (one shard of each model at a time).
"""
import argparse
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def soup(models, out, weights=None, overwrite=False):
    w = weights or [1.0 / len(models)] * len(models)
    if len(w) != len(models) or abs(sum(w) - 1.0) > 1e-6:
        raise SystemExit(f"--weights {w}: one weight per model, summing to 1")
    if any(os.path.realpath(out) == os.path.realpath(m) for m in models):
        raise SystemExit("--out is one of the models; refusing to touch it")
    lists = [sorted(f for f in os.listdir(m) if f.endswith(".safetensors")) for m in models]
    if not lists[0] or any(l != lists[0] for l in lists):
        raise SystemExit(f"the models do not have the same safetensors shards: {lists}")
    if os.path.isdir(out) and os.listdir(out):
        if not overwrite:
            raise SystemExit(f"{out} is not empty; pass --overwrite to replace it")
        shutil.rmtree(out)
    tmp = out.rstrip("/") + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    mixed = same = 0
    for sh in lists[0]:
        fs = [safe_open(os.path.join(m, sh), framework="pt") for m in models]
        try:
            keys = sorted(fs[0].keys())
            if any(sorted(f.keys()) != keys for f in fs[1:]):
                raise SystemExit(f"{sh}: the tensor names differ between the models; nothing written")
            tensors = {}
            for k in keys:
                ts = [f.get_tensor(k) for f in fs]
                if any(t.shape != ts[0].shape or t.dtype != ts[0].dtype for t in ts[1:]):
                    raise SystemExit(f"{sh}: {k} has another shape or dtype in one model; nothing written")
                if all(torch.equal(ts[0], t) for t in ts[1:]):
                    tensors[k] = ts[0].contiguous()
                    same += 1
                else:
                    if not ts[0].is_floating_point():
                        raise SystemExit(f"{sh}: {k} differs and is not a float tensor; nothing written")
                    acc = sum(t.float() * wi for t, wi in zip(ts, w))
                    tensors[k] = acc.to(ts[0].dtype).contiguous()
                    mixed += 1
            save_file(tensors, os.path.join(tmp, sh), metadata=fs[0].metadata() or {"format": "pt"})
            print(f"  wrote {sh} ({len(tensors)} tensors)", flush=True)
        finally:
            for f in fs:
                f.__exit__(None, None, None)
    for f in os.listdir(models[0]):
        p = os.path.join(models[0], f)
        if not f.endswith(".safetensors") and os.path.isfile(p):
            shutil.copy(p, os.path.join(tmp, f))
    if mixed == 0:
        shutil.rmtree(tmp)
        raise SystemExit("the models are identical: nothing to average")
    os.rename(tmp, out)  # the folder appears only when complete (config.json is what the eval looks for)
    print(f"soup of {len(models)} models, weights {w}: {mixed} tensors averaged, {same} identical -> {out}", flush=True)
    return mixed, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="merged model folders (2 or more)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="+", type=float)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if len(a.models) < 2:
        raise SystemExit("--models: at least two")
    soup(a.models, a.out, a.weights, a.overwrite)


if __name__ == "__main__":
    main()
