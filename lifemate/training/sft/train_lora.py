"""LoRA fine-tune of the LLM on sft/build_data.py output, then merge the adapter into the weights and save a full model vLLM can serve.

    python3 sft/train_lora.py --model Qwen/Qwen3.5-4B --data outputs/sft/data/train.jsonl --eval_data outputs/sft/data/dev.jsonl --out outputs/sft/v1

Plain PyTorch, no peft: every nn.Linear of the language-model layers gets a low-rank update (W + B A * alpha / r, B starts at zero), the base
weights stay frozen in bf16. One sample per forward pass (prompts are 6-9k tokens), gradients accumulated over --accum samples, gradient
checkpointing on. The loss is computed only where an assistant token is predicted, and only those logits are materialised (logits_to_keep).
At the end the update is added into a copy of the base checkpoint (sft/merge_lora.py: same files, same key names), so vLLM loads it
like the base model and the parameter count does not change. Runs on the GPU in CUDA_VISIBLE_DEVICES (env.sh: physical GPU 7).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

SKIP = ("visual", "vision", "lm_head", "embed", "mtp", "merger")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        upd = (self.drop(x).to(self.a.dtype) @ self.a.t()) @ self.b.t()
        return self.base(x) + (upd * self.scale).to(x.dtype)

    def merged(self) -> nn.Linear:
        with torch.no_grad():
            w = self.base.weight.float() + (self.b @ self.a) * self.scale
            self.base.weight.copy_(w.to(self.base.weight.dtype))
        return self.base


def load_model(name, dtype):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(name)
    archs = getattr(cfg, "architectures", None) or []
    kw = dict(dtype=dtype)  # no device_map: that needs accelerate; load, then move
    # keep the checkpoint's own class (Qwen3.5 is a vision-language checkpoint), so the merged model saves in the same format
    cls = AutoModelForImageTextToText if any(a.endswith("ForConditionalGeneration") for a in archs) else AutoModelForCausalLM
    return cls.from_pretrained(name, **kw).to("cuda:0" if torch.cuda.is_available() else "cpu")


def add_lora(model, r, alpha, dropout):
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layers." in f".{n}" and not any(s in n for s in SKIP)]
    for n in targets:
        parent, leaf = model.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), r, alpha, dropout))
    return targets


def lora_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def load_lora(model, path):
    """--init_lora: start from a finished LoRA (lora_final.pt of another run, same rank, alpha and target layers) instead of a fresh one."""
    saved = torch.load(path, map_location="cpu")
    mods = dict(lora_modules(model))
    if set(saved) != set(mods):
        raise SystemExit(f"--init_lora {path}: its {len(saved)} LoRA modules are not this model's {len(mods)} (names differ, e.g. "
                         f"{sorted(set(saved) ^ set(mods))[:3]}); same --rank/--alpha as that run?")
    with torch.no_grad():
        for n, m in mods.items():
            p = saved[n]
            if p["a"].shape != m.a.shape or p["b"].shape != m.b.shape or abs(p["scale"] - m.scale) > 1e-9:
                raise SystemExit(f"--init_lora {path}: {n} has shapes {tuple(p['a'].shape)}/{tuple(p['b'].shape)}, scale {p['scale']}; "
                                 f"this run has {tuple(m.a.shape)}/{tuple(m.b.shape)}, scale {m.scale}")
            m.a.copy_(p["a"].to(m.a.device, m.a.dtype))
            m.b.copy_(p["b"].to(m.b.device, m.b.dtype))
    print(f"initial LoRA: {len(mods)} modules loaded from {path} (a fresh optimizer and a new warmup/cosine schedule start from them)", flush=True)


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def sample_loss(model, rec, device):
    ids = torch.tensor(rec["input_ids"], device=device).unsqueeze(0)
    keep = torch.cat([torch.arange(a - 1, b - 1) for a, b in rec["spans"]]).to(device)  # logits at p predict token p + 1
    target = ids[0, keep + 1]
    try:
        logits = model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits[0]
        if logits.shape[0] != keep.shape[0]:
            raise ValueError("logits_to_keep ignored")
    except (TypeError, ValueError):
        logits = model(input_ids=ids, use_cache=False).logits[0, keep]
    return F.cross_entropy(logits.float(), target), keep.shape[0]


def evaluate(model, data, device):
    model.eval()
    tot, n, t0 = 0.0, 0, time.time()
    print(f"dev loss on {len(data)} samples ...", flush=True)
    with torch.no_grad():
        for j, rec in enumerate(data, 1):
            loss, k = sample_loss(model, rec, device)
            tot, n = tot + loss.item() * k, n + k
            if j % 16 == 0 or j == len(data):
                print(f"  dev {j}/{len(data)}, {time.time() - t0:.0f}s", flush=True)
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval_data")
    ap.add_argument("--eval_n", type=int, default=64, help="dev samples for the loss check (fixed subset; 0 = all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--accum", type=int, default=8, help="samples per optimizer step")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--save_every", type=int, default=250, help="samples between LoRA checkpoints (lora_latest.pt, overwritten); 0 = off")
    ap.add_argument("--init_lora", help="start from this lora_*.pt (continue the training of a finished run; optimizer and schedule start fresh)")
    ap.add_argument("--no_merge", action="store_true")
    ap.add_argument("--longest_first", type=int, default=0, help="test only: the N longest samples go first (with --stop_after N: does the worst case fit in memory?)")
    ap.add_argument("--stop_after", type=int, default=0, help="test only: stop after this many samples; order, learning-rate schedule and losses stay those of the full run, so the first lines can be compared with another run's log")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for mod in ("fla", "causal_conv1d"):
        try:
            __import__(mod)
        except ImportError:
            print(f"note: {mod} is not installed; the Gated DeltaNet layers use the slower PyTorch path (correct, slower, more memory)", flush=True)

    model = load_model(a.model, getattr(torch, a.dtype))
    for p in model.parameters():
        p.requires_grad_(False)
    targets = add_lora(model, a.rank, a.alpha, a.dropout)
    if a.init_lora:
        load_lora(model, a.init_lora)
    params = [p for _, m in lora_modules(model) for p in (m.a, m.b)]
    print(f"LoRA r={a.rank} alpha={a.alpha} on {len(targets)} linear layers, e.g. {targets[:3]}; trainable {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()

    train, dev = read(a.data), read(a.eval_data) if a.eval_data else []
    if dev and a.eval_n:
        dev = random.Random(1).sample(dev, min(a.eval_n, len(dev)))
    steps_total = math.ceil(len(train) * a.epochs / a.accum)
    warm = max(1, int(steps_total * a.warmup))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps_total - warm))))
    log = open(os.path.join(a.out, "train_log.jsonl"), "w", encoding="utf-8")
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    if dev:
        base_loss = evaluate(model, dev, device)
        print(f"dev loss before training {base_loss:.4f}", flush=True)
        log.write(json.dumps({"step": 0, "dev_loss": base_loss}) + "\n")

    print(f"training: {len(train)} samples x {a.epochs} epochs, {a.accum} samples per step, {steps_total} steps", flush=True)
    order, seen, step, run_loss, run_n, t0, toks = [], 0, 0, 0.0, 0, time.time(), 0
    n_samples = int(len(train) * a.epochs)
    while len(order) < n_samples:
        ep = list(range(len(train)))
        random.shuffle(ep)
        order += ep
    order = order[:n_samples]
    if a.longest_first:  # memory test: the longest samples first, so a short run with --stop_after meets the worst case
        order = sorted(range(len(train)), key=lambda j: -len(train[j]["input_ids"]))[:a.longest_first] + order
        print(f"--longest_first {a.longest_first}: the first samples have {len(train[order[0]]['input_ids'])} to "
              f"{len(train[order[a.longest_first - 1]]['input_ids'])} tokens (test only: order and schedule differ from a real run)", flush=True)
    for i, idx in enumerate(order, 1):
        rec = train[idx]
        loss, _ = sample_loss(model, rec, device)
        (loss / a.accum).backward()
        run_loss, run_n, toks = run_loss + loss.item(), run_n + 1, toks + len(rec["input_ids"])
        if i % a.accum == 0 or i == n_samples:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % max(1, a.log_every // a.accum) == 0 or i == n_samples or step <= 2:
                el = time.time() - t0
                msg = {"step": step, "of": steps_total, "sample": i, "loss": round(run_loss / run_n, 4), "lr": sched.get_last_lr()[0],
                       "tok_per_s": int(toks / el), "eta_min": round(el / i * (n_samples - i) / 60, 1)}
                if torch.cuda.is_available():
                    msg["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)   # PyTorch's own peak; nvidia-smi shows a few GB more
                print(json.dumps(msg), flush=True)
                log.write(json.dumps(msg) + "\n")
                run_loss, run_n = 0.0, 0
        if a.stop_after and i >= a.stop_after:
            print(f"stopped after {i} samples (--stop_after)", flush=True)
            break
        if a.save_every and i % a.save_every == 0 and i != n_samples:
            torch.save({n: {"a": m.a.detach().cpu(), "b": m.b.detach().cpu(), "scale": m.scale} for n, m in lora_modules(model)}, os.path.join(a.out, "lora_latest.pt"))
        if i % len(train) == 0 or i == n_samples:  # end of each epoch (the LoRA is kept also without a dev set: a run on all the data has none)
            if dev:
                d = evaluate(model, dev, device)
                print(f"epoch {i / len(train):.1f}: dev loss {d:.4f}", flush=True)
                log.write(json.dumps({"sample": i, "dev_loss": d}) + "\n")
            else:
                print(f"epoch {i / len(train):.1f}: done (no dev set)", flush=True)
            torch.save({n: {"a": m.a.detach().cpu(), "b": m.b.detach().cpu(), "scale": m.scale} for n, m in lora_modules(model)},
                       os.path.join(a.out, f"lora_epoch{i / len(train):.1f}.pt"))
    log.close()
    torch.save({n: {"a": m.a.detach().cpu(), "b": m.b.detach().cpu(), "scale": m.scale} for n, m in lora_modules(model)}, os.path.join(a.out, "lora_final.pt"))
    if a.no_merge:
        return
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from merge_lora import merge  # into a copy of the base checkpoint, same key names, so vLLM loads it like the base
    out = os.path.join(a.out, "merged")
    merge(a.model, os.path.join(a.out, "lora_final.pt"), out, overwrite=True)
    print(f"serve it with: MODEL_PATH={out} MODEL=lifemate-sft bash serve_vllm.sh", flush=True)

if __name__ == "__main__":
    main()
