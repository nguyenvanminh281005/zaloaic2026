from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.asr import SAMPLE_RATE, read_wav
from src.data import DEFAULT_ROOT, audio_path, load_samples, read_ids


def clips(root: Path, ids: list) -> list:
    """(audio path, reference text) for every user turn of the given train samples."""
    out = []
    for s in load_samples(root, "train", ids):
        out.append((audio_path(root, "train", s["audio"]), s["audio_text"]))
        out += [(audio_path(root, "train", t["audio"]), t["audio_text"]) for t in s.get("history", []) if t["role"] == "user"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Whisper-family ASR (e.g. PhoWhisper) on the train audio")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", default="vinai/PhoWhisper-medium")
    parser.add_argument("--ids", type=Path, nargs="+", default=[Path("splits/train_fit.txt"), Path("splits/unseen_apps.txt")], help="Train samples to learn from (never dev)")
    parser.add_argument("--out", type=Path, default=Path("models/phowhisper-medium-ft"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    processor = WhisperProcessor.from_pretrained(args.model)
    processor.tokenizer.set_prefix_tokens(language="vi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    start_token = model.config.decoder_start_token_id

    ids = [i for f in args.ids for i in read_ids(f)]
    data = clips(args.root, ids)
    print(f"{len(data)} clips from {len(ids)} samples", flush=True)
    waves = [read_wav(p) for p, _ in data]
    labels = [processor.tokenizer(text).input_ids for _, text in data]

    steps = args.epochs * math.ceil(len(data) / args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - s / steps))
    step, start = 0, time.monotonic()
    for epoch in range(args.epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for b in range(0, len(order), args.batch_size):
            batch = order[b : b + args.batch_size]
            feats = processor.feature_extractor([waves[i] for i in batch], sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
            seqs = [labels[i][1:] if labels[i][0] == start_token else labels[i] for i in batch]  # the model prepends decoder_start itself
            width = max(len(s) for s in seqs)
            target = torch.full((len(seqs), width), -100, dtype=torch.long)
            for row, s in enumerate(seqs):
                target[row, : len(s)] = torch.tensor(s)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_features=feats, labels=target.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == steps:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {loss.item():.4f} lr {scheduler.get_last_lr()[0]:.2e} {time.monotonic() - start:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    (args.out / "train_info.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()}, "clips": len(data), "steps": steps}, indent=1), encoding="utf-8")
    print(f"saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
