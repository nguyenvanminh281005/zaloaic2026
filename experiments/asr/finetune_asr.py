from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from lifemate.asr import SAMPLE_RATE, change_speed, read_wav, wer
from lifemate.data import DEFAULT_ROOT, audio_path, load_samples, read_ids

Clip = Tuple[str, Path, str]  # (cache key = audio path relative to the split folder, wav path, reference text)


def clips(root: Path, ids: list) -> List[Clip]:
    """Every user turn (final request + history) of the given train samples."""
    out = []
    for s in load_samples(root, "train", ids):
        turns = [(s["audio"], s["audio_text"])] + [(t["audio"], t["audio_text"]) for t in s.get("history", []) if t["role"] == "user"]
        out += [(a, audio_path(root, "train", a), text) for a, text in turns]
    return out


def manifest_clips(path: Path) -> List[Clip]:
    """Extra data (TTS, public corpora): one {"audio": <wav path, absolute or relative to the manifest>, "text": ...} per line."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                wav = Path(row["audio"])
                out.append((str(wav), wav if wav.is_absolute() else path.parent / wav, row["text"]))
    return out


def fold_split(ids: List[str], folds: int, fold: int, seed: int) -> Tuple[List[str], List[str]]:
    """(train ids, held-out ids) for one fold; folds are fixed by the seed."""
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    held = set(order[fold::folds])
    return [i for i in ids if i not in held], [i for i in ids if i in held]


def transcribe(model, processor, waves: List[np.ndarray], batch_size: int, device: str) -> List[str]:
    texts = []
    for b in range(0, len(waves), batch_size):
        feats = processor.feature_extractor(waves[b : b + batch_size], sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(feats.input_features.to(device), attention_mask=feats.attention_mask.to(device), language="vi", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200)
        texts += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
    return texts


def augment(wave: np.ndarray, pool: List[np.ndarray], args: argparse.Namespace, rng: np.random.Generator) -> np.ndarray:
    """Train-time waveform augmentation: random speed, then additive white or babble noise at a random SNR."""
    if args.speed_perturb:
        wave = change_speed(wave, float(rng.choice(args.speed_perturb)))
    if args.noise_prob and rng.random() < args.noise_prob:
        if rng.random() < 0.5:
            noise = rng.standard_normal(len(wave)).astype(np.float32)
        else:
            other = pool[int(rng.integers(len(pool)))]
            noise = np.resize(other, len(wave)).astype(np.float32)
        snr = rng.uniform(*args.noise_snr)
        power = float(np.mean(wave**2)) + 1e-10
        noise *= math.sqrt(power / (float(np.mean(noise**2)) + 1e-10) / 10 ** (snr / 10))
        wave = wave + noise
    return wave


def evaluate(model, processor, data: List[Clip], waves: List[np.ndarray], batch_size: int, device: str) -> Tuple[float, float, List[str]]:
    model.eval()
    model.config.use_cache = True
    hyps = transcribe(model, processor, waves, batch_size, device)
    model.config.use_cache = False
    model.train()
    refs = [text for _, _, text in data]
    return wer(refs, hyps)[0], wer(refs, hyps, canonical=True)[0], hyps


def swats_switch(params, optimizer, swats: dict, beta1: float, beta2: float, step: int, sched, reason: str):
    """Replace Adam by SGD with momentum beta1 and lr (1 - beta1) * estimate, keeping the same schedule from `step` on."""
    lr = (1 - beta1) * swats["ema"] / (1 - beta2 ** swats["k"])
    del optimizer
    torch.cuda.empty_cache()
    optimizer = torch.optim.SGD(params, lr=lr, momentum=beta1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: sched(step + s))
    swats["switched"] = {"step": step, "lr": lr, "reason": reason}
    print(f"swats: switched to SGD at step {step} ({reason}), base lr {lr:.3e}, momentum {beta1}", flush=True)
    return optimizer, scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Whisper-family ASR (e.g. PhoWhisper) on the train audio, plus optional extra manifests")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", default="vinai/PhoWhisper-medium")
    parser.add_argument("--ids", type=Path, nargs="+", default=[Path("splits/train_fit.txt"), Path("splits/unseen_apps.txt")], help="Train samples to learn from (add splits/dev.txt only for the final model)")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="Extra .jsonl manifests ({audio, text} per line), e.g. TTS or dialect corpora")
    parser.add_argument("--extra-weight", type=float, default=1.0, help="Share of the extra clips seen per epoch (0.5 = a random half each epoch)")
    parser.add_argument("--eval-ids", type=Path, default=Path("splits/dev.txt"), help="Held-out samples scored after every epoch; the best epoch is kept ('none' = keep the last)")
    parser.add_argument("--folds", type=int, default=0, help="K-fold over --ids: train on K-1 folds, transcribe the held-out one into --oof-out")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--oof-out", type=Path, default=None, help="Transcript cache (transcribe.py format) for the held-out fold")
    parser.add_argument("--out", type=Path, default=Path("models/phowhisper-medium-ft"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1, help="Micro-batch = batch-size / grad-accum (less memory, same update)")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--optim", choices=["adamw", "adamw8bit"], default="adamw", help="adamw8bit (bitsandbytes) fits a 16 GB card")
    parser.add_argument("--sgd-from-epoch", type=int, default=0, help="Switch to SGD with momentum from this epoch (1-based) to the end; 0 = AdamW throughout")
    parser.add_argument("--sgd-lr", type=float, default=5e-3)
    parser.add_argument("--sgd-momentum", type=float, default=0.9)
    parser.add_argument("--swats", action="store_true", help="SWATS (Keskar & Socher 2017): switch Adam -> SGD once the projected SGD lr estimate settles")
    parser.add_argument("--swats-eps", type=float, default=1e-3, help="Switch when |EMA - gamma| < eps * EMA (relative; the paper's 1e-9 is absolute)")
    parser.add_argument("--swats-min-epoch", type=int, default=2, help="Earliest epoch (1-based) the switch may happen")
    parser.add_argument("--swats-force-epoch", type=int, default=0, help="Force the switch at the start of this epoch with the current estimate if not yet triggered; 0 = never")
    parser.add_argument("--spec-augment", action="store_true", help="SpecAugment time/feature masking during training")
    parser.add_argument("--mask-prob", type=float, default=0.05, help="SpecAugment mask_time_prob and mask_feature_prob")
    parser.add_argument("--mask-length", type=int, default=10, help="SpecAugment mask_time_length and mask_feature_length")
    parser.add_argument("--error-weight", type=float, default=1.0, help="Token weighting: loss weight of target tokens the model predicted wrong (teacher-forced argmax) for the same clip in the previous epoch; 1 = plain CE")
    parser.add_argument("--speed-perturb", type=float, nargs="*", default=[], help="Train-time speed factors drawn uniformly per clip, e.g. 0.9 1.0 1.1")
    parser.add_argument("--noise-prob", type=float, default=0.0, help="Share of train clips that get additive noise (half white, half babble from another train clip)")
    parser.add_argument("--noise-snr", type=float, nargs=2, default=[10.0, 30.0], help="SNR range in dB for --noise-prob")
    parser.add_argument("--freeze-encoder-layers", type=int, default=0, help="Freeze the conv stem and the first N encoder layers")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size % args.grad_accum:
        parser.error("--batch-size must be a multiple of --grad-accum")
    if args.swats and args.sgd_from_epoch:
        parser.error("--swats and --sgd-from-epoch are exclusive")
    if args.sgd_from_epoch and not 1 < args.sgd_from_epoch <= args.epochs:
        parser.error("--sgd-from-epoch must be in 2..--epochs")

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    processor = WhisperProcessor.from_pretrained(args.model)
    processor.tokenizer.set_prefix_tokens(language="vi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32)
    if args.spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob, model.config.mask_time_length = args.mask_prob, args.mask_length
        model.config.mask_feature_prob, model.config.mask_feature_length = args.mask_prob, args.mask_length
    if args.freeze_encoder_layers:
        enc = model.model.encoder
        for module in [enc.conv1, enc.conv2, enc.embed_positions, *enc.layers[: args.freeze_encoder_layers]]:
            module.requires_grad_(False)
    model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    start_token = model.config.decoder_start_token_id

    ids = list(dict.fromkeys(i for f in args.ids for i in read_ids(f)))
    held: List[str] = []
    if args.folds:
        ids, held = fold_split(ids, args.folds, args.fold, args.seed)
    base = clips(args.root, ids)
    extra = [c for m in args.extra for c in manifest_clips(m)]
    data = base + extra
    print(f"{len(base)} train clips from {len(ids)} samples + {len(extra)} extra clips" + (f"; fold {args.fold}/{args.folds} holds out {len(held)} samples" if args.folds else ""), flush=True)
    waves = [read_wav(p) for _, p, _ in base]  # extra clips are read from disk when drawn (large corpora would not fit in RAM)
    wave_of = lambda i: waves[i] if i < len(base) else read_wav(data[i][1])
    labels = [processor.tokenizer(text).input_ids for _, _, text in data]
    evals = clips(args.root, read_ids(args.eval_ids)) if str(args.eval_ids) != "none" else []
    eval_waves = [read_wav(p) for _, p, _ in evals]

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    per_epoch = len(base) + round(args.extra_weight * len(extra))
    steps = args.epochs * math.ceil(per_epoch / args.batch_size)
    sched = lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - s / steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, sched)
    beta1, beta2 = 0.9, 0.999
    swats = {"k": 0, "ema": 0.0, "switched": None, "log": []}  # ema of the projected SGD lr divided by the schedule factor
    micro = args.batch_size // args.grad_accum
    rng = random.Random(args.seed)
    aug_rng = np.random.default_rng(args.seed + 1)
    wrong_prev: dict = {}  # clip index -> bool tensor, target tokens predicted wrong in the previous epoch
    wrong_now: dict = {}
    history, best = [], None
    args.out.mkdir(parents=True, exist_ok=True)
    step, start = 0, time.monotonic()
    for epoch in range(args.epochs):
        if args.swats and not swats["switched"] and args.swats_force_epoch and epoch + 1 == args.swats_force_epoch and swats["k"]:
            optimizer, scheduler = swats_switch(params, optimizer, swats, beta1, beta2, step, sched, "forced")
        if args.sgd_from_epoch and epoch + 1 == args.sgd_from_epoch:
            # SGD with momentum for the remaining epochs: its own warmup, then a linear decay to zero.
            del optimizer, scheduler
            torch.cuda.empty_cache()
            optimizer = torch.optim.SGD(params, lr=args.sgd_lr, momentum=args.sgd_momentum)
            sgd_steps = steps - step
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - s / sgd_steps))
            print(f"epoch {epoch + 1}: switched to SGD lr {args.sgd_lr} momentum {args.sgd_momentum}", flush=True)
        order = list(range(len(base))) + rng.sample(range(len(base), len(data)), round(args.extra_weight * len(extra)))
        rng.shuffle(order)
        for b in range(0, len(order), args.batch_size):
            batch = order[b : b + args.batch_size]
            for m in range(0, len(batch), micro):
                part = batch[m : m + micro]
                part_waves = [augment(wave_of(i), waves, args, aug_rng) for i in part]
                feats = processor.feature_extractor(part_waves, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
                seqs = [labels[i][1:] if labels[i][0] == start_token else labels[i] for i in part]  # the model prepends decoder_start itself
                target = torch.full((len(seqs), max(len(s) for s in seqs)), -100, dtype=torch.long)
                for row, s in enumerate(seqs):
                    target[row, : len(s)] = torch.tensor(s)
                target = target.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_features=feats, labels=target)
                if args.error_weight == 1.0:
                    loss = out.loss
                else:
                    valid = target != -100
                    ce = torch.nn.functional.cross_entropy(out.logits.float().transpose(1, 2), target, ignore_index=-100, reduction="none")
                    weight = valid.float()
                    for row, i in enumerate(part):
                        if i in wrong_prev:
                            weight[row, : len(seqs[row])] += (args.error_weight - 1.0) * wrong_prev[i].to(device)
                    loss = (ce * weight).sum() / weight.sum()
                    wrong = (out.logits.argmax(-1) != target) & valid
                    for row, i in enumerate(part):
                        wrong_now[i] = wrong[row, : len(seqs[row])].float().cpu()
                (loss * len(part) / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            measure = args.swats and not swats["switched"] and step >= args.warmup
            if measure:
                before = [p.detach().clone() for p in params]
            optimizer.step()
            if measure:
                pp = pg = 0.0
                for p, old in zip(params, before):
                    d = p.detach() - old
                    pp += float((d * d).sum())
                    pg += float((d * p.grad).sum()) if p.grad is not None else 0.0
                del before, d
                if pg < 0:
                    gamma = pp / -pg / sched(step)  # schedule factor removed: estimate of the base SGD lr
                    swats["k"] += 1
                    swats["ema"] = beta2 * swats["ema"] + (1 - beta2) * gamma
                    corrected = swats["ema"] / (1 - beta2 ** swats["k"])
                    if step % 25 == 0:
                        swats["log"].append([step, gamma, corrected])
                        print(f"swats step {step}: gamma {gamma:.3e} ema {corrected:.3e}", flush=True)
                    if swats["k"] > 1 and epoch + 1 >= args.swats_min_epoch and abs(corrected - gamma) < args.swats_eps * corrected:
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        optimizer, scheduler = swats_switch(params, optimizer, swats, beta1, beta2, step, sched, "criterion")
                        continue
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == steps:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {loss.item():.4f} lr {scheduler.get_last_lr()[0]:.2e} {time.monotonic() - start:.0f}s", flush=True)

        row = {"epoch": epoch + 1, "optimizer": type(optimizer).__name__, "step": step, "seconds": round(time.monotonic() - start)}
        if args.swats and swats["k"]:
            row["swats_estimate"] = swats["ema"] / (1 - beta2 ** swats["k"])
        if args.error_weight != 1.0:
            wrong_prev, wrong_now = wrong_now, {}
            tokens = sum(len(w) for w in wrong_prev.values())
            row["train_token_error"] = round(sum(float(w.sum()) for w in wrong_prev.values()) / max(1, tokens), 4)
            print(f"epoch {epoch + 1}: teacher-forced token error {100 * row['train_token_error']:.2f}% (weights for next epoch)", flush=True)
        if evals:
            raw, norm, _ = evaluate(model, processor, evals, eval_waves, args.eval_batch_size, device)
            row.update(wer=round(raw, 4), wer_normalized=round(norm, 4))
            print(f"epoch {epoch + 1}: eval WER {100 * raw:.2f}%  normalized {100 * norm:.2f}%  ({len(evals)} clips)", flush=True)
        history.append(row)
        if not evals or best is None or row["wer_normalized"] < best["wer_normalized"]:
            best = row
            model.config.use_cache = True
            model.save_pretrained(args.out)
            processor.save_pretrained(args.out)
            model.config.use_cache = False
            print(f"saved epoch {epoch + 1} to {args.out}", flush=True)

    info = {**{k: str(v) for k, v in vars(args).items()}, "clips": len(base), "extra_clips": len(extra), "steps": steps, "history": history, "best": best}
    if args.swats:
        info["swats"] = {"switched": swats["switched"], "log": swats["log"]}
    (args.out / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    if held and args.oof_out:
        model = WhisperForConditionalGeneration.from_pretrained(args.out, dtype=torch.float32).to(device).eval()
        model.config.use_cache = True
        out_clips = clips(args.root, held)
        hyps = transcribe(model, processor, [read_wav(p) for _, p, _ in out_clips], args.eval_batch_size, device)
        args.oof_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.oof_out, "w", encoding="utf-8") as f:
            for (key, _, _), text in zip(out_clips, hyps):
                f.write(json.dumps({"audio": key, "text": text}, ensure_ascii=False) + "\n")
        refs = [text for _, _, text in out_clips]
        print(f"held-out fold: {len(out_clips)} clips, WER {100 * wer(refs, hyps)[0]:.2f}%  normalized {100 * wer(refs, hyps, canonical=True)[0]:.2f}% -> {args.oof_out}", flush=True)


if __name__ == "__main__":
    main()
