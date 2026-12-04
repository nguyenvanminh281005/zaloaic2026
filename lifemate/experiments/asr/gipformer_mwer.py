"""MWER fine-tuning of one Gipformer fold (N-best minimum word error rate + a small RNN-T CE term), pure torch.

Per utterance: modified beam search (eval mode, beam 4) -> N-best; full-lattice log P(hyp | x) of each hypothesis and
of the reference (train mode, differentiable, gipformer.features.rnnt_log_prob_batch); loss =
    sum_i  stopgrad(P(i) * (E_i - E_mean)) * log P(hyp_i | x)   (= d expected errors, P = softmax over the N-best)
  + ce * (-log P(ref | x) / len(ref tokens))
E_i = word errors against the reference read the way people say it: numbers as counted words ("50 nghìn" -> "năm
mươi nghìn"), digit strings with a leading 0 or >= 5 digits read digit by digit. The fold models were trained on labels
that read every number digit by digit ("NĂM KHÔNG NGHÌN"), which is why Gipformer is weak on numbers; the CE term uses
the corrected reference too.

Each fold trains only on its own train split (splits/gipformer_folds.json, same split as the original 5-fold run), so
its valid split stays out-of-fold; the best epoch (valid WER, canonical) is saved as <out>/fold_k/best.pt in the
original checkpoint format (+ bpe.model), epoch 0 = the starting model.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
import unicodedata
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from lifemate.asr.gipformer import Gipformer
from lifemate.asr.gipformer.beam import modified_beam_search
from lifemate.asr.gipformer.features import kaldi_fbank, rnnt_log_prob_batch
from lifemate.asr import edit_distance, number_words, read_wav
from lifemate.asr.blend import tokens
from lifemate.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples

DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()


def spoken(text: str) -> str:
    """Reference as spoken words (lowercase, no punctuation); see module docstring for the number rule."""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"(\d+(?:[.,]\d{3})*)\s*%", r"\1 phần trăm", text)
    # amounts written with thousand separators are always counted ("1.500.000" -> "một triệu năm trăm nghìn")
    text = re.sub(r"\d{1,3}(?:[.,]\d{3})+\b", lambda m: " " + " ".join(number_words(int(re.sub(r"[.,]", "", m.group())))) + " ", text)

    def num(m):
        s = m.group()
        words = [DIGITS[int(d)] for d in s] if (len(s) > 1 and s[0] == "0") or len(s) >= 5 else number_words(int(s))
        return " " + " ".join(words) + " "
    text = re.sub(r"\d+", num, text)
    return " ".join(re.findall(r"[^\W\d_]+", text))


def words(text: str):
    return [t for t, _, _ in tokens(text)]


def valid_wer(gip, rows, refs, batch=16):
    """Greedy decode -> (canonical WER %, WER % on clips whose label has a digit, {audio: hyp})."""
    gip.model.eval()
    e = n = en = nn = 0
    hyps = {}
    order = sorted(rows, key=lambda r: r["n"])
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        for r, h in zip(part, gip.transcribe([r["wave"] for r in part])):
            ref = words(refs[r["audio"]])
            d = edit_distance(ref, words(h))
            e += d; n += len(ref); hyps[r["audio"]] = h
            if re.search(r"\d", refs[r["audio"]]):
                en += d; nn += len(ref)
    return 100 * e / max(n, 1), 100 * en / max(nn, 1), hyps


def augment_wave(wave: torch.Tensor) -> torch.Tensor:
    """Waveform augmentation of the original fold training (asr_gipformer_kfold_full/finetune.py): speed 0.9/1/1.1,
    gain +-6 dB, white noise at SNR 15-30 dB half the time, up to 0.2 s of silence on each side."""
    import torchaudio
    speed = random.choice([0.9, 1.0, 1.1])
    if speed != 1:
        wave = torchaudio.functional.resample(wave, int(16000 * speed), 16000)
    wave = wave * (10 ** (random.uniform(-6, 6) / 20))
    if random.random() < 0.5:
        noise = torch.randn_like(wave)
        wave = wave + noise * wave.square().mean().sqrt() / (noise.square().mean().sqrt().clamp_min(1e-8) * 10 ** (random.uniform(15, 30) / 20))
    lim = int(16000 * 0.2)
    return torch.nn.functional.pad(wave, (random.randint(0, lim), random.randint(0, lim)))


def specaugment(x: torch.Tensor) -> torch.Tensor:
    """SpecAugment of the original fold training, in place on (frames, bins) log-mel: p 0.8, 2 freq masks <= 15 bins,
    1-4 time masks <= 5% of the frames, masked values set to 0."""
    if random.random() >= 0.8:
        return x
    for _ in range(2):
        w = random.randint(0, min(15, x.shape[1])); st = random.randint(0, x.shape[1] - w); x[:, st:st + w] = 0
    for _ in range(random.randint(1, 4)):
        w = random.randint(0, max(1, int(x.shape[0] * 0.05))); st = random.randint(0, x.shape[0] - w); x[st:st + w] = 0
    return x


def seq_log_probs(model, enc_p, seqs, blank):
    """enc_p (T, J) projected encoder output of one utterance, seqs = list of token-id lists -> (N,) log P, differentiable."""
    dev = enc_p.device
    U = max(1, max(map(len, seqs)))
    ys = torch.zeros(len(seqs), U, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        if s:
            ys[i, :len(s)] = torch.tensor(s, device=dev)
    dec = model.decoder(torch.cat([torch.full((len(seqs), 1), blank, device=dev), ys], 1), need_pad=True)
    dec_p = model.joiner.decoder_proj(dec)  # (N, U+1, J)

    def lattice(e, d, y):  # (T, J), (U+1, J), (U,) -> blank (T, U+1), emit (T, U); recomputed in backward
        lp = torch.log_softmax(model.joiner(e[:, None, :], d[None, :, :], project_input=False).float(), -1)
        return lp[..., blank], lp[:, :-1].gather(-1, y[None, :, None].expand(lp.size(0), -1, 1))[..., 0]
    out = [checkpoint(lattice, enc_p, dec_p[i], ys[i], use_reentrant=False) for i in range(len(seqs))]
    lb = torch.stack([o[0] for o in out]); le = torch.stack([o[1] for o in out])
    return rnnt_log_prob_batch(lb, le, torch.tensor([len(s) for s in seqs], device=dev))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--weights", type=Path, default=None, help="dir with fold_k/{best.pt,bpe.model} (the CE models)")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--init", type=Path, default=None, help="start from this checkpoint instead of <weights>/fold_k/best.pt "
                   "(e.g. models/gipformer_base/best.pt = the pretrained model; bpe.model next to it)")
    p.add_argument("--folds-json", type=Path, default=Path("splits/gipformer_folds.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--batch", type=int, default=8); p.add_argument("--accum", type=int, default=4)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--ce", type=float, default=0.1, help="weight of the reference RNN-T loss (per token)")
    p.add_argument("--evals-per-epoch", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="smoke test: only this many train / valid clips")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extra", type=Path, nargs="*", default=[], help="extra {audio, text} manifests (audio relative to the manifest dir)")
    p.add_argument("--extra-weight", type=float, default=0.25, help="share of the extra clips drawn (fresh) each epoch")
    p.add_argument("--augment", action="store_true", help="the original fold training's augmentation (wave + SpecAugment)")
    p.add_argument("--mode", choices=["mwer", "ce"], default="mwer", help="ce: reference RNN-T loss only (no beam search)")
    a = p.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    src = a.init or a.weights / f"fold_{a.fold}" / "best.pt"
    out = a.out / f"fold_{a.fold}"; out.mkdir(parents=True, exist_ok=True)
    gip = Gipformer.load(src)
    model, sp = gip.model, gip.sp
    blank, unk = model.decoder.blank_id, sp.unk_id()
    meta = torch.load(src, map_location="cpu", weights_only=False)
    meta.pop("model")

    split = json.loads(a.folds_json.read_text())[str(a.fold)]
    refs = gold_transcripts(load_samples(a.root, "train"))

    def load(names):
        names = names[:a.limit] if a.limit else names
        rows = []
        for x in names:
            w = torch.from_numpy(read_wav(audio_path(a.root, "train", x)))
            ids = sp.encode(spoken(refs[x]).upper())
            rows.append({"audio": x, "wave": w, "n": w.numel(), "ref_ids": ids if unk not in ids else None})
        return rows
    t0 = time.time()
    train, valid = load(split["train"]), load(split["valid"])
    extra = []
    for m in a.extra:
        for line in open(m, encoding="utf-8"):
            r = json.loads(line)
            x = str((m.parent / r["audio"]).resolve()); refs[x] = r["text"]
            ids = sp.encode(spoken(r["text"]).upper())
            if unk not in ids and ids:
                extra.append({"audio": x, "path": x, "ref_ids": ids})
    if a.limit:
        extra = extra[:a.limit]
    base_train = train
    n_extra = round(a.extra_weight * len(extra))
    print(json.dumps({"fold": a.fold, "train": len(train), "valid": len(valid), "ref_with_unk": sum(r["ref_ids"] is None for r in train),
                      "extra": len(extra), "extra_per_epoch": n_extra, "load_s": round(time.time() - t0)}), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    log = open(out / "metrics.jsonl", "a", encoding="utf-8")

    def evaluate(tag):
        wer, wer_num, hyps = valid_wer(gip, valid, refs)
        rec = {"fold": a.fold, "at": tag, "valid_wer": round(wer, 3), "valid_wer_num": round(wer_num, 3)}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        return wer, hyps

    best, _ = evaluate("epoch 0")
    torch.save({"model": model.state_dict(), **meta, "mwer": {**vars(a), "valid_wer": best, "at": "epoch 0"}}, out / "best.pt")
    shutil.copy(src.parent / "bpe.model", out / "bpe.model")
    steps_per_epoch = (len(base_train) + n_extra + a.batch - 1) // a.batch
    eval_at = {round(steps_per_epoch * k / a.evals_per_epoch) for k in range(1, a.evals_per_epoch + 1)}
    for epoch in range(1, a.epochs + 1):
        train = base_train + random.sample(extra, n_extra)
        random.shuffle(train)
        stats = {"loss": 0.0, "exp_err": 0.0, "n": 0}
        opt.zero_grad(set_to_none=True)
        for bi in range(steps_per_epoch):
            rows = train[bi * a.batch:(bi + 1) * a.batch]
            waves = [r["wave"] if "wave" in r else torch.from_numpy(read_wav(r["path"])) for r in rows]
            if a.augment:
                waves = [augment_wave(w) for w in waves]
            if a.mode == "mwer":
                model.eval()
                enc, lens = gip.encode(waves)
                with torch.autocast("cuda", dtype=gip.amp):
                    nbest = modified_beam_search(model, enc, lens, a.beam, unk)
                del enc
            else:
                nbest = [[] for _ in rows]
            model.train()
            xs = [kaldi_fbank(w.to(gip.device)) for w in waves]
            if a.augment:
                xs = [specaugment(v) for v in xs]
            x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=-23.0259)
            with torch.autocast("cuda", dtype=gip.amp):
                enc, elens = model.forward_encoder(x, torch.tensor([len(v) for v in xs], device=gip.device))
            loss = 0.0
            for b, r in enumerate(rows):
                hyps = [ys for ys, _ in nbest[b]]
                seqs = hyps + ([r["ref_ids"]] if r["ref_ids"] is not None and (a.ce > 0 or not hyps) else [])
                if not seqs:
                    continue
                if not hyps:  # ce mode
                    lps = seq_log_probs(model, model.joiner.encoder_proj(enc[b, :elens[b]].float()), seqs, blank)
                    loss = loss - lps[0] / max(1, len(seqs[0])) / len(rows)
                    stats["n"] += 1
                    continue
                enc_p = model.joiner.encoder_proj(enc[b, :elens[b]].float())
                lps = seq_log_probs(model, enc_p, seqs, blank)
                ref_w = words(spoken(refs[r["audio"]]))
                errs = torch.tensor([edit_distance(ref_w, words(sp.decode(h))) for h in hyps], dtype=torch.float64, device=lps.device)
                post = torch.softmax(lps[:len(hyps)].detach(), 0)
                expected = (post * errs).sum()
                lb = (post * (errs - expected) * lps[:len(hyps)]).sum()
                if len(seqs) > len(hyps):
                    lb = lb - a.ce * lps[-1] / max(1, len(seqs[-1]))
                loss = loss + lb / len(rows)
                stats["exp_err"] += float(expected); stats["n"] += 1
            if not torch.is_tensor(loss):
                continue
            (loss / a.accum).backward()
            stats["loss"] += float(loss)
            if (bi + 1) % a.accum == 0 or bi + 1 == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            if (bi + 1) % 50 == 0:
                print(f"epoch {epoch} batch {bi + 1}/{steps_per_epoch} loss {stats['loss'] / (bi + 1):.4f} "
                      f"exp_err {stats["exp_err"] / max(1, stats["n"]):.3f} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
            if (bi + 1) in eval_at:
                tag = f"epoch {epoch - 1 + (bi + 1) / steps_per_epoch:.2f}"
                wer, _ = evaluate(tag)
                if wer < best:
                    best = wer
                    torch.save({"model": model.state_dict(), **meta, "mwer": {**vars(a), "valid_wer": wer, "at": tag}}, out / "best.pt")
                    print(f"  saved best ({tag})", flush=True)
    (out / "done.json").write_text(json.dumps({"best_valid_wer": best}, default=str))
    print("done", best, flush=True)


if __name__ == "__main__":
    main()
