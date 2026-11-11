"""k-fold fine-tuning of PhoWhisper-medium: an ASR transcript with realistic errors for every train clip.

The ASR we ship has heard every train clip, so it copies the gold text back (dev WER 0.5% when dev is in its training data). To teach the LLM to read
transcripts with errors it needs transcripts of clips the ASR has NOT heard. Split the samples in k folds; for each fold train an ASR on the other
k-1 folds and transcribe the held-out fold. Together the k transcriptions cover every sample, each by a model that never heard it.

Driven by asr_kfold.sh (GPU assignment, the transcription with lifemate.py asr, cleanup); the three steps it calls:

    python3 sft/asr_kfold.py plan  --out outputs/asr_kfold --k 3          folds.json + foldN_heldout.txt / foldN_train.txt (CPU, a second)
    python3 sft/asr_kfold.py train --out outputs/asr_kfold --fold 0       fine-tune on the other folds (GPU); weights in foldN/phowhisper-medium-ft
    python3 sft/asr_kfold.py merge --out outputs/asr_kfold                asr_foldN.json -> asr_train_kfold.json + asr_kfold_report.txt (CPU)

Samples are split as a whole (the final request and every history clip of a sample stay together), shuffled within each split (train_fit,
unseen_apps, dev) so every fold has the same mix. The recipe is the one that reproduced the friend's dev WER on Kaggle: 3 epochs, lr 1e-5, effective
batch 16, AdamW, fp16 autocast, the last epoch kept. The transcription uses the production decoding (lifemate.py asr: fp16, greedy, language vi, 200 tokens).

asr_train_kfold.json has the layout of inputs/asr_dev.json ({"meta": ..., "text": {"train_0001#final": ..., "train_0001#h1": ...}}), so
`lifemate.py llm --mode asr --asr` and the SFT data builder read it as they read any ASR file. It holds competition transcripts: keep it on the
server and the laptop, do not share it.
"""
import argparse
import json
import os
import random
import sys
import time
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RUN))

MODEL = "phowhisper-medium"


def read_ids(path):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]


def sample_of(clip_id):
    return clip_id.split("#")[0]


def load_plan(out):
    return json.load(open(Path(out) / "folds.json", encoding="utf-8"))


def clip_ids_and_refs(data):
    """Every user clip of every train sample: id -> reference text ('' when the sample has none), turn."""
    import lifemate as L
    refs = {}
    for r in L.load_rows(str(data)):
        refs[f"{r['id']}#final"] = (r.get("audio_text", ""), "final")
        for i, h in enumerate(r["history"]):
            if h["role"] == "user":
                refs[f"{r['id']}#h{i}"] = (h.get("audio_text", ""), "history")
    return refs


# ------------------------------------------------------------------ plan
def cmd_plan(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits_dir = Path(a.splits_dir)
    seen, folds, n = set(), [[] for _ in range(a.k)], 0
    rng = random.Random(a.seed)
    by_split = {}
    for split in a.splits:
        ids = sorted(read_ids(splits_dir / f"{split}.txt"))
        dup = seen & set(ids)
        if dup:
            sys.exit(f"{split}: {len(dup)} ids already in another split, e.g. {sorted(dup)[:3]}")
        seen |= set(ids)
        rng.shuffle(ids)
        for sid in ids:  # round-robin on a running counter: every fold gets the same share of every split
            folds[n % a.k].append(sid)
            n += 1
        by_split[split] = set(ids)
    plan = {"k": a.k, "seed": a.seed, "splits": a.splits, "heldout": [sorted(f) for f in folds]}
    path = out / "folds.json"
    if path.exists():
        old = json.load(open(path, encoding="utf-8"))
        if old != plan and not a.force:
            sys.exit(f"{path} already exists with another plan (k, seed, splits or ids); fold models trained on it would not match. "
                     f"Use another --out, or --force to replace it (then delete the foldN directories and asr_foldN.json).")
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    refs = clip_ids_and_refs(a.data)
    everyone = set(chain(*folds))
    print(f"{len(everyone)} samples from {', '.join(a.splits)} in {a.k} folds (seed {a.seed}) -> {path}")
    for i, held in enumerate(folds):
        (out / f"fold{i}_heldout.txt").write_text("\n".join(sorted(held)) + "\n", encoding="utf-8")
        (out / f"fold{i}_train.txt").write_text("\n".join(sorted(everyone - set(held))) + "\n", encoding="utf-8")
        held_set = set(held)
        n_held = sum(1 for c, (t, _) in refs.items() if sample_of(c) in held_set and t.strip())
        n_train = sum(1 for c, (t, _) in refs.items() if sample_of(c) in everyone - held_set and t.strip())
        mix = ", ".join(f"{s} {len(held_set & by_split[s])}" for s in a.splits)
        print(f"  fold {i}: held out {len(held):4d} samples ({n_held} clips with text; {mix}) | trains on {len(everyone) - len(held)} samples ({n_train} clips)")


# ------------------------------------------------------------------ train
def cmd_train(a):
    out = Path(a.out)
    plan = load_plan(out)
    if not 0 <= a.fold < plan["k"]:
        sys.exit(f"--fold must be 0..{plan['k'] - 1}")
    from asr_finetune import MODELS, WhisperTrainer, fit, load_clips, read_wav

    held = set(plan["heldout"][a.fold])
    everyone = set(chain(*plan["heldout"]))
    clips = load_clips(Path(a.data), Path(a.splits_dir))
    train = [c for c in clips if sample_of(c["id"]) in everyone - held]
    heldout = [c for c in clips if sample_of(c["id"]) in held]
    check = random.Random(a.seed).sample(heldout, max(1, min(a.eval_clips, len(heldout))))  # a quick held-out WER after each epoch; the full fold is transcribed by lifemate.py asr
    fold_dir = out / f"fold{a.fold}"
    print(f"fold {a.fold}/{plan['k']}: {len(train)} train clips, {len(heldout)} held-out clips ({len(check)} of them measured after each epoch)", flush=True)
    if a.dry:
        return
    if (fold_dir / "done.json").exists() and not a.force:
        print(f"{fold_dir / 'done.json'} exists: this fold is trained already (--force to redo)")
        return
    fold_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import numpy as np
    import torch

    seed = a.seed + a.fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"torch {torch.__version__} | {gpus or 'cpu'}", flush=True)
    if not gpus:
        sys.exit("no GPU visible (CUDA_VISIBLE_DEVICES?)")
    t0 = time.monotonic()
    todo = [c for c in train + check if "wave" not in c]
    print(f"fold {a.fold}: reading {len(todo)} wav files ...", flush=True)
    for n, c in enumerate(todo, 1):
        c["wave"] = read_wav(c["path"])
        if n % 500 == 0:
            print(f"fold {a.fold}: read {n}/{len(todo)} wav files ({time.monotonic() - t0:.0f}s)", flush=True)
    print(f"fold {a.fold}: wav files read in {time.monotonic() - t0:.0f}s", flush=True)
    spec = dict(MODELS[MODEL])
    spec["id"] = os.environ.get("ASR_BASE") or spec["id"]
    spec["epochs"] = a.epochs or spec["epochs"]
    spec["lr"] = a.lr or spec["lr"]
    print(f"fold {a.fold}: loading {spec['id']} (the local cache, else the Hub: ~3 GB) ...", flush=True)
    t0 = time.monotonic()
    trainer = WhisperTrainer(spec["id"])
    print(f"fold {a.fold}: model loaded in {time.monotonic() - t0:.0f}s; now the base WER on {len(check)} held-out clips, then {spec['epochs']} epochs", flush=True)
    report = {"name": MODEL, "fold": a.fold, "k": plan["k"], "gpus": gpus, "torch": torch.__version__, "seed": seed, "train_samples": len(everyone - held),
              "heldout_samples": len(held), "check_clips": len(check), "check_is_heldout": True, "save": "last"}
    fit(MODEL, trainer, spec, train, check, fold_dir, report, "last")
    (fold_dir / "done.json").write_text(json.dumps({"fold": a.fold, "epochs": report["epochs"], "base": report["base"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"fold {a.fold} done: weights in {fold_dir / (MODEL + '-ft')}", flush=True)


# ------------------------------------------------------------------ merge
def cmd_merge(a):
    import lifemate as L

    out = Path(a.out)
    plan = load_plan(out)
    refs = clip_ids_and_refs(a.data)
    text, per_fold, lines, alts = {}, [], [], {}
    for i, held in enumerate(plan["heldout"]):
        path = out / f"asr_fold{i}.json"
        if not path.exists():
            sys.exit(f"{path} is missing: fold {i} is not transcribed yet (asr_kfold.sh does it)")
        d = json.load(open(path, encoding="utf-8"))
        got = d["text"]
        held_set = set(held)
        wrong_owner = [k for k in got if sample_of(k) not in held_set]
        if wrong_owner:
            sys.exit(f"{path}: {len(wrong_owner)} clips of samples that are not in fold {i}'s held-out set, e.g. {wrong_owner[:3]}")
        text.update(got)
        alts.update(d.get("alts") or {})
        per_fold.append((i, d.get("meta", {}).get("model"), got))
    expected = {c for c in refs if sample_of(c) in set(chain(*plan["heldout"]))}
    missing = sorted(expected - set(text))
    if missing:
        sys.exit(f"{len(missing)} clips have no transcript, e.g. {missing[:5]}")
    empty = sum(1 for c in expected if not text[c].strip())

    def wer(keys):
        keys = [k for k in keys if refs[k][0].strip()]
        return 100 * L._wer([refs[k][0] for k in keys], [text[k] for k in keys]), len(keys)

    final = sorted(k for k in expected if refs[k][1] == "final")
    hist = sorted(k for k in expected if refs[k][1] == "history")
    lines.append(f"k={plan['k']} folds over {', '.join(plan['splits'])}: {len({sample_of(k) for k in expected})} samples, {len(expected)} clips, {empty} empty transcripts")
    w_f, n_f = wer(final)
    w_h, n_h = wer(hist)
    w_a, n_a = wer(final + hist)
    lines.append(f"WER of the held-out transcripts (lifemate.py's measure, as the 9.71% of the Kaggle holdout run): final request {w_f:.2f}% ({n_f} clips), history {w_h:.2f}% ({n_h}), all {w_a:.2f}%")
    for i, model, got in per_fold:
        ks = sorted(k for k in got if k in refs and refs[k][1] == "final")
        wf, _ = wer(ks)
        lines.append(f"  fold {i}: final {wf:.2f}% on {len(ks)} clips | model {model}")
    if a.reference and os.path.exists(a.reference):
        dev = set(read_ids(a.dev_ids))
        d = json.load(open(a.reference, encoding="utf-8"))["text"]
        keys = [k for k in refs if sample_of(k) in dev and k in d and refs[k][1] == "final" and refs[k][0].strip()]
        wd = 100 * L._wer([refs[k][0] for k in keys], [d[k] for k in keys])
        lines.append(f"for comparison, dev with the held-out ASR of the Kaggle run ({a.reference}): final {wd:.2f}% on {len(keys)} clips")
    exact = sum(1 for k in final if L._norm_words(refs[k][0]) == L._norm_words(text[k]))
    lines.append(f"final requests transcribed exactly (after lowercasing, punctuation removed): {exact} of {len(final)} ({100 * exact / max(len(final), 1):.1f}%); "
                 f"the rest carry at least one error, which is what the LLM should learn to read")
    lines.append("")
    lines.append("examples of final requests that differ (said / heard):")
    rng = random.Random(0)
    differ = [k for k in final if refs[k][0].strip() and L._norm_words(refs[k][0]) != L._norm_words(text[k])]
    for k in rng.sample(differ, min(a.examples, len(differ))):
        lines.append(f"  {k}\n    said : {refs[k][0]}\n    heard: {text[k]}")
    meta = {"model": "k-fold " + MODEL, "k": plan["k"], "seed": plan["seed"], "splits": plan["splits"], "clips": len(text), "wer_final_raw": round(w_f / 100, 4),
            "wer_history_raw": round(w_h / 100, 4), "note": "every transcript comes from an ASR trained without the sample's fold; folds in folds.json"}
    (out / "asr_train_kfold.json").write_text(json.dumps({"meta": meta, "text": dict(sorted(text.items())), **({"alts": dict(sorted(alts.items()))} if alts else {})}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "asr_kfold_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out / 'asr_train_kfold.json'} ({len(text)} clips), {out / 'asr_kfold_report.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--out", default=str(RUN / "outputs" / "asr_kfold"))
        s.add_argument("--data", default=str(RUN / "data"), help="folder that holds train/train.jsonl and the audio")
        s.add_argument("--splits-dir", default=str(RUN / "inputs" / "splits"), help="train_fit.txt, unseen_apps.txt, dev.txt")
        s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("plan", help="write the folds")
    common(s)
    s.add_argument("--k", type=int, default=3)
    s.add_argument("--splits", nargs="+", default=["train_fit", "unseen_apps", "dev"], choices=["train_fit", "unseen_apps", "dev"])
    s.add_argument("--force", action="store_true", help="replace an existing, different folds.json")
    s = sub.add_parser("train", help="fine-tune on every fold but one")
    common(s)
    s.add_argument("--fold", type=int, required=True)
    s.add_argument("--epochs", type=int, default=None)
    s.add_argument("--lr", type=float, default=None)
    s.add_argument("--eval-clips", type=int, default=150, help="held-out clips measured after each epoch (a quick check, at least 1)")
    s.add_argument("--dry", action="store_true", help="count the clips and stop (no audio, no model)")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("merge", help="gather asr_foldN.json")
    common(s)
    s.add_argument("--reference", default=str(RUN / "inputs" / "asr_dev_medium_holdout.json"), help="an ASR file of dev (held out) to print its WER beside the folds'")
    s.add_argument("--dev-ids", default=str(RUN / "inputs" / "splits" / "dev.txt"))
    s.add_argument("--examples", type=int, default=12)
    a = ap.parse_args()
    {"plan": cmd_plan, "train": cmd_train, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
