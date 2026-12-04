"""Weighted test-time augmentation for the ASR: cache every speed variant, tune the vote weights, apply them.

  cache  decode a split at several speeds with one checkpoint -> {"audio", "speed", "text"} rows (resumable)
  tune   search vote weights over the cached variants on a labelled split; reports a K-fold estimate
  apply  write a transcript cache (transcribe.py format) with given weights
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from lifemate.asr import build_asr, change_speed, edit_distance, normalize_text, read_wav
from lifemate.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, read_ids, user_audios


def load_variants(paths: List[Path]) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    """(variant names "<cache stem>@<speed>", {audio: {variant: text}}); speed 1.0 of the first cache comes first."""
    names: List[str] = []
    table: Dict[str, Dict[str, str]] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    name = f"{path.stem}@{row['speed']:g}"
                    if name not in names:
                        names.append(name)
                    table.setdefault(row["audio"], {})[name] = row["text"]
    first = f"{paths[0].stem}@1"
    if first in names:
        names.remove(first)
        names.insert(0, first)
    complete = {a: v for a, v in table.items() if all(n in v for n in names)}
    return names, complete


def cmd_cache(args: argparse.Namespace) -> None:
    samples = load_samples(args.root, args.split, read_ids(args.ids) if args.ids else None)
    audios = list(dict.fromkeys(a for s in samples for a in user_audios(s)))
    done = set()
    if args.out.is_file():
        with open(args.out, encoding="utf-8") as f:
            done = {(r["audio"], r["speed"]) for r in map(json.loads, filter(str.strip, f))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    asr = build_asr(str(args.model))
    with open(args.out, "a", encoding="utf-8") as f:
        for speed in args.speeds:
            todo = [a for a in audios if (a, speed) not in done]
            start = time.monotonic()
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i : i + args.batch_size]
                texts = asr.transcribe([change_speed(read_wav(audio_path(args.audio_root or args.root, args.split, a)), speed) for a in batch])
                for a, t in zip(batch, texts):
                    f.write(json.dumps({"audio": a, "speed": speed, "text": t}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"speed {speed}: {len(todo)} clips in {time.monotonic() - start:.0f}s", flush=True)


def tables(args: argparse.Namespace):
    names, variants = load_variants(args.cache)
    samples = load_samples(args.root, args.split, read_ids(args.ids) if args.ids else None)
    gold = gold_transcripts(samples)
    audios = [a for s in samples for a in user_audios(s) if a in variants]
    group = {a: s["id"] for s in samples for a in user_audios(s)}
    refs = [normalize_text(gold[a], canonical=True) for a in audios]
    words = [[normalize_text(variants[a][n], canonical=True) for n in names] for a in audios]
    errors = np.array([[edit_distance(r, h) for h in ws] for r, ws in zip(refs, words)], dtype=np.float64)  # clips x variants
    pair = np.array([[[edit_distance(h, o) for o in ws] for h in ws] for ws in words], dtype=np.float64)  # clips x V x V
    ref_words = np.array([len(r) for r in refs], dtype=np.float64)
    return names, audios, group, errors, pair, ref_words


def pick(pair: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.argmin(pair @ w, axis=1)  # argmin takes the first on ties, like lifemate.asr.consensus


def wer_of(choice: np.ndarray, errors: np.ndarray, ref_words: np.ndarray, rows: np.ndarray) -> float:
    return float(errors[rows, choice[rows]].sum() / ref_words[rows].sum())


def search(pair: np.ndarray, errors: np.ndarray, ref_words: np.ndarray, rows: np.ndarray, trials: int, seed: int, allowed: np.ndarray) -> np.ndarray:
    """Optuna TPE over voter weights in [0, 1] (0 = variant dropped); falls back to random search without optuna."""
    V = pair.shape[1]

    def score(w: np.ndarray) -> float:
        return wer_of(pick(pair, w), errors, ref_words, rows) if w.sum() > 0 else 1.0

    start = allowed.astype(np.float64)
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.enqueue_trial({f"w{j}": float(start[j]) for j in range(V) if allowed[j]})
        study.optimize(lambda t: score(np.array([t.suggest_float(f"w{j}", 0.0, 1.0) if allowed[j] else 0.0 for j in range(V)])), n_trials=trials)
        return np.array([study.best_params.get(f"w{j}", 0.0) for j in range(V)])
    except ImportError:
        rng = np.random.default_rng(seed)
        best, best_w = score(start), start
        for _ in range(trials):
            w = rng.random(V) * allowed
            s = score(w)
            if s < best:
                best, best_w = s, w
        return best_w


def cmd_tune(args: argparse.Namespace) -> None:
    names, audios, group, errors, pair, ref_words = tables(args)
    all_rows = np.arange(len(audios))
    print(f"{len(audios)} clips, {len(names)} variants")
    for j, n in enumerate(names):
        print(f"  {n:<40} WER {100 * errors[:, j].sum() / ref_words.sum():.2f}%")
    allowed = np.array([any(n.startswith(p) for p in args.only) if args.only else True for n in names])
    base = np.array([1.0 if (n.split("@")[0] == names[0].split("@")[0] and float(n.split("@")[1]) in args.baseline_speeds) else 0.0 for n in names])
    print(f"oracle (best variant per clip): {100 * errors.min(axis=1).sum() / ref_words.sum():.2f}%")
    print(f"single {names[0]}: {100 * wer_of(np.zeros(len(audios), dtype=int), errors, ref_words, all_rows):.2f}%")
    print(f"plain vote {[n for n, b in zip(names, base) if b]}: {100 * wer_of(pick(pair, base), errors, ref_words, all_rows):.2f}%")
    print(f"plain vote over all allowed variants: {100 * wer_of(pick(pair, allowed.astype(float)), errors, ref_words, all_rows):.2f}%")

    # K-fold by sample: tune on K-1 folds, score the held-out fold, so the reported WER is not tuned on itself.
    ids = sorted(set(group[a] for a in audios))
    random.Random(args.seed).shuffle(ids)
    fold_of = {i: k % args.folds for k, i in enumerate(ids)}
    clip_fold = np.array([fold_of[group[a]] for a in audios])
    held_choice = np.zeros(len(audios), dtype=int)
    for k in range(args.folds):
        w = search(pair, errors, ref_words, np.where(clip_fold != k)[0], args.trials, args.seed + k, allowed)
        rows = np.where(clip_fold == k)[0]
        held_choice[rows] = pick(pair, w)[rows]
    cv = wer_of(held_choice, errors, ref_words, all_rows)
    w = search(pair, errors, ref_words, all_rows, args.trials, args.seed, allowed)
    full = wer_of(pick(pair, w), errors, ref_words, all_rows)
    print(f"weighted vote: {args.folds}-fold held-out {100 * cv:.2f}%  |  tuned on all clips {100 * full:.2f}% (optimistic)")
    weights = {n: round(float(x), 4) for n, x in zip(names, w)}
    print(json.dumps(weights, indent=1))
    if args.out:
        args.out.write_text(json.dumps({"variants": names, "weights": weights, "cv_wer": cv, "tuned_wer": full}, indent=1, ensure_ascii=False), encoding="utf-8")
        held = {a: names[c] for a, c in zip(audios, held_choice)}
        Path(str(args.out) + ".heldout.jsonl").write_text("".join(json.dumps({"audio": a, "variant": v}, ensure_ascii=False) + "\n" for a, v in held.items()), encoding="utf-8")


def cmd_apply(args: argparse.Namespace) -> None:
    names, variants = load_variants(args.cache)
    weights = json.loads(args.weights.read_text(encoding="utf-8"))["weights"]
    w = [weights.get(n, 0.0) for n in names]
    from lifemate.asr import consensus

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for a, v in variants.items():
            f.write(json.dumps({"audio": a, "text": consensus([v[n] for n in names], w)}, ensure_ascii=False) + "\n")
    print(f"{len(variants)} clips -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("cache", "tune", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        p.add_argument("--split", default="train")
        p.add_argument("--ids", type=Path, default=None)
        if name == "cache":
            p.add_argument("--model", type=Path, required=True)
            p.add_argument("--speeds", type=float, nargs="+", default=[1.0, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15])
            p.add_argument("--batch-size", type=int, default=32)
            p.add_argument("--audio-root", type=Path, default=None, help="Read the wavs from here instead of --root (e.g. enhanced audio from enhance_audio.py)")
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--cache", type=Path, nargs="+", required=True, help="Variant caches from `cache`, one per checkpoint")
        if name == "tune":
            p.add_argument("--trials", type=int, default=600)
            p.add_argument("--folds", type=int, default=2)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--only", nargs="*", default=[], help="Only variants whose name starts with one of these")
            p.add_argument("--baseline-speeds", type=float, nargs="+", default=[1.0, 0.9, 0.95, 1.05, 1.1])
            p.add_argument("--out", type=Path, default=None)
        if name == "apply":
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"cache": cmd_cache, "tune": cmd_tune, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
