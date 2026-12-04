"""Optuna search over soup mixing weights (in parameter space) on a labelled split, keeping checkpoints in RAM.

Also evaluates structured uniform/anchored soups first, saves the best soup checkpoint(s) and their dev transcript caches,
and reports 2-fold held-out WER across the evaluated weight candidates to check for overfitting.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from lifemate.asr import SAMPLE_RATE, edit_distance, normalize_text, read_wav
from lifemate.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, read_ids, user_audios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--ids", type=Path, default=Path("splits/dev.txt"))
    parser.add_argument("--names", nargs="+", required=True, help="Short names for each checkpoint (e.g. G1 F2 D M1)")
    parser.add_argument("--models", type=Path, nargs="+", required=True, help="Checkpoint directories")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/asr_tta/optuna_soup"))
    parser.add_argument("--soup-dir", type=Path, default=Path("models/asr_soup"))
    parser.add_argument("--best-out", type=Path, default=Path("models/asr_soup/G1F2DM1_optuna"))
    args = parser.parse_args()
    assert len(args.names) == len(args.models), "--names and --models must have the same length"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.soup_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dev samples and pre-extract Whisper features per batch
    t0 = time.monotonic()
    samples = load_samples(args.root, "train", read_ids(args.ids))
    gold = gold_transcripts(samples)
    audios = list(dict.fromkeys(a for s in samples for a in user_audios(s)))
    group = {a: s["id"] for s in samples for a in user_audios(s)}
    refs_norm = [normalize_text(gold[a], canonical=True) for a in audios]
    refs_raw = [normalize_text(gold[a], canonical=False) for a in audios]
    ref_words_norm = np.array([len(r) for r in refs_norm], dtype=np.float64)
    ref_words_raw = np.array([len(r) for r in refs_raw], dtype=np.float64)

    processor = WhisperProcessor.from_pretrained(str(args.models[0]))
    batches = []
    for i in range(0, len(audios), args.batch_size):
        batch_audios = audios[i : i + args.batch_size]
        waves = [read_wav(audio_path(args.root, "train", a)) for a in batch_audios]
        feats = processor.feature_extractor(waves, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        batches.append((feats.input_features.to(torch.float16), feats.attention_mask))
    print(f"Pre-extracted {len(audios)} dev clips ({len(batches)} batches) in {time.monotonic() - t0:.1f}s", flush=True)

    # 2. Load checkpoints into CPU RAM in float16 (fast blending, ~1.5 GB each)
    t1 = time.monotonic()
    states_fp16: List[Dict[str, torch.Tensor]] = []
    for name, path in zip(args.names, args.models):
        st = load_file(str(path / "model.safetensors"))
        states_fp16.append({k: v.to(torch.float16) for k, v in st.items()})
        del st
        print(f"Loaded {name} from {path}", flush=True)
    print(f"Loaded {len(states_fp16)} checkpoints in {time.monotonic() - t1:.1f}s", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperForConditionalGeneration.from_pretrained(str(args.models[0]), dtype=torch.float16).to(device).eval()
    keys = list(states_fp16[0].keys())

    history = []

    def eval_weights(raw_w: List[float], tag: str = "") -> float:
        s = sum(raw_w)
        if s <= 1e-8:
            return 1.0
        w = [x / s for x in raw_w]
        ts = time.monotonic()
        sd = model.state_dict()
        with torch.no_grad():
            for k in keys:
                if k in sd:
                    acc = torch.zeros_like(states_fp16[0][k], dtype=torch.float32)
                    for wi, st in zip(w, states_fp16):
                        if wi > 0:
                            acc.add_(st[k].float(), alpha=wi)
                    sd[k].copy_(acc.to(torch.float16))
            model.tie_weights()

        hyps: List[str] = []
        with torch.inference_mode():
            for input_features, attention_mask in batches:
                ids = model.generate(
                    input_features.to(device),
                    attention_mask=attention_mask.to(device),
                    language="vi",
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=200,
                )
                hyps.extend(t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True))

        errs_norm = np.array([edit_distance(r, normalize_text(h, canonical=True)) for r, h in zip(refs_norm, hyps)], dtype=np.float64)
        errs_raw = np.array([edit_distance(r, normalize_text(h, canonical=False)) for r, h in zip(refs_raw, hyps)], dtype=np.float64)
        wer_norm = float(errs_norm.sum() / ref_words_norm.sum())
        wer_raw = float(errs_raw.sum() / ref_words_raw.sum())
        elapsed = time.monotonic() - ts
        w_str = " ".join(f"{n}={wi:.3f}" for n, wi in zip(args.names, w))
        idx = len(history)
        print(f"[trial {idx:02d}] {tag:<18} | norm {100*wer_norm:.2f}%  raw {100*wer_raw:.2f}% | {w_str} ({elapsed:.1f}s)", flush=True)
        rec = {
            "trial": idx,
            "tag": tag,
            "raw_weights": [round(float(x), 4) for x in raw_w],
            "weights": {n: round(float(wi), 4) for n, wi in zip(args.names, w)},
            "wer_norm": wer_norm,
            "wer_raw": wer_raw,
            "hyps": hyps,
            "errs_norm": errs_norm,
        }
        history.append(rec)
        # Save best transcript immediately
        if wer_norm <= min(h["wer_norm"] for h in history):
            best_jsonl = args.out_dir / "dev_plain__best_optuna.jsonl"
            with open(best_jsonl, "w", encoding="utf-8") as f:
                for a, h in zip(audios, hyps):
                    f.write(json.dumps({"audio": a, "text": h}, ensure_ascii=False) + "\n")
        return wer_norm

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed))

    # Enqueue structured anchor combinations first (assuming names = G1, F2, D, M1)
    K = len(args.names)
    anchors = []
    if K == 4:
        anchors = [
            ([1.0, 0.0, 1.0, 1.0], "G1+D+M1 (1:0:1:1)"),
            ([1.0, 1.0, 1.0, 1.0], "G1+F2+D+M1 (equal)"),
            ([2.0, 1.0, 1.0, 1.0], "2*G1+F2+D+M1"),
            ([1.5, 0.0, 1.0, 1.0], "1.5*G1+D+M1"),
            ([2.0, 0.0, 1.0, 1.0], "2*G1+D+M1"),
            ([1.5, 0.5, 1.0, 1.0], "1.5*G1+0.5*F2+D+M1"),
            ([1.0, 0.5, 1.0, 1.0], "G1+0.5*F2+D+M1"),
            ([1.5, 1.0, 0.75, 0.75], "1.5*G1+F2+0.75*DM1"),
            ([2.0, 0.5, 0.75, 0.75], "2*G1+0.5*F2+0.75*DM1"),
            ([1.0, 0.0, 0.75, 0.75], "G1+0.75*D+0.75*M1"),
        ]
    elif K == 5:  # G1, F2, D, M1 + a new ingredient X, around the tuned 4-way weights
        base = [0.403, 0.218, 0.078, 0.301]
        anchors = [
            (base + [0.0], "best4 (X=0)"),
            ([0.403, 0.0, 0.078, 0.301, 0.218], "best4 F2->X"),
            ([0.403, 0.109, 0.078, 0.301, 0.109], "best4 F2/2+X/2"),
            (base + [0.218], "best4 + X(0.218)"),
            (base + [0.4], "best4 + X(0.4)"),
            ([1.0] * 5, "equal5"),
        ]
    for w_vec, _ in anchors:
        study.enqueue_trial({f"w_{n}": w_vec[i] for i, n in enumerate(args.names)})

    anchor_tags = {i: tag for i, (_, tag) in enumerate(anchors)}

    def objective(trial: optuna.Trial) -> float:
        t_idx = len(history)
        tag = anchor_tags.get(t_idx, "optuna-tpe")
        raw_w = [trial.suggest_float(f"w_{n}", 0.0, 2.5) for n in args.names]
        return eval_weights(raw_w, tag=tag)

    study.optimize(objective, n_trials=args.trials)

    # Save named anchor transcripts (G1DM1, G1F2DM1) for report
    for h in history:
        if h["tag"] == "G1+D+M1 (1:0:1:1)":
            p = args.out_dir / "dev_plain__G1DM1.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for a, t in zip(audios, h["hyps"]):
                    f.write(json.dumps({"audio": a, "text": t}, ensure_ascii=False) + "\n")
        elif h["tag"] == "G1+F2+D+M1 (equal)":
            p = args.out_dir / "dev_plain__G1F2DM1.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for a, t in zip(audios, h["hyps"]):
                    f.write(json.dumps({"audio": a, "text": t}, ensure_ascii=False) + "\n")

    # 2-fold CV check over the evaluated candidates (grouped by sample id)
    sample_ids = sorted({group[a] for a in audios})
    rng = random.Random(args.seed)
    rng.shuffle(sample_ids)
    folds = [set(sample_ids[k::2]) for k in range(2)]
    held_errs = np.zeros(len(audios), dtype=np.float64)
    for held_ids in folds:
        fit_mask = np.array([group[a] not in held_ids for a in audios])
        val_mask = ~fit_mask
        best_h = min(history, key=lambda h: float(h["errs_norm"][fit_mask].sum() / ref_words_norm[fit_mask].sum()))
        held_errs[val_mask] = best_h["errs_norm"][val_mask]
    cv_wer = float(held_errs.sum() / ref_words_norm.sum())

    best_rec = min(history, key=lambda h: h["wer_norm"])
    print("\n================ SUMMARY ================", flush=True)
    print(f"Best trial: #{best_rec['trial']} ({best_rec['tag']}) -> norm WER {100*best_rec['wer_norm']:.2f}% (raw {100*best_rec['wer_raw']:.2f}%)", flush=True)
    print(f"Best weights: {json.dumps(best_rec['weights'])}", flush=True)
    print(f"2-fold held-out CV WER across evaluated weight vectors: {100*cv_wer:.2f}%", flush=True)

    summary = {
        "names": args.names,
        "models": [str(m) for m in args.models],
        "best_trial": best_rec["trial"],
        "best_tag": best_rec["tag"],
        "best_wer_norm": best_rec["wer_norm"],
        "best_wer_raw": best_rec["wer_raw"],
        "best_weights": best_rec["weights"],
        "cv_2fold_wer_norm": cv_wer,
        "trials": [
            {
                "trial": h["trial"],
                "tag": h["tag"],
                "weights": h["weights"],
                "wer_norm": round(100 * h["wer_norm"], 3),
                "wer_raw": round(100 * h["wer_raw"], 3),
            }
            for h in history
        ],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.best_out:
        del model
        torch.cuda.empty_cache()
        bw = [best_rec["weights"][n] for n in args.names]
        total, dtypes = None, {}
        for path, w in zip(args.models, bw):
            if w <= 0:
                continue
            state = load_file(str(path / "model.safetensors"))
            if total is None:
                total = {k: v.float() * w for k, v in state.items()}
                dtypes = {k: v.dtype for k, v in state.items()}
            else:
                for k, v in state.items():
                    total[k] += v.float() * w
            del state
        args.best_out.mkdir(parents=True, exist_ok=True)
        for f in args.models[0].iterdir():
            if f.is_file() and f.name != "model.safetensors" and not f.name.endswith((".pt", ".log", ".jsonl", ".done")):
                shutil.copy(f, args.best_out / f.name)
        save_file({k: v.to(dtypes[k]).contiguous() for k, v in total.items()}, str(args.best_out / "model.safetensors"), metadata={"format": "pt"})
        (args.best_out / "soup.json").write_text(json.dumps({"names": args.names, "models": [str(m) for m in args.models], "weights": bw, "best_trial": best_rec["trial"], "wer_norm": best_rec["wer_norm"]}, indent=1), encoding="utf-8")
        print(f"Saved best soup checkpoint -> {args.best_out}", flush=True)


if __name__ == "__main__":
    main()
