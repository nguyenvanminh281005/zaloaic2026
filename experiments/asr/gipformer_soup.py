"""Weight soup of Gipformer branches for one fold (the PhoWhisper soup recipe, per fold so dev stays out-of-fold).

Branches = dirs with fold_k/best.pt, all fine-tuned from the same pretrained model. The soup weights are tuned (Optuna TPE,
plus the uniform soup and every single branch as anchors) on the fold's valid clips that are NOT dev clips, so the dev
part of the valid split stays clean for the blend; greedy canonical WER on both parts is printed for every branch.
Writes <out>/fold_k/best.pt (fold checkpoint format, + bpe.model) and <out>/fold_k/soup.json.

  python experiments/asr/gipformer_soup.py --fold 0 --models models/gipformer_orig models/gipformer_mwer models/gip_Gs --out models/gip_soup
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from lifemate.asr.gipformer import Gipformer
from experiments.asr.gipformer_mwer import valid_wer
from lifemate.asr import read_wav
from lifemate.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, read_ids, user_audios


def average(states, weights):
    tot = sum(weights)
    out = {}
    for k, v in states[0].items():
        if v.is_floating_point():
            out[k] = sum(w / tot * s[k].float() for w, s in zip(weights, states)).to(v.dtype)
        else:
            out[k] = v
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--folds-json", type=Path, default=Path("splits/gipformer_folds.json"))
    p.add_argument("--dev-ids", type=Path, default=Path("splits/dev.txt"))
    a = p.parse_args()
    import optuna
    ckpts = [m / f"fold_{a.fold}" / "best.pt" for m in a.models]
    metas = [torch.load(c, map_location="cpu", weights_only=False) for c in ckpts]
    states = [m.pop("model") for m in metas]
    gip = Gipformer.load(ckpts[0])
    refs = gold_transcripts(load_samples(a.root, "train"))
    dev = {x for s in load_samples(a.root, "train", read_ids(a.dev_ids)) for x in user_audios(s)}
    valid = json.loads(a.folds_json.read_text())[str(a.fold)]["valid"]
    rows = {}
    for part, names in (("tune", [x for x in valid if x not in dev]), ("dev", [x for x in valid if x in dev])):
        rows[part] = []
        for x in names:
            w = torch.from_numpy(read_wav(audio_path(a.root, "train", x)))
            rows[part].append({"audio": x, "wave": w, "n": w.numel()})
    print(json.dumps({"fold": a.fold, "tune": len(rows["tune"]), "dev": len(rows["dev"]), "models": [str(m) for m in a.models]}), flush=True)

    def wer(weights, part="tune"):
        gip.model.load_state_dict(average(states, weights), strict=True)
        return valid_wer(gip, rows[part], refs)[0]

    t0 = time.time()
    singles = []
    for i, m in enumerate(a.models):
        w = [float(i == j) for j in range(len(states))]
        singles.append({"model": str(m), "tune": round(wer(w), 3), "dev": round(wer(w, "dev"), 3)})
        print(json.dumps(singles[-1]), f"{time.time() - t0:.0f}s", flush=True)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=a.fold))
    for i in range(len(states)):
        study.enqueue_trial({f"w{j}": float(i == j) for j in range(len(states))})
    study.enqueue_trial({f"w{j}": 1.0 for j in range(len(states))})
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        w = [trial.suggest_float(f"w{j}", 0.0, 1.0) for j in range(len(states))]
        if sum(w) < 1e-6:
            return 1e9
        if trial.number < len(states):  # anchors: singles already measured
            return singles[trial.number]["tune"]
        v = wer(w)
        print(f"trial {trial.number} w={[round(x / sum(w), 3) for x in w]} tune {v:.3f} {time.time() - t0:.0f}s", flush=True)
        return v
    study.optimize(objective, n_trials=len(states) + 1 + a.trials)
    bw = [study.best_params[f"w{j}"] for j in range(len(states))]
    bw = [x / sum(bw) for x in bw]
    uniform_dev = wer([1.0] * len(states), "dev")
    best_dev = wer(bw, "dev")
    out = a.out / f"fold_{a.fold}"; out.mkdir(parents=True, exist_ok=True)
    rec = {"fold": a.fold, "models": [str(m) for m in a.models], "weights": [round(x, 4) for x in bw], "tune": round(study.best_value, 3),
           "dev": round(best_dev, 3), "uniform_tune": study.trials[len(states)].value, "uniform_dev": round(uniform_dev, 3), "singles": singles}
    torch.save({"model": average(states, bw), **metas[0], "soup": rec}, out / "best.pt")
    shutil.copy(ckpts[0].parent / "bpe.model", out / "bpe.model")
    (out / "soup.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
