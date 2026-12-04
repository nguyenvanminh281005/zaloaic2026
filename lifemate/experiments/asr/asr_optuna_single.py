"""Optuna search over single-model ASR fine-tuning hyperparameters.

Each trial runs experiments/asr/finetune_asr.py as a subprocess, reads the per-epoch dev WER from its
output, reports it to Optuna and kills the run when the median pruner says so. Only the best
--keep-top trial folders keep their weights (each is ~3 GB). Known runs (D, F2) can be seeded
from their logs so the sampler starts with anchors at no GPU cost.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import optuna

EPOCH_RE = re.compile(r"epoch (\d+): eval WER [0-9.]+%\s+normalized ([0-9.]+)%")
SPEEDS = {"none": [], "3": ["0.9", "1.0", "1.1"], "5": ["0.85", "0.95", "1.0", "1.05", "1.15"]}
FIXED = ["--optim", "adamw8bit", "--spec-augment", "--batch-size", "16", "--warmup", "50", "--mask-length", "10"]


def distributions(tune_error_weight: bool) -> dict:
    d = {
        "lr": optuna.distributions.FloatDistribution(3e-6, 3e-5, log=True),
        "mask_prob": optuna.distributions.FloatDistribution(0.02, 0.15),
        "noise_prob": optuna.distributions.FloatDistribution(0.0, 0.5),
        "speed": optuna.distributions.CategoricalDistribution(list(SPEEDS)),
        "freeze": optuna.distributions.CategoricalDistribution([0, 8, 16]),
    }
    if tune_error_weight:
        d["error_weight"] = optuna.distributions.FloatDistribution(1.0, 2.0)
    return d


def command(params: dict, args: argparse.Namespace, out: Path) -> list:
    cmd = [args.python, "-u", "experiments/asr/finetune_asr.py", *FIXED, "--epochs", str(args.epochs), "--seed", str(args.seed),
           "--lr", f"{params['lr']:.3e}", "--mask-prob", f"{params['mask_prob']:.4f}",
           "--noise-prob", f"{params['noise_prob']:.4f}", "--noise-snr", "10", "30",
           "--freeze-encoder-layers", str(params["freeze"]), "--out", str(out)]
    if SPEEDS[params["speed"]]:
        cmd += ["--speed-perturb", *SPEEDS[params["speed"]]]
    if "error_weight" in params:
        cmd += ["--error-weight", f"{params['error_weight']:.3f}"]
    return cmd


def log_curve(path: Path) -> list:
    return [float(m.group(2)) for m in EPOCH_RE.finditer(path.read_text(encoding="utf-8", errors="ignore"))]


def seed_known(study: optuna.Study, args: argparse.Namespace) -> None:
    """Add D and F2 (same recipe, run earlier) as finished trials, once."""
    if any(t.user_attrs.get("seeded") for t in study.trials):
        return
    known = {
        "D_specaug_e8": {"lr": 1e-5, "mask_prob": 0.05, "noise_prob": 0.0, "speed": "none", "freeze": 0},
        "F2_aug": {"lr": 1e-5, "mask_prob": 0.05, "noise_prob": 0.3, "speed": "3", "freeze": 0},
    }
    dists = distributions(args.tune_error_weight)
    for name, params in known.items():
        log = args.known_logs / f"{name}.log"
        if not log.exists():
            print(f"skip seeding {name}: {log} not found", flush=True)
            continue
        curve = log_curve(log)
        if args.tune_error_weight:
            params = {**params, "error_weight": 1.0}
        study.add_trial(optuna.trial.create_trial(
            params=params, distributions=dists, value=min(curve),
            intermediate_values={i + 1: v for i, v in enumerate(curve)},
            user_attrs={"seeded": name}))
        print(f"seeded {name}: best {min(curve):.2f}%", flush=True)


def prune_folders(study: optuna.Study, out_root: Path, keep: int) -> None:
    done = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and "dir" in t.user_attrs),
                  key=lambda t: t.value)
    for t in done[keep:]:
        weights = Path(t.user_attrs["dir"]) / "model.safetensors"
        if weights.exists():
            weights.unlink()
            print(f"dropped weights of trial {t.number} ({t.value:.2f}%)", flush=True)


def mirror(study: optuna.Study, summary: Path, storage: str, dest: Path, keep: int) -> None:
    """Copy the study db, summary and the top-`keep` trial folders to `dest` (e.g. Google Drive); drop the rest there."""
    dest.mkdir(parents=True, exist_ok=True)
    if storage.startswith("sqlite:///"):
        shutil.copy(storage[len("sqlite:///"):], dest / "study.db")
    shutil.copy(summary, dest / "summary.json")
    done = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and "dir" in t.user_attrs),
                  key=lambda t: t.value)
    top = {Path(t.user_attrs["dir"]).name for t in done[:keep]}
    for t in done[:keep]:
        src = Path(t.user_attrs["dir"])
        if (src / "model.safetensors").exists() and not (dest / src.name / "model.safetensors").exists():
            shutil.copytree(src, dest / src.name, dirs_exist_ok=True)
            print(f"mirrored {src.name} to {dest}", flush=True)
    for old in dest.glob("trial_*"):
        if old.name not in top:
            shutil.rmtree(old, ignore_errors=True)


def objective(trial: optuna.Trial, args: argparse.Namespace) -> float:
    params = {
        "lr": trial.suggest_float("lr", 3e-6, 3e-5, log=True),
        "mask_prob": trial.suggest_float("mask_prob", 0.02, 0.15),
        "noise_prob": trial.suggest_float("noise_prob", 0.0, 0.5),
        "speed": trial.suggest_categorical("speed", list(SPEEDS)),
        "freeze": trial.suggest_categorical("freeze", [0, 8, 16]),
    }
    if args.tune_error_weight:
        params["error_weight"] = trial.suggest_float("error_weight", 1.0, 2.0)
    out = args.out_root / f"trial_{trial.number:03d}"
    out.mkdir(parents=True, exist_ok=True)
    trial.set_user_attr("dir", str(out))
    cmd = command(params, args, out)
    (out / "cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    print(f"[trial {trial.number}] {json.dumps(params)}", flush=True)
    start, curve = time.monotonic(), []
    with open(out / "train.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            m = EPOCH_RE.search(line)
            if not m:
                continue
            epoch, value = int(m.group(1)), float(m.group(2))
            curve.append(value)
            trial.report(value, epoch)
            msg = f"[trial {trial.number}] epoch {epoch}: {value:.2f}%  ({(time.monotonic() - start) / 60:.0f} min)"
            print(msg, flush=True)
            if args.mirror:
                with open(args.mirror / "progress.log", "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%m-%d %H:%M')} {msg}  {json.dumps(params)}\n")
            if trial.should_prune():
                proc.terminate()
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                shutil.rmtree(out, ignore_errors=True)
                raise optuna.TrialPruned(f"pruned at epoch {epoch} ({value:.2f}%)")
        code = proc.wait()
    if code != 0 or not curve:
        raise RuntimeError(f"trial {trial.number} failed (exit {code}); see {out / 'train.log'}")
    trial.set_user_attr("curve", curve)
    trial.set_user_attr("minutes", round((time.monotonic() - start) / 60, 1))
    return min(curve)


def report(study: optuna.Study, path: Path) -> None:
    rows = []
    for t in study.trials:
        rows.append({"number": t.number, "state": t.state.name, "value": t.value, "params": t.params,
                     "curve": t.user_attrs.get("curve") or list(t.intermediate_values.values()),
                     "seeded": t.user_attrs.get("seeded"), "dir": t.user_attrs.get("dir"),
                     "minutes": t.user_attrs.get("minutes")})
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    done = sorted((r for r in rows if r["state"] == "COMPLETE"), key=lambda r: r["value"])
    print(f"{len(done)} complete, {sum(r['state'] == 'PRUNED' for r in rows)} pruned. Top 5:")
    for r in done[:5]:
        print(f"  #{r['number']:>3} {r['value']:.2f}%  {r['seeded'] or ''} {json.dumps(r['params'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="asr_single")
    parser.add_argument("--storage", default="sqlite:///outputs/asr_optuna/study.db")
    parser.add_argument("--out-root", type=Path, default=Path("outputs/asr_optuna/trials"))
    parser.add_argument("--known-logs", type=Path, default=Path("outputs/asr_exp"), help="Folder with D_specaug_e8.log and F2_aug.log")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--hours", type=float, default=0, help="Stop starting new trials after this many hours (0 = no limit)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keep-top", type=int, default=3)
    parser.add_argument("--tune-error-weight", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--mirror", type=Path, default=None, help="Copy db, summary and top trial folders here after every trial")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    # early epochs are noisy (low lr / frozen encoder start slower): prune from epoch 3, only the worst third
    pruner = optuna.pruners.PercentilePruner(66.0, n_startup_trials=4, n_warmup_steps=3)
    study = optuna.create_study(study_name=args.study, storage=args.storage, direction="minimize",
                                pruner=pruner, load_if_exists=True)
    # reseed on resume so a restarted session does not replay the same random startup trials
    study.sampler = optuna.samplers.TPESampler(seed=args.seed + len(study.trials), multivariate=True, n_startup_trials=6)
    summary = args.out_root.parent / "summary.json"
    if not args.report_only:
        seed_known(study, args)
        report(study, summary)
        if args.mirror:
            mirror(study, summary, args.storage, args.mirror, args.keep_top)
            with open(args.mirror / "progress.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%m-%d %H:%M')} session started, {len(study.trials)} trials in study\n")

        def after(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            prune_folders(study, args.out_root, args.keep_top)
            report(study, summary)
            if args.mirror:
                mirror(study, summary, args.storage, args.mirror, args.keep_top)

        study.optimize(lambda t: objective(t, args), n_trials=args.n_trials, timeout=args.hours * 3600 or None,
                       callbacks=[after], catch=(RuntimeError,))
    report(study, summary)


if __name__ == "__main__":
    main()
