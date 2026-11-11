"""Weight-average ("model soup") Whisper checkpoints fine-tuned from the same base; tokenizer/config come from the first."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=float, nargs="*", default=None, help="Mixing weights (normalized); default uniform")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = args.weights or [1.0] * len(args.models)
    if len(weights) != len(args.models):
        parser.error("--weights needs one value per model")
    weights = [w / sum(weights) for w in weights]

    total, dtypes = None, {}
    for path, w in zip(args.models, weights):
        state = load_file(str(path / "model.safetensors"))
        if total is None:
            total = {k: v.float() * w for k, v in state.items()}
            dtypes = {k: v.dtype for k, v in state.items()}
        else:
            if state.keys() != total.keys():
                raise SystemExit(f"{path}: parameter names differ from {args.models[0]}")
            for k, v in state.items():
                total[k] += v.float() * w
        del state
    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.models[0].iterdir():
        if f.is_file() and f.name != "model.safetensors" and not f.name.endswith((".pt", ".log", ".jsonl")):
            shutil.copy(f, args.out / f.name)
    save_file({k: v.to(dtypes[k]).contiguous() for k, v in total.items()}, str(args.out / "model.safetensors"), metadata={"format": "pt"})
    (args.out / "soup.json").write_text(json.dumps({"models": [str(m) for m in args.models], "weights": weights}, indent=1), encoding="utf-8")
    print(f"averaged {len(args.models)} checkpoints -> {args.out}")


if __name__ == "__main__":
    main()
