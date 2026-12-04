"""Write the pretrained Gipformer (g-group-ai-lab/gipformer1.5-68M-rnnt, before any LifeMate fine-tuning) as a checkpoint in
the fold format, so experiments/asr/gipformer_mwer.py --init can start a fresh fine-tune from it (an independent soup branch).
config / model_params are copied from a fold checkpoint (same architecture; load is strict).

  python experiments/asr/gipformer_base_ckpt.py --like ../data/gipformer1.5_5fold/weights/fold_0/best.pt --out models/gipformer_base
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from lifemate.asr.gipformer import build_model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--like", type=Path, required=True, help="a fold checkpoint (for config + model_params)")
    p.add_argument("--repo", default="g-group-ai-lab/gipformer1.5-68M-rnnt")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from huggingface_hub import hf_hub_download
    pt = hf_hub_download(a.repo, "model.pt"); bpe = hf_hub_download(a.repo, "bpe.model")
    state = torch.load(pt, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    like = torch.load(a.like, map_location="cpu", weights_only=False)
    build_model(dict(like["model_params"])).load_state_dict(state, strict=True)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "config": like["config"], "model_params": like["model_params"], "source": a.repo}, a.out / "best.pt")
    shutil.copy(bpe, a.out / "bpe.model")
    print("wrote", a.out / "best.pt")


if __name__ == "__main__":
    main()
