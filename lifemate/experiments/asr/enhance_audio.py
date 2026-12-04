"""Speech enhancement of the user audio with the URGENT 2026 BSRNN / BSRNN-Flow baseline.

Writes 16 kHz 16-bit wavs at the same relative paths under --out (so `--audio-root <out>` in asr_tta.py finds them).
Run with an interpreter that has the baseline's deps (espnet, pytorch_lightning, torch_ema), e.g.
  PYTHONPATH=.:<se-repo> <se_venv>/bin/python experiments/asr/enhance_audio.py --se-repo <se-repo> --ckpt flow_bsrnn.ckpt ...
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

from lifemate.asr import SAMPLE_RATE, read_wav
from lifemate.data import DEFAULT_ROOT, audio_path, load_samples, read_ids, user_audios


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", default="train")
    parser.add_argument("--ids", type=Path, default=None)
    parser.add_argument("--se-repo", type=Path, required=True, help="Clone of urgent-challenge/urgent2026_challenge_track1")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15, help="Euler steps of the flow sampler (BSRNN-Flow only)")
    parser.add_argument("--out", type=Path, required=True, help="Output root; wavs go to <out>/<split>/<relative audio path>")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sys.path.insert(0, str(args.se_repo))
    from baseline_code.d_model import SEModel
    from baseline_code.config import Config
    from baseline_code.flow_model import FlowSEModel

    torch.serialization.add_safe_globals([Config])  # the checkpoint pickles its hyper-parameter object

    torch.manual_seed(args.seed)
    try:
        model = SEModel.load_from_checkpoint(str(args.ckpt), map_location="cuda")
    except Exception:
        model = FlowSEModel.load_from_checkpoint(str(args.ckpt), map_location="cuda")
    model.eval()
    print(f"{type(model).__name__}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params", flush=True)
    samples = load_samples(args.root, args.split, read_ids(args.ids) if args.ids else None)
    audios = list(dict.fromkeys(a for s in samples for a in user_audios(s)))
    todo = [a for a in audios if not audio_path(args.out, args.split, a).is_file()]
    start, seconds = time.monotonic(), 0.0
    for k, a in enumerate(todo):
        wav = read_wav(audio_path(args.root, args.split, a))
        x = torch.tensor(wav).float().cuda().view(1, -1)
        length = torch.tensor([x.shape[-1]]).cuda()
        with torch.no_grad():
            if isinstance(model, FlowSEModel):
                y = model.enhance(x, SAMPLE_RATE, length, N=args.steps)
            else:
                y, _ = model.se_model(x, length, SAMPLE_RATE)
        y = y.float().cpu().numpy().flatten()[: len(wav)]
        y *= (np.abs(wav).max() + 1e-8) / (np.abs(y).max() + 1e-8)  # keep the input peak level
        write_wav(audio_path(args.out, args.split, a), y)
        seconds += len(wav) / SAMPLE_RATE
        if (k + 1) % 100 == 0 or k + 1 == len(todo):
            el = time.monotonic() - start
            print(f"{k + 1}/{len(todo)} clips, {el:.0f}s, RTF {el / seconds:.3f}", flush=True)


if __name__ == "__main__":
    main()
