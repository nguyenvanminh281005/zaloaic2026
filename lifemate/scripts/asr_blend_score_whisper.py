"""Blend step 2a: teacher-forced log P(text | audio) of every candidate under the PhoWhisper soup -> "lp_w"."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.asr import SAMPLE_RATE, change_speed, read_wav
from src.asr_blend import read_rows, write_rows
from src.data import DEFAULT_ROOT, audio_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", default="public_test"); p.add_argument("--cands", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--speeds", type=float, nargs="+", default=[1.0], help="first = the speed stored as lp_w; all in lp_w_speeds")
    a = p.parse_args()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(a.model); proc.tokenizer.set_prefix_tokens(language="vi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    start = model.config.decoder_start_token_id
    rows = read_rows(a.cands)
    for k, row in enumerate(rows):
        wave = read_wav(audio_path(a.root, a.split, row["audio"]))
        ids = []
        for c in row["cands"]:
            x = proc.tokenizer(c["text"]).input_ids
            ids.append(x[1:] if x[0] == start else x)
        lab = torch.full((len(ids), max(map(len, ids))), -100, dtype=torch.long)
        for i, x in enumerate(ids):
            lab[i, :len(x)] = torch.tensor(x)
        lab = lab.cuda()
        for sp in a.speeds:
            feats = proc.feature_extractor(change_speed(wave, sp), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.cuda().half()
            with torch.inference_mode():
                logits = model(input_features=feats.expand(len(ids), -1, -1), labels=lab).logits.float()
                lp = torch.log_softmax(logits, -1).gather(-1, lab.clamp(min=0)[..., None])[..., 0]
                mask = (lab != -100).float(); mask[:, :3] = 0  # skip the fixed prefix tokens
                s = (lp * mask).sum(1).tolist()
            for c, si in zip(row["cands"], s):
                c.setdefault("lp_w_speeds", {})[str(sp)] = si
                if sp == a.speeds[0]:
                    c["lp_w"] = si
        if k % 200 == 0:
            print(k, len(rows), flush=True)
    write_rows(a.out, rows)


if __name__ == "__main__":
    main()
