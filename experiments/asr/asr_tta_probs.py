"""Decode a split at several speeds (no vote) and keep per-token probabilities.

Same decoding as WhisperASR.transcribe (fp16, greedy, max_new_tokens 200, same batches), plus
output_scores: one row per (audio, speed) with text, tokens, token_ids and logprobs of every generated
text token (prompt/special tokens dropped; the end-of-text logprob is kept separately as eot_logprob).
`tokens` are raw byte-level BPE pieces; `words` = [word, summed logprob of its tokens] (prob = exp).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from lifemate.asr import SAMPLE_RATE, change_speed, read_wav
from lifemate.data import DEFAULT_ROOT, audio_path, load_samples, read_ids, user_audios


class ChosenLogprob:
    """Last logits processor: records log-softmax of the argmax token (= the greedy choice) at every step."""

    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), -1)
        self.steps.append(lp.max(-1).values.cpu())
        return scores


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", default="public_test")
    p.add_argument("--ids", type=Path, default=None)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--speeds", type=float, nargs="+", default=[1.0, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from transformers import LogitsProcessorList, WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=torch.float16).to("cuda").eval()
    special = set(proc.tokenizer.all_special_ids)
    eot = proc.tokenizer.eos_token_id
    samples = load_samples(a.root, a.split, read_ids(a.ids) if a.ids else None)
    audios = list(dict.fromkeys(x for s in samples for x in user_audios(s)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for speed in a.speeds:
            start = time.monotonic()
            for i in range(0, len(audios), a.batch_size):
                batch = audios[i : i + a.batch_size]
                waves = [change_speed(read_wav(audio_path(a.root, a.split, x)), speed) for x in batch]
                feats = proc.feature_extractor(waves, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
                rec = ChosenLogprob()
                with torch.inference_mode():
                    seqs = model.generate(feats.input_features.to("cuda", torch.float16), attention_mask=feats.attention_mask.to("cuda"),
                                          language="vi", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200,
                                          logits_processor=LogitsProcessorList([rec])).cpu()
                scores = torch.stack(rec.steps, 1)  # generate() returns only the generated tokens (prompt stripped), padded with eot
                gen = seqs
                texts = proc.batch_decode(seqs, skip_special_tokens=True)
                for b, x in enumerate(batch):
                    ids, lps, eot_lp = [], [], None
                    row_lp = scores[b].tolist()
                    for k, t in enumerate(gen[b].tolist() + [eot]):
                        lp = row_lp[k] if k < len(row_lp) else None
                        if t == eot:
                            eot_lp = lp
                            break
                        if t not in special:
                            ids.append(t); lps.append(round(lp, 5))
                    words, cur = [], []  # byte-level BPE: a token starting with "Ġ" opens a new word
                    for t, lp in zip(ids, lps):
                        if cur and proc.tokenizer.convert_ids_to_tokens(t).startswith("Ġ"):
                            words.append(cur); cur = []
                        cur.append((t, lp))
                    if cur:
                        words.append(cur)
                    word_rows = [[proc.tokenizer.decode([t for t, _ in w]).strip(), round(sum(lp for _, lp in w), 5)] for w in words]
                    f.write(json.dumps({"audio": x, "speed": speed, "text": texts[b].strip(), "token_ids": ids,
                                        "tokens": proc.tokenizer.convert_ids_to_tokens(ids), "logprobs": lps,
                                        "words": word_rows,
                                        "eot_logprob": None if eot_lp is None else round(eot_lp, 5)}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"speed {speed}: {len(audios)} clips in {time.monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
