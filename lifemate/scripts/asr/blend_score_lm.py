"""Blend step 2c: LM log P(" " + candidate + "\n" | dialogue context) under the agent's LLM -> "lp_l".

Context = user name + installed apps + earlier turns of the sample (lifemate.asr.blend.lm_contexts). Text-only forward of a
Hugging Face causal LM; only the candidate positions go through lm_head (vocab is large).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lifemate.asr.blend import lm_contexts, read_rows, reuse_scores, write_rows
from lifemate.data import DEFAULT_ROOT, load_samples, load_transcripts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", default="public_test"); p.add_argument("--cands", type=Path, required=True)
    p.add_argument("--w", type=Path, required=True, help="base transcripts, used for the earlier user turns")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-context", action="store_true")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--reuse", type=Path, nargs="*", default=[], help="earlier LM-scored files (same context mode): copy lp_l of identical candidates")
    p.add_argument("--max-tokens", type=int, default=0, help="if > 0: padded-token budget per batch instead of --batch")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = read_rows(a.cands)
    keep = {r["audio"] for r in rows}
    samples = [s for s in load_samples(a.root, a.split) if s["audio"] in keep or any(t.get("audio") in keep for t in s.get("history", []))]
    ctx = lm_contexts(samples, load_transcripts(a.w), not a.no_context)
    n_reused = reuse_scores(rows, a.reuse, ["lp_l"]) if a.reuse else 0
    jobs = [(r, c) for r in rows for c in r["cands"] if "lp_l" not in c]
    print(f"{n_reused} candidates reused, {len(jobs)} to score", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval() if jobs else None  # lazy: GPU only when needed
    enc = [(tok(ctx[r["audio"]]).input_ids, tok(ctx[r["audio"]] + " " + c["text"] + "\n").input_ids) for r, c in jobs]
    batches, cur = [], []
    for i in sorted(range(len(jobs)), key=lambda i: len(enc[i][1])):  # sorted by length: little padding
        full = (len(cur) + 1) * len(enc[i][1]) > a.max_tokens if a.max_tokens else len(cur) >= a.batch
        if cur and full:
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    for bi, idx in enumerate(batches):
        full = [enc[i][1] for i in idx]
        ids = torch.full((len(idx), max(map(len, full))), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros_like(ids)
        for j, f in enumerate(full):
            ids[j, :len(f)] = torch.tensor(f); att[j, :len(f)] = 1
        with torch.inference_mode():
            hid = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
            for j, i in enumerate(idx):
                (r, c), (pr, f) = jobs[i], enc[i]
                n = len(pr)  # the prefix ends at "Người dùng:" and the candidate starts with a space, so it tokenises stably
                assert f[:n] == pr, (ctx[r["audio"]][-40:], c["text"][:40])
                lg = model.lm_head(hid[j, n - 1:len(f) - 1]).float()
                c["lp_l"] = float(torch.log_softmax(lg, -1).gather(-1, torch.tensor(f[n:], device=lg.device)[:, None]).sum())
        if bi % 50 == 0:
            print(bi, len(batches), flush=True)
    write_rows(a.out, rows)


if __name__ == "__main__":
    main()
