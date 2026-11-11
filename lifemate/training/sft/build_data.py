"""SFT data: the exact prompt the agent builds at inference, followed by the gold trajectory, tokenized with the loss on assistant tokens only.

    python3 sft/build_data.py --ids inputs/splits/sft_train.txt --hold inputs/splits/hold_all.txt --out outputs/sft/data/train.jsonl

For each sample the prompt comes from lifemate.make_episodes with the measured config (English prompt, 3 BM25 examples, optional-argument
filter, guards, rules), so training and inference see the same text. The example pool and the filter statistics are built from train minus
--hold, the same pool the evaluation runs use, and an example is never the sample itself. Then the gold calls follow one per assistant turn,
each answered by the result the simulator gave for it (inputs/shot_results.json, replayed through ToolEnv), and a short closing reply.
Each output line: {"id", "input_ids", "spans": [[start, end), ...]} where spans are the token ranges to learn (assistant turns + <|im_end|>).

--asr FILE: the requests (the final one and the user turns of the history) and the BM25 query of the examples come from this ASR transcript file
(layout of inputs/asr_dev.json: {"text": {"train_0001#final": ..., "train_0001#h1": ...}}, e.g. the k-fold file outputs/asr_kfold/asr_train_kfold.json)
instead of the gold transcripts, exactly as lifemate.py llm --mode asr builds the prompt at inference; the learned calls are still the gold ones, and
the example pool keeps the gold text of its rows (as at inference). --gold_share P: that share of the samples (chosen by id, --gold_seed) keeps the
gold transcript anyway (0 = every sample reads the ASR text).

--synth_noise TABLE (tools/asr_noise.py table): with --asr, the final request of the synthetic rows (no audio: Gemma's clean text) gets
ASR-like errors drawn from the k-fold ASR's measured errors, at the same WER (--synth_noise_wer, default the table's 11.1%; the scale is
fitted on these rows); --gold_share applies to them too (the same seeded choice by id), so a quarter of them keep the clean text, as the
real rows do. Without it the synthetic rows read their clean text.

--rename_p P: that share of the samples shows its apps (each with chance --rename_frac) under other names from the train name pool of
tool_rename.py (the offline --rename test uses a disjoint pool), so the model learns to read tool names from the schema instead of
remembering them. --empty_reply sets the closing reply of samples whose gold has no call (v1 used "Mình không làm được yêu cầu này.",
which is also what the model says when it refuses a tool it does not know).
"""
import argparse
import json
import os
import statistics as st
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import lifemate as L  # noqa: E402
import tool_rename  # noqa: E402

GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
EMPTY_REPLY = "Mình không làm được yêu cầu này."  # v1


def load_tokenizer(name):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(name)


def trajectory(row, results, rules, empty_reply=EMPTY_REPLY):
    """Gold calls as the chat the agent would have had: assistant call, tool result (with the hint the guards add), ..., closing reply."""
    msgs = []
    for call, res in zip(row["label"]["tool_calls"], results):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": call["name"], "arguments": call.get("arguments") or {}}}]})
        if L._is_empty(res):
            res = {**res, "hint": L.empty_hint(call["name"]) if rules else L.EMPTY_HINT}
        msgs.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False)[:L.OBS_CHARS]})
    msgs.append({"role": "assistant", "content": "Xong." if row["label"]["tool_calls"] else empty_reply})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--hold", help="train ids kept out of the example pool and filter statistics (dev, unseen_apps, ...); needed with --pool unseen")
    ap.add_argument("--pool", choices=["unseen", "loo"], default="unseen", help="unseen: pool = train minus --hold; loo: every other train row (the pool a public run has, minus the sample itself)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "inputs", "shot_results.json"))
    ap.add_argument("--tokenizer", default=os.environ.get("TOKENIZER", "Qwen/Qwen3.5-4B"))
    ap.add_argument("--max_len", type=int, default=14000)
    ap.add_argument("--no_rules", action="store_true")
    ap.add_argument("--asr", help="ASR transcript file to use as the requests (see the docstring); default: the gold transcripts")
    ap.add_argument("--gold_share", type=float, default=0.0, help="with --asr: share of the samples that keep the gold transcript")
    ap.add_argument("--gold_seed", type=int, default=0)
    ap.add_argument("--rename_p", type=float, default=0.0, help="share of the samples with renamed apps (train name pool); 0 = off")
    ap.add_argument("--rename_frac", type=float, default=0.7, help="in a renamed sample, chance that each app is renamed")
    ap.add_argument("--rename_seed", type=int, default=0)
    ap.add_argument("--lang", default="en4", help="prompt language of lifemate.py (en4 = the shipped prompt, en4j = JSON context and request)")
    ap.add_argument("--nbest", type=int, default=0, help="with --asr: up to K-1 other ASR hypotheses after the final request (the file's \"alts\"; lifemate.py --nbest)")
    ap.add_argument("--synth_noise", help="noise table of tools/asr_noise.py: ASR-like errors in the synthetic rows' requests (see the docstring)")
    ap.add_argument("--synth_noise_wer", type=float, help="target WER of the noised synthetic requests (default: the table's)")
    ap.add_argument("--synth_noise_seed", type=int, default=0)
    ap.add_argument("--empty_reply", default=EMPTY_REPLY, help="closing reply when the gold has no call")
    a = ap.parse_args()
    tok = load_tokenizer(a.tokenizer)
    rows = {r["id"]: r for r in L.load_rows(a.data, "train")}
    cat = L.load_catalog(a.data, "train")
    cache = json.load(open(a.cache, encoding="utf-8"))
    ids = [l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()]
    mode, asr_path = "gold", None
    if a.asr:
        asr_json = json.load(open(a.asr, encoding="utf-8"))
        texts = asr_json["text"]
        alts = dict(asr_json.get("alts") or {})  # --nbest: other hypotheses per clip; a sample that keeps its gold text shows none
        if a.nbest > 1 and not alts:
            raise SystemExit(f"--nbest {a.nbest}: {a.asr} has no \"alts\" (NBEST=3 bash asr_kfold.sh)")
        # synthetic rows (tools/synth_build.py, field "src"): no audio, so the final request is their own text; the history turns are the
        # source row's, so they read the source's ASR text like any other sample (gold text if the file has none)
        synth = [sid for sid in ids if rows[sid].get("src")]
        for sid in synth:
            r = rows[sid]
            texts[f"{sid}#final"] = r.get("audio_text", "")
            for i, h in enumerate(r["history"]):
                if h["role"] == "user":
                    texts[f"{sid}#h{i}"] = texts.get(f"{r['src']}#h{i}", h.get("audio_text", ""))
        need = [k for sid in ids if not rows[sid].get("src") for k in [f"{sid}#final"] + [f"{sid}#h{i}" for i, h in enumerate(rows[sid]["history"]) if h["role"] == "user"]]
        missing = [k for k in need if k not in texts]
        if missing:
            raise SystemExit(f"{a.asr} has no transcript for {len(missing)} of the {len(need)} clips of these ids, e.g. {missing[:3]}")
        n_gold = n_diff = 0
        noise_note = "their own text"
        if a.synth_noise and synth:
            sys.path.insert(0, os.path.join(ROOT, "tools"))
            import asr_noise
            nz = asr_noise.load(a.synth_noise)
            keep = [sid for sid in synth if a.gold_share > 0 and tool_rename.random.Random(f"{a.gold_seed}:{sid}").random() < a.gold_share]
            keep_set = set(keep)
            items = [(sid, rows[sid].get("audio_text", "")) for sid in synth if sid not in keep_set]
            target = a.synth_noise_wer if a.synth_noise_wer is not None else nz.t["wer"]
            w = nz.fit(items, target, a.synth_noise_seed)
            noised = nz.noise_set(items, a.synth_noise_seed)
            for sid, _ in items:
                texts[f"{sid}#final"] = noised[sid]
            noise_note = (f"{len(items)} with ASR-like errors (WER {100 * w:.2f}%, scale {nz.scale:.3f}, {sum(noised[i] != t for i, t in items)} changed), "
                          f"{len(keep)} keep the clean text")
        for sid in ids:
            r = rows[sid]
            if r.get("src"):
                continue
            gold = {f"{sid}#final": r.get("audio_text", ""), **{f"{sid}#h{i}": h.get("audio_text", "") for i, h in enumerate(r["history"]) if h["role"] == "user"}}
            if a.gold_share > 0 and tool_rename.random.Random(f"{a.gold_seed}:{sid}").random() < a.gold_share:
                texts.update(gold)
                alts.pop(f"{sid}#final", None)
                n_gold += 1
            elif any(texts[k] != g for k, g in gold.items()):
                n_diff += 1
        mode, asr_path = "asr", a.asr
        if a.gold_share > 0 or synth or a.nbest > 1:  # make_episodes reads a file: write the mixed texts next to the output
            asr_path = os.path.splitext(a.out)[0] + ".asr_mix.json"
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump({"text": texts, **({"alts": alts} if a.nbest > 1 else {})}, open(asr_path, "w", encoding="utf-8"), ensure_ascii=False)
        if a.nbest > 1:
            n_alt = sum(1 for sid in ids if alts.get(f"{sid}#final"))
            print(f"[sft data] --nbest {a.nbest}: {n_alt} of {len(ids)} samples show other ASR hypotheses after the request")
        print(f"[sft data] requests from {a.asr}: {len(ids) - len(synth)} samples, {n_gold} keep the gold transcript (--gold_share {a.gold_share}), "
              f"{n_diff} read an ASR text that differs from the gold one in at least one user turn; {len(synth)} synthetic samples ({noise_note})")
    ns = types.SimpleNamespace(data=a.data, split="train", mode=mode, asr=asr_path, lang=a.lang, shots=3, opt_filter=0.2, guards=True,
                               rules=not a.no_rules, pool=a.pool, select=a.hold, exclude=None, nbest=a.nbest if a.asr else 0)
    if a.pool == "unseen" and not a.hold:
        raise SystemExit("--pool unseen needs --hold")
    eps = L.make_episodes(ns, rows, cat, ids)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    lens, learn, skipped, renamed = [], [], 0, 0
    with open(a.out, "w", encoding="utf-8") as f:
        for e in eps:
            row = rows[e.item["id"]]
            msgs, tools = list(e.msgs) + trajectory(row, cache[row["id"]], ns.rules, a.empty_reply), e.tools
            rng = tool_rename.random.Random(f"{a.rename_seed}:{row['id']}")
            if a.rename_p and rng.random() < a.rename_p:  # prompt, history, examples, hints and the learned calls all get the same new names
                rn = tool_rename.Renamer(tool_rename.make_map(cat, f"{a.rename_seed}:{row['id']}", a.rename_frac, 0.5, pool="train"))
                msgs, tools, renamed = rn.msgs(msgs), rn.tools(tools), renamed + bool(rn.fwd)
            render = lambda m, gen: tok.apply_chat_template(m, tools=tools, add_generation_prompt=gen, tokenize=False, enable_thinking=False)
            full = render(msgs, False)
            spans, base = [], len(e.msgs)
            for i in range(base, len(msgs)):
                if msgs[i]["role"] != "assistant":
                    continue
                prefix, upto = render(msgs[:i], True), render(msgs[: i + 1], False)
                assert prefix.endswith(GEN) and upto.startswith(prefix) and full.startswith(upto), f"template does not extend turn by turn ({row['id']})"
                end = upto.rindex("<|im_end|>") + len("<|im_end|>")
                spans.append((len(prefix), end))
            enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            tspans = []
            for a0, b0 in spans:
                toks = [t for t, (s, _) in enumerate(enc["offset_mapping"]) if a0 <= s < b0]
                tspans.append([toks[0], toks[-1] + 1])
            n = len(enc["input_ids"])
            if n > a.max_len:
                skipped += 1
                continue
            lens.append(n)
            learn.append(sum(b - a_ for a_, b in tspans))
            f.write(json.dumps({"id": row["id"], "input_ids": enc["input_ids"], "spans": tspans}) + "\n")
    print(f"[sft data] {len(lens)} samples -> {a.out} (skipped {skipped} longer than {a.max_len} tokens; {renamed} with renamed apps)")
    print(f"           tokens per sample median {int(st.median(lens))}, max {max(lens)}; learned tokens per sample median {int(st.median(learn))}; total {sum(lens):,} tokens")


if __name__ == "__main__":
    main()
