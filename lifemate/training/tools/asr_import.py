"""Transcripts from another ASR (one line per clip {"audio": "audio/<id>/<file>.wav", "text": ...}, e.g. the friend's public_test__*.jsonl)
-> the json that `lifemate.py llm --mode asr --asr` reads ({"meta", "text": {"<id>#final" | "<id>#h<i>": text}}).

    python3 tools/asr_import.py --jsonl inputs/asr_friend/public_test__D_specaug_e8.jsonl --out inputs/asr_pub_D_e8.json [--ref inputs/asr_pub_medium_all.json]
    python3 tools/asr_import.py --split train --ids inputs/splits/dev.txt --jsonl inputs/asr_friend/train__D_specaug_e8.jsonl --out inputs/asr_dev_D_e8.json

The keys come from the split's rows: the row's "audio" is <id>#final, the audio of history turn i (a user turn) is <id>#h<i>, as in
lifemate.py cmd_asr. Every clip of the split must be there (else it stops and lists the missing ones). --ref prints how far the new
transcripts are from another ASR json (word error rate of one against the other, finals and all clips): not a WER against the truth,
public_test has none.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import lifemate as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--ref", help="another ASR json of the same split, to print how far apart the two are")
    ap.add_argument("--ids", help="only these sample ids (a file, one per line), e.g. inputs/splits/dev.txt for the train split")
    a = ap.parse_args()
    by_audio = {}
    for line in open(a.jsonl, encoding="utf-8"):
        if line.strip():
            x = json.loads(line)
            by_audio[x["audio"]] = (x.get("text") or "").strip()
    keys = {}
    keep = {l.strip() for l in open(a.ids) if l.strip()} if a.ids else None
    rows = [r for r in L.load_rows(a.data, a.split) if keep is None or r["id"] in keep]
    for r in rows:
        keys[r["audio"]] = f"{r['id']}#final"
        for i, h in enumerate(r.get("history") or []):
            if h["role"] == "user":
                keys[h["audio"]] = f"{r['id']}#h{i}"
    missing = sorted(set(keys) - set(by_audio))
    if missing:
        sys.exit(f"{len(missing)} clips of {a.split} have no transcript in {a.jsonl}, e.g. {missing[:3]}")
    extra = sorted(set(by_audio) - set(keys))
    if a.split == "train":  # a WER against the gold transcripts of the chosen rows
        fin = [r for r in rows]
        print(f"  WER on {len(fin)} final requests against gold: {100 * L._wer([r['audio_text'] for r in fin], [by_audio[r['audio']] for r in fin]):.2f}%")
    text = {keys[p]: by_audio[p] for p in keys}
    empty = sum(1 for t in text.values() if not t)
    meta = {"model": os.path.basename(a.jsonl), "clips": len(text), "seconds": None, "wer_final_raw": None, "source": a.jsonl}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "text": text}, f, ensure_ascii=False, indent=1)
    print(f"{a.jsonl}: {len(text)} clips ({sum(k.endswith('#final') for k in text)} final requests), {empty} empty, {len(extra)} lines not in {a.split} -> {a.out}")
    if a.ref:
        ref = json.load(open(a.ref, encoding="utf-8"))["text"]
        for label, ks in (("final requests", [k for k in text if k.endswith("#final")]), ("all clips", list(text))):
            ks = [k for k in ks if k in ref]
            same = sum(text[k] == ref[k] for k in ks)
            print(f"  against {os.path.basename(a.ref)}, {label}: {len(ks)} clips, identical {same}, word distance {100 * L._wer([ref[k] for k in ks], [text[k] for k in ks]):.1f}%")


if __name__ == "__main__":
    main()
