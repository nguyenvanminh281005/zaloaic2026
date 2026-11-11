"""Turn the texts of tools/synth_gen.py into labelled synthetic train rows.

    python3 tools/synth_build.py build  --gen outputs/synth/s1/gen.jsonl --dir outputs/synth/s1
    python3 tools/synth_build.py select --dir outputs/synth/s1 --a outputs/synth/s1/label_c/preds_gold.jsonl --b outputs/synth/s1/label_gemma/preds_gold.jsonl
    python3 tools/synth_build.py merge  --dirs outputs/synth/synth1 outputs/synth/synth2 --out outputs/synth/synth12

build: writes <dir>/data/train/ in the layout of data/train, so lifemate.py, sft/build_data.py and the scorer work on it unchanged:
  train.jsonl = every real train row + one row per synthetic text (id "<src>__p<k>" for a paraphrase, "<src>__n<k>" for a new request, field "src",
  the source row's context and history, the text as audio_text, no audio); train_tools_catalog.json and zaic_tools link to data/train; every
  train_environment/<id> links to its source's environment, so a synthetic row runs on the initial state of the sample it came from.
  A paraphrase starts with the source's gold label (its meaning is checked in select); a new request starts with an empty label.
  Lists: <dir>/ids_para.txt, ids_new.txt, ids_synth.txt (both). --tag s2 names the rows "<src>__s2p<k>" / "<src>__s2n<k>", so the rows of
  several rounds on the same sources can be merged.

select: two solvers (a = our fine-tuned model, b = the big model) ran the same agent on ids_synth.txt (lifemate.py llm --mode gold). Kept:
  - paraphrase: both solvers end in the source gold's final state (hash_ok in their *_scores.json). Label = the source's gold calls (its exact
    conventions). A paraphrase whose meaning drifted cannot reach that state, so it is dropped.
  - new request (--rule agree, the default): both solvers end in the same final state, neither got stuck. Label = solver a's calls (it follows
    the gold conventions: no extra look-ups, nothing when a condition is false, asking when a detail is missing). On dev, when C and Gemma 4 31B
    agreed (85% of samples on gold text) the state was right 95.7% of the time. --rule hybrid also keeps disagreements with solver b's calls
    (on dev: 82.9 vs 77.9 for C alone, but b does not follow the conventions).
  - new request, --rule strict (the default since round 2): the same final state is not enough, because the state ignores read-only calls,
    questions (sys.ask_missing_info) and free-text fields (message content, titles, notes, places: zaic_tools/utils.py FREE_TEXT_KEYS). So
    on top of it: when solver a's label writes nothing, both solvers must make the same calls (matched like the scorer does: free-text
    arguments by token F1 > 0.6, every other argument exactly); when it writes, both must make the same write calls (same matching), while
    their look-ups may differ (the label keeps solver a's, which follow the gold conventions). In round 1 (agree), 757 of the 1,627 kept new
    requests wrote nothing and 289 of those had different calls from the two solvers.
  --dry prints the report and changes nothing.
  Rewrites the labels in <dir>/data/train/train.jsonl, writes <dir>/ids_keep.txt and a report <dir>/select.txt, and replays every label through
  ToolEnv into <dir>/data/shot_results.json (the tool results sft/build_data.py puts after each learned call).

merge: one data root from several selected rounds (each with its own --tag, so the ids differ): every real train row + the kept synthetic rows
  of each round with their labels, environments linked to the source samples, ids_keep.txt = all kept rows, shot_results.json replayed. Then
  noisy_sft.sh SYNTH=<out name> trains on it like on one round.
"""
import argparse
import collections
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def cmd_build(a):  # noqa: C901
    real = os.path.join(a.data, "train")
    rows = jl(os.path.join(real, "train.jsonl"))
    by_id = {r["id"]: r for r in rows}
    out = os.path.join(a.dir, "data", "train")
    env = os.path.join(out, "train_environment")
    os.makedirs(env, exist_ok=True)
    link(os.path.join(real, "zaic_tools"), os.path.join(out, "zaic_tools"))
    link(os.path.join(real, "train_tools_catalog.json"), os.path.join(out, "train_tools_catalog.json"))
    synth, ids = [], {"para": [], "new": []}
    for g in jl(a.gen):
        src = by_id.get(g["src"])
        if src is None:
            continue
        sid = f"{g['src']}__{a.tag}{'p' if g['kind'] == 'para' else 'n'}{g['k']}"
        row = {**src, "id": sid, "src": g["src"], "audio": None, "audio_text": g["text"], "synth_kind": g["kind"], "synth_sub": g.get("sub", ""),
               "label": src["label"] if g["kind"] == "para" else {"tool_calls": []}}
        synth.append(row)
        ids[g["kind"]].append(sid)
    with open(os.path.join(out, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in rows + synth:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in rows:
        link(os.path.join(real, "train_environment", r["id"]), os.path.join(env, r["id"]))
    for r in synth:
        link(os.path.join(real, "train_environment", r["src"]), os.path.join(env, r["id"]))
    for name, xs in (("para", ids["para"]), ("new", ids["new"]), ("synth", ids["para"] + ids["new"])):
        open(os.path.join(a.dir, f"ids_{name}.txt"), "w").write("\n".join(xs) + ("\n" if xs else ""))
    srcs = {r["src"] for r in synth}
    print(f"[synth build] {len(synth)} synthetic rows ({len(ids['para'])} paraphrases, {len(ids['new'])} new requests) from {len(srcs)} sources "
          f"+ {len(rows)} real rows -> {out}")


def preds(path):
    sc = path.replace(".jsonl", "_scores.json")
    p = {r["id"]: r for r in jl(path)}
    s = {x["id"]: x for x in json.load(open(sc))["per_sample"]} if os.path.exists(sc) else {}
    return p, s


def matcher(catalog):
    """same_calls(x, y): the two lists of calls match one to one, the way the scorer matches a call with a gold call; writes(x): the write calls."""
    sys.path.insert(0, ROOT)
    import lifemate as L  # noqa: E402
    tools = {t["name"]: t for app in json.load(open(catalog, encoding="utf-8"))["apps"] for t in app["tools"]}

    def fuzzy(name):
        props = (tools.get(name, {}).get("parameters") or {}).get("properties", {})
        return L.FREE_TEXT_KEYS | {k for k, v in props.items() if v.get("x-match") == "fuzzy"}

    def same_calls(x, y):
        if len(x) != len(y):
            return False
        left = list(y)
        for c in x:
            hit = next((i for i, d in enumerate(left) if L.call_match(c, d, fuzzy(c.get("name")))), None)
            if hit is None:
                return False
            left.pop(hit)
        return True

    def writes(x):
        return [c for c in x if tools.get(c.get("name"), {}).get("kind") == "write"]

    return same_calls, writes


def cmd_select(a):
    root = os.path.join(a.dir, "data")
    path = os.path.join(root, "train", "train.jsonl")
    rows = jl(path)
    pa, sa = preds(a.a)
    pb, sb = preds(a.b)
    same_calls, writes = matcher(a.catalog) if a.rule == "strict" else (None, None)
    keep, why = [], collections.Counter()
    by_sub = collections.defaultdict(collections.Counter)
    new_label = {}
    for r in rows:
        if not r.get("src"):
            continue
        sid, kind = r["id"], r["synth_kind"]
        if sid not in pa or sid not in pb:
            why[f"{kind}: not run by both"] += 1
            continue
        A, B = pa[sid], pb[sid]
        stuck = A.get("stalled_out") or B.get("stalled_out") or A.get("truncated") or B.get("truncated")
        if kind == "para":
            ok = sa.get(sid, {}).get("hash_ok") and sb.get(sid, {}).get("hash_ok") and not stuck
            why["para: kept (both reach the gold state)" if ok else "para: dropped (meaning drifted or a solver failed)"] += 1
            if ok:
                keep.append(sid)
            continue
        sub = r.get("synth_sub") or "?"
        if stuck:
            why["new: dropped (a solver got stuck or was cut)"] += 1; by_sub[sub]["dropped"] += 1
            continue
        if A["state_hash"] == B["state_hash"] and a.rule == "strict":
            wa = writes(A["tool_calls"])
            ok = same_calls(A["tool_calls"], B["tool_calls"]) if not wa else same_calls(wa, writes(B["tool_calls"]))
            if not ok:
                why["new: dropped (strict: same state, but " + ("the calls differ, nothing written)" if not wa else "the write calls differ)")] += 1
                by_sub[sub]["dropped"] += 1
                continue
        if A["state_hash"] == B["state_hash"]:
            new_label[sid] = A["tool_calls"]; keep.append(sid)
            why["new: kept (same final state)"] += 1; by_sub[sub]["kept"] += 1
        elif a.rule == "hybrid":
            new_label[sid] = B["tool_calls"]; keep.append(sid)
            why["new: kept with solver b's calls (states differ, --rule hybrid)"] += 1; by_sub[sub]["kept (b)"] += 1
        else:
            why["new: dropped (states differ)"] += 1; by_sub[sub]["dropped"] += 1
    labels = collections.Counter()
    by_id = {r["id"]: r for r in rows}
    for sid in keep:
        calls = new_label.get(sid, by_id[sid]["label"]["tool_calls"])
        names = [c["name"] for c in calls]
        labels["empty" if not names else "asks" if "sys.ask_missing_info" in names else f"{min(len(names), 4)}{'+' if len(names) >= 4 else ''} call(s)"] += 1
    lines = [f"select ({a.rule}): solver a = {a.a}, solver b = {a.b}"] + [f"  {k}: {v}" for k, v in sorted(why.items())]
    lines += ["  new requests by assigned kind: " + "; ".join(f"{s} {dict(c)}" for s, c in sorted(by_sub.items()))]
    lines += ["  labels of the kept rows: " + ", ".join(f"{k} {v}" for k, v in sorted(labels.items()))]
    lines += [f"  kept {len(keep)} -> {os.path.join(a.dir, 'ids_keep.txt')}"]
    if a.dry:
        print("\n".join(["(dry run: nothing written)"] + lines))
        return
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in new_label:
                r = {**r, "label": {"tool_calls": new_label[r["id"]]}}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    open(os.path.join(a.dir, "ids_keep.txt"), "w").write("\n".join(keep) + ("\n" if keep else ""))
    open(os.path.join(a.dir, "select.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # the tool results after each learned call (sft/build_data.py --cache), for every row of this data root
    shotcache(root)


def shotcache(root):
    py = os.environ.get("PYTHON", sys.executable)
    subprocess.run([py, os.path.join(ROOT, "lifemate.py"), "shotcache", "--data", root, "--out", os.path.join(root, "shot_results.json")], check=True)


def cmd_merge(a):
    real = os.path.join(a.data, "train")
    rows = jl(os.path.join(real, "train.jsonl"))
    real_ids = {r["id"] for r in rows}
    synth, lines = {}, []
    for d in a.dirs:
        keep = [l.strip() for l in open(os.path.join(d, "ids_keep.txt")) if l.strip()]
        by_id = {r["id"]: r for r in jl(os.path.join(d, "data", "train", "train.jsonl")) if r.get("src")}
        clash = [i for i in keep if i in synth or i in real_ids]
        if clash:
            sys.exit(f"{d}: {len(clash)} kept ids already taken (e.g. {clash[:3]}); build each round with its own --tag")
        missing = [i for i in keep if i not in by_id]
        if missing:
            sys.exit(f"{d}: {len(missing)} kept ids not in its train.jsonl (e.g. {missing[:3]})")
        for i in keep:
            synth[i] = by_id[i]
        kinds = collections.Counter(by_id[i]["synth_kind"] for i in keep)
        lines.append(f"  {d}: {len(keep)} kept rows ({kinds.get('para', 0)} paraphrases, {kinds.get('new', 0)} new requests)")
    out = os.path.join(a.out, "data", "train")
    env = os.path.join(out, "train_environment")
    os.makedirs(env, exist_ok=True)
    link(os.path.join(real, "zaic_tools"), os.path.join(out, "zaic_tools"))
    link(os.path.join(real, "train_tools_catalog.json"), os.path.join(out, "train_tools_catalog.json"))
    with open(os.path.join(out, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in rows + list(synth.values()):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in rows:
        link(os.path.join(real, "train_environment", r["id"]), os.path.join(env, r["id"]))
    for i, r in synth.items():
        link(os.path.join(real, "train_environment", r["src"]), os.path.join(env, i))
    open(os.path.join(a.out, "ids_keep.txt"), "w").write("\n".join(synth) + ("\n" if synth else ""))
    lines = [f"merge -> {a.out}: {len(rows)} real rows + {len(synth)} synthetic rows from {len(a.dirs)} rounds"] + lines
    open(os.path.join(a.out, "merge.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    shotcache(os.path.join(a.out, "data"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gen", required=True); b.add_argument("--dir", required=True); b.add_argument("--data", default=os.path.join(ROOT, "data"))
    b.add_argument("--tag", default="", help="id prefix of this round's rows: <src>__<tag>p0 (round 1 used none)")
    s = sub.add_parser("select")
    s.add_argument("--dir", required=True); s.add_argument("--a", required=True, help="preds of our model (labels come from it)")
    s.add_argument("--b", required=True, help="preds of the big model (the check)")
    s.add_argument("--rule", choices=["strict", "agree", "hybrid"], default="strict", help="round 1 used agree")
    s.add_argument("--catalog", default=os.path.join(ROOT, "data", "train", "train_tools_catalog.json"), help="tool kinds and fuzzy parameters (strict)")
    s.add_argument("--dry", action="store_true", help="print the report only")
    m = sub.add_parser("merge")
    m.add_argument("--dirs", nargs="+", required=True); m.add_argument("--out", required=True); m.add_argument("--data", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    {"build": cmd_build, "select": cmd_select, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
