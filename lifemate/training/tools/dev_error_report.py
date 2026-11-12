"""Static HTML report of the failed dev samples of one run: counts, points lost per error type, per cause (ASR or LLM), per category and
app, and every failed case. Competition data inside: keep it local, never publish it.

    python3 tools/dev_error_report.py                     # v6_synth1, D_e8_tta + guards (dev 73.19), gold-text run of the same model
    python3 tools/dev_error_report.py --asr_run outputs/asrgap_<m>_asr_<tag> --asr_file inputs/asr_dev_<tag>.json --name "..." --out ...

Inputs: --asr_run (preds_asr.jsonl + preds_asr_scores.json: the run on ASR text), --gold_run (preds_gold.jsonl + preds_gold_scores.json:
the same model on the gold transcripts), --asr_file (the transcripts, for the history turns and the word error rate).
Points lost = sum of (1 - score) over the samples / n x 100, so the types add up to 100 - score.
Cause: ASR = the gold-text run scores higher on that sample (the transcript is to blame), LLM = it scores the same or lower (wrong even on
clean text). The gold-text run may differ from the ASR run in the guards (the default pair: ASR run with time/money guards, gold run without).
Error type (one per sample, first that applies): nothing done, acted when nothing was needed, should have asked, asked needlessly, wrong
write tool (swapped / missing / extra), wrong write argument (by kind: time, id, amount/number, other), write differing only in free text
(scored by token F1), question right but its argument wrong, missing/extra read calls, read call with other arguments. The score counts
matched calls, so a call that reaches the same state with other arguments (phone_number instead of contact_id) still loses its points.
"""
import argparse
import collections
import difflib
import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREE = {"address", "body", "content", "dropoff", "expression", "label", "location", "name", "note", "pickup", "subject", "title"}
TIME_RE = re.compile(r"(time|date|start|end|at|when|deadline|due|until|from|to)$|^(time|date|start|end)")


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def kinds_of(path):
    k = {"sys.ask_missing_info": "ask"}
    for app in json.load(open(path, encoding="utf-8"))["apps"]:
        for t in app["tools"]:
            k[t["name"]] = t.get("kind", "read")
    return k


def words(s):
    return re.sub(r"[^\w\s]", " ", (s or "").lower()).split()


def wer(gold, hyp):
    a, b = words(gold), words(hyp)
    s = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for o, i1, i2, j1, j2 in s.get_opcodes() if o != "equal") / max(1, len(a))


def word_diff(gold, hyp):
    """gold words with the ASR's changes: <del> gold, <ins> ASR."""
    a, b = (gold or "").split(), (hyp or "").split()
    na, nb = [w.lower().strip(".,?!;:") for w in a], [w.lower().strip(".,?!;:") for w in b]
    out = []
    for o, i1, i2, j1, j2 in difflib.SequenceMatcher(None, na, nb, autojunk=False).get_opcodes():
        if o == "equal":
            out.append(html.escape(" ".join(b[j1:j2])))
        else:
            if i2 > i1:
                out.append(f"<del>{html.escape(' '.join(a[i1:i2]))}</del>")
            if j2 > j1:
                out.append(f"<ins>{html.escape(' '.join(b[j1:j2]))}</ins>")
    return " ".join(out)


def arg_kind(key, val):
    if key in FREE:
        return "văn bản tự do"
    if key == "id" or key.endswith("_id") or key.endswith("_ids"):
        return "ID / đối tượng"
    if TIME_RE.search(key) or (isinstance(val, str) and re.match(r"\d{4}-\d\d-\d\d", val)):
        return "thời gian / ngày"
    if isinstance(val, (int, float)) and not isinstance(val, bool) or key in ("amount", "value", "quantity", "level", "brightness", "temperature"):
        return "số / số tiền"
    return "tham số khác"


def canon(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def diff_calls(pred, gold, kinds):
    """What differs between two call lists: missing/extra tools (by name, multiset), and for tools on both sides the argument keys that differ."""
    pn = collections.Counter(c["name"] for c in pred)
    gn = collections.Counter(c["name"] for c in gold)
    missing = list((gn - pn).elements())
    extra = list((pn - gn).elements())
    args = []  # (tool, key, gold value, pred value)
    pool = collections.defaultdict(list)
    for c in pred:
        pool[c["name"]].append(c.get("arguments") or {})
    for c in gold:
        if not pool[c["name"]]:
            continue
        ga = c.get("arguments") or {}
        # the pred call of this name with the fewest differing keys
        best = min(pool[c["name"]], key=lambda pa: sum(canon(pa.get(k)) != canon(ga.get(k)) for k in set(pa) | set(ga)))
        pool[c["name"]].remove(best)
        for k in sorted(set(best) | set(ga)):
            if canon(best.get(k)) != canon(ga.get(k)):
                args.append((c["name"], k, ga.get(k), best.get(k)))
    w = lambda xs: [x for x in xs if kinds.get(x) == "write"]
    return {"missing": missing, "extra": extra, "args": args, "missing_w": w(missing), "extra_w": w(extra),
            "args_w": [x for x in args if kinds.get(x[0]) == "write"]}


def classify(pred, gold, s, kinds):
    if s["score"] >= 1 - 1e-9:
        return "ok", None
    pn, gn = [c["name"] for c in pred], [c["name"] for c in gold]
    d = diff_calls(pred, gold, kinds)
    if gold and not pred:
        return "Không làm gì (bỏ trống)", d
    if not gold and pred:
        return "Làm khi không cần (gold rỗng)", d
    g_ask, p_ask = "sys.ask_missing_info" in gn, "sys.ask_missing_info" in pn
    if g_ask and not p_ask:
        return "Đáng lẽ hỏi lại, lại tự làm", d
    if p_ask and not g_ask:
        return "Hỏi lại thừa", d
    if d["missing_w"] and d["extra_w"]:
        return "Ghi nhầm tool (đổi tool)", d
    if d["missing_w"]:
        return "Thiếu lệnh ghi", d
    if d["extra_w"]:
        return "Thừa lệnh ghi", d
    hard = [(t, k, gv, pv) for t, k, gv, pv in d["args_w"] if k not in FREE]
    if hard:
        k = collections.Counter(arg_kind(key, gv if gv is not None else pv) for t, key, gv, pv in hard).most_common(1)[0][0]
        return f"Ghi sai tham số: {k}", d
    if d["args_w"]:
        return "Ghi lệch văn bản tự do (nội dung, tiêu đề, địa điểm)", d
    if g_ask and p_ask and d["args"] and all(t == "sys.ask_missing_info" for t, *_ in d["args"]):
        return "Hỏi đúng nhưng hỏi sai chỗ/tham số", d
    if d["missing"] or d["extra"]:
        return "Thừa/thiếu lệnh đọc", d
    if d["args"]:
        return "Lệnh đọc sai tham số", d
    return "Khác (khớp tên và tham số nhưng sai trạng thái)", d


def apps_of(calls, kinds):
    w = [c["name"].split(".")[0] for c in calls if kinds.get(c["name"]) == "write"]
    w = w or [c["name"].split(".")[0] for c in calls] or ["(gold rỗng)"]
    return ["sys (hỏi lại)" if x == "sys" else x for x in w]


def fmt_calls(cs):
    if not cs:
        return "<i>(không gọi gì)</i>"
    return "<br>".join(f"<code>{html.escape(c['name'])}</code> {html.escape(json.dumps(c.get('arguments') or {}, ensure_ascii=False))}" for c in cs)


def table(head, rows, cls=""):
    h = "".join(f"<th>{html.escape(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def bar(v, vmax):
    return f'<span class="bar" style="width:{0 if vmax <= 0 else 100 * v / vmax:.0f}%"></span>'


def main():  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr_run", default=os.path.join(ROOT, "outputs/vote_v6_synth1/D_e8_tta_g"))
    ap.add_argument("--gold_run", default=os.path.join(ROOT, "outputs/asrgap_v6_synth1_lam1.0_medium_holdout"))
    ap.add_argument("--asr_file", default=os.path.join(ROOT, "inputs/asr_dev_D_e8_tta.json"))
    ap.add_argument("--name", default="v6_synth1 + ASR D_e8_tta + guards (dev 300)")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs/dev_errors_v6_D_e8_tta.html"))
    a = ap.parse_args()

    kinds = kinds_of(os.path.join(a.data, "train/train_tools_catalog.json"))
    rows = {r["id"]: r for r in jl(os.path.join(a.data, "train/train.jsonl"))}
    asr = json.load(open(a.asr_file, encoding="utf-8"))["text"]
    sa = {s["id"]: s for s in json.load(open(os.path.join(a.asr_run, "preds_asr_scores.json")))["per_sample"]}
    sg = {s["id"]: s for s in json.load(open(os.path.join(a.gold_run, "preds_gold_scores.json")))["per_sample"]}
    pa = {p["id"]: p for p in jl(os.path.join(a.asr_run, "preds_asr.jsonl"))}
    pg = {p["id"]: p for p in jl(os.path.join(a.gold_run, "preds_gold.jsonl"))}
    ids = sorted(sa)
    n = len(ids)

    S = []
    for sid in ids:
        r, A = rows[sid], sa[sid]
        G = sg.get(sid, {"score": float("nan"), "hash_ok": False})
        gold = r["label"]["tool_calls"]
        t, d = classify(pa[sid]["tool_calls"], gold, A, kinds)
        tg, _ = classify(pg[sid]["tool_calls"], gold, G, kinds) if sid in pg else ("?", None)
        at = pa[sid].get("transcript") or asr.get(f"{sid}#final", "")
        hw = [wer(h.get("audio_text", ""), asr.get(f"{sid}#h{i}", h.get("audio_text", ""))) for i, h in enumerate(r["history"]) if h["role"] == "user"]
        cause = "ok" if t == "ok" else ("ASR" if G["score"] > A["score"] + 1e-9 else "LLM")
        S.append({"id": sid, "row": r, "A": A, "G": G, "type": t, "tg": tg, "d": d, "cause": cause, "at": at,
                  "wer": wer(r["audio_text"], at), "hwer": max(hw) if hw else 0.0, "gold": gold,
                  "pred": pa[sid]["tool_calls"], "predg": pg.get(sid, {}).get("tool_calls", []), "p": pa[sid]})
    lost = lambda xs: sum(1 - x["A"]["score"] for x in xs) / n * 100
    fails = [x for x in S if x["type"] != "ok"]
    score = 100 * sum(x["A"]["score"] for x in S) / n
    gscore = 100 * sum(x["G"]["score"] for x in S) / n
    by_cause = collections.defaultdict(list)
    for x in fails:
        by_cause[x["cause"]].append(x)

    parts = []
    # ---- overview
    perfect = sum(x["A"]["score"] >= 1 - 1e-9 for x in S)
    partial = sum(0 < x["A"]["score"] < 1 - 1e-9 for x in S)
    zero = sum(x["A"]["score"] <= 1e-9 for x in S)
    fixed_by_gold = sum(1 for x in fails if x["G"]["score"] >= 1 - 1e-9)
    broke_by_asr = sum(1 for x in S if x["G"]["score"] > x["A"]["score"] + 1e-9)
    helped_by_asr = sum(1 for x in S if x["A"]["score"] > x["G"]["score"] + 1e-9)
    parts.append(f"""<section><h2>Tổng quan</h2>
<div class="kpis">
<div class="kpi"><b>{score:.2f}</b><span>điểm dev (ASR)</span></div>
<div class="kpi"><b>{gscore:.2f}</b><span>cùng model, transcript gold</span></div>
<div class="kpi"><b>{len(fails)}</b><span>mẫu sai / {n} ({perfect} đúng hẳn, {partial} đúng một phần, {zero} điểm 0)</span></div>
<div class="kpi"><b>{100 - score:.1f}</b><span>điểm mất, chia theo lỗi bên dưới</span></div>
</div>
<p>Nguyên nhân: <b>ASR</b> = bản chạy trên transcript gold được điểm cao hơn ở mẫu đó; <b>LLM</b> = transcript gold cũng không cứu được.
ASR làm tụt {broke_by_asr} mẫu và (do may mắn hoặc guards) làm tăng {helped_by_asr} mẫu; {fixed_by_gold} mẫu sai sẽ đúng hẳn nếu ASR hoàn hảo.</p>
{table(["Nguyên nhân", "Số mẫu", "Điểm mất", ""], [[c, len(by_cause[c]), f"{lost(by_cause[c]):.2f}", bar(lost(by_cause[c]), 100 - score)] for c in ("LLM", "ASR")])}
</section>""")

    # ---- by type
    by_type = collections.defaultdict(list)
    for x in fails:
        by_type[x["type"]].append(x)
    order = sorted(by_type, key=lambda t: -lost(by_type[t]))
    mx = max(lost(v) for v in by_type.values())
    rows_t = []
    for t in order:
        xs = by_type[t]
        nl = sum(x["cause"] == "LLM" for x in xs)
        rows_t.append([f'<a href="#t{order.index(t)}">{html.escape(t)}</a>', len(xs), f"{lost(xs):.2f}", bar(lost(xs), mx), nl, len(xs) - nl,
                       f"{sum(x['A']['score'] for x in xs) / len(xs):.2f}"])
    parts.append(f"""<section><h2>Theo kiểu lỗi</h2><p>Mỗi mẫu sai một kiểu (kiểu đầu tiên khớp, theo thứ tự trong docstring của script).</p>
{table(["Kiểu lỗi", "Số mẫu", "Điểm mất", "", "do LLM", "do ASR", "điểm TB của mẫu"], rows_t)}</section>""")

    # ---- wrong write arguments: which keys
    argc = collections.Counter()
    argk = collections.Counter()
    for x in fails:
        if x["d"] and not x["A"]["hash_ok"]:
            for t, k, gv, pv in x["d"]["args_w"]:
                argc[arg_kind(k, gv if gv is not None else pv)] += 1
                argk[f"{t}.{k}"] += 1
    if argc:
        parts.append(f"""<section><h2>Tham số ghi bị sai</h2><p>Đếm từng tham số khác gold trong các lệnh ghi ở mẫu sai trạng thái (một mẫu có thể có nhiều).</p>
<div class="two">{table(["Loại tham số", "Lần"], [[html.escape(k), v] for k, v in argc.most_common()])}
{table(["Tool.tham số", "Lần"], [[f"<code>{html.escape(k)}</code>", v] for k, v in argk.most_common(15)])}</div></section>""")

    # ---- tools missing / extra
    mc, ec = collections.Counter(), collections.Counter()
    for x in fails:
        if x["d"]:
            mc.update(x["d"]["missing"])
            ec.update(x["d"]["extra"])
    parts.append(f"""<section><h2>Tool bị thiếu / thừa</h2><p>Trong các mẫu sai, so tên lời gọi với gold (đếm theo số lần).</p>
<div class="two">{table(["Thiếu (gold có, model không gọi)", "Lần"], [[f"<code>{html.escape(k)}</code> <small>{kinds.get(k, '')}</small>", v] for k, v in mc.most_common(15)])}
{table(["Thừa (model gọi, gold không có)", "Lần"], [[f"<code>{html.escape(k)}</code> <small>{kinds.get(k, '')}</small>", v] for k, v in ec.most_common(15)])}</div></section>""")

    # ---- categories
    def cat_rows(groups):
        out = []
        for name, xs in groups:
            if not xs:
                continue
            f = [x for x in xs if x["type"] != "ok"]
            out.append([html.escape(name), len(xs), f"{100 * sum(x['A']['score'] for x in xs) / len(xs):.1f}",
                        f"{100 * sum(x['G']['score'] for x in xs) / len(xs):.1f}", len(f), f"{lost(xs):.2f}"])
        return out
    ng = lambda x: len(x["gold"])
    groups = [("có điều kiện (nếu...)", [x for x in S if x["A"].get("conditional")]),
              ("không điều kiện", [x for x in S if not x["A"].get("conditional")]),
              ("có history", [x for x in S if x["row"]["history"]]), ("không history", [x for x in S if not x["row"]["history"]]),
              ("gold có hỏi lại", [x for x in S if x["A"].get("ask")]),
              ("gold rỗng", [x for x in S if not x["gold"]]),
              ("gold 1 lời gọi", [x for x in S if ng(x) == 1]), ("gold 2–3 lời gọi", [x for x in S if 2 <= ng(x) <= 3]),
              ("gold ≥ 4 lời gọi", [x for x in S if ng(x) >= 4]),
              ("WER câu cuối = 0", [x for x in S if x["wer"] == 0]), ("WER 0–10%", [x for x in S if 0 < x["wer"] <= 0.10]),
              ("WER 10–25%", [x for x in S if 0.10 < x["wer"] <= 0.25]), ("WER > 25%", [x for x in S if x["wer"] > 0.25])]
    parts.append(f"""<section><h2>Theo nhóm mẫu</h2><p>Điểm trên ASR và trên gold của cùng nhóm; "điểm mất" tính trên cả 300 mẫu (cộng các nhóm loại trừ nhau ra tổng).</p>
{table(["Nhóm", "Số mẫu", "Điểm (ASR)", "Điểm (gold)", "Sai", "Điểm mất"], cat_rows(groups))}</section>""")

    # ---- by app
    app_groups = collections.defaultdict(list)
    for x in S:
        for ap_ in sorted(set(apps_of(x["gold"], kinds))):
            app_groups[ap_].append(x)
    ar = sorted(((k, v) for k, v in app_groups.items()), key=lambda kv: -lost(kv[1]))
    parts.append(f"""<section><h2>Theo app (app của lệnh ghi trong gold)</h2><p>Một mẫu thuộc mọi app nó ghi vào, nên cột điểm mất không cộng ra tổng.</p>
{table(["App", "Số mẫu", "Điểm (ASR)", "Điểm (gold)", "Sai", "Điểm mất"], cat_rows(ar[:25]))}</section>""")

    # ---- cases
    cases = []
    for t in order:
        xs = sorted(by_type[t], key=lambda x: (x["cause"], x["A"]["score"]))
        items = []
        for x in xs:
            r, d = x["row"], x["d"]
            hist = []
            for i, h in enumerate(r["history"]):
                if h["role"] == "user":
                    hist.append(f"<div class='hu'>👤 {word_diff(h.get('audio_text', ''), asr.get(f'{x['id']}#h{i}', h.get('audio_text', '')))}</div>")
                else:
                    c = ", ".join(c["name"] for c in h.get("tool_calls") or [])
                    hist.append(f"<div class='ha'>🤖 {html.escape(h.get('text', '') or '')}{f' <code>{html.escape(c)}</code>' if c else ''}</div>")
            note = []
            if d:
                if d["missing"]:
                    note.append("thiếu: " + ", ".join(f"<code>{html.escape(m)}</code>" for m in d["missing"]))
                if d["extra"]:
                    note.append("thừa: " + ", ".join(f"<code>{html.escape(m)}</code>" for m in d["extra"]))
                for tl, k, gv, pv in d["args"][:6]:
                    note.append(f"<code>{html.escape(tl)}.{html.escape(k)}</code>: gold <b>{html.escape(json.dumps(gv, ensure_ascii=False))}</b> / model <b>{html.escape(json.dumps(pv, ensure_ascii=False))}</b>")
            flags = [f for f, on in (("điều kiện", x["A"].get("conditional")), ("history", bool(r["history"])), ("gold hỏi lại", x["A"].get("ask")),
                                     ("kẹt", x["p"].get("stalled_out")), (f"time guard {x['p'].get('time_fixed')}", x["p"].get("time_fixed")),
                                     (f"money guard {x['p'].get('money_fixed')}", x["p"].get("money_fixed"))) if on]
            items.append(f"""<details><summary><span class="c {x['cause']}">{x['cause']}</span> <b>{x['id']}</b> · điểm {x['A']['score']:.2f}
(gold-text {x['G']['score']:.2f}) · WER {100 * x['wer']:.0f}% · {html.escape(r['context'].get('current_time', '')[:16])}{' · ' + ', '.join(html.escape(str(f)) for f in flags) if flags else ''}</summary>
<div class="case">{''.join(hist)}
<div class="q"><b>Câu cuối</b> (gạch = gold, xanh = ASR): {word_diff(r['audio_text'], x['at'])}</div>
<div class="g3"><div><h4>Gold</h4>{fmt_calls(x['gold'])}</div><div><h4>Model (ASR)</h4>{fmt_calls(x['pred'])}</div>
<div><h4>Model (gold text) · {html.escape(x['tg'])}</h4>{fmt_calls(x['predg'])}</div></div>
{('<div class="note">' + '<br>'.join(note) + '</div>') if note else ''}</div></details>""")
        cases.append(f'<h3 id="t{order.index(t)}">{html.escape(t)} — {len(xs)} mẫu, {lost(xs):.2f} điểm</h3>' + "".join(items))
    parts.append("<section><h2>Từng ca sai</h2><p>Nhóm theo kiểu lỗi, trong nhóm xếp LLM trước rồi ASR, điểm thấp trước. Bấm để mở.</p>" + "".join(cases) + "</section>")

    css = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2de;--card:#fff;--acc:#2f6fb2;--asr:#b26b00;--llm:#a23a3a;--ins:#e3f3e6;--insf:#1e6b34;--del:#f8e1e1;--delf:#8a2323}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#171716;--fg:#e8e7e3;--mut:#9b9a94;--line:#33332f;--card:#1f1f1d;--acc:#7fb0e6;--asr:#e0a347;--llm:#e07a7a;--ins:#1f3626;--insf:#9fdcae;--del:#3a2020;--delf:#f0a8a8}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;max-width:1150px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:15px;margin:20px 0 6px}
p,small{color:var(--mut)}code{font:12.5px ui-monospace,monospace}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.kpi b{font-size:24px;display:block}.kpi span{color:var(--mut);font-size:13px}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--card);font-size:14px}th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:600}td:nth-child(n+2){font-variant-numeric:tabular-nums}
.bar{display:inline-block;height:9px;background:var(--acc);border-radius:2px;min-width:2px;max-width:160px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:700px){.two,.g3{grid-template-columns:1fr!important}}
details{background:var(--card);border:1px solid var(--line);border-radius:6px;margin:5px 0;padding:6px 10px}summary{cursor:pointer}
.c{font-size:12px;font-weight:700;padding:1px 6px;border-radius:4px;border:1px solid}.c.ASR{color:var(--asr)}.c.LLM{color:var(--llm)}
.case{margin-top:8px}.hu,.ha{font-size:13.5px;color:var(--mut);margin:2px 0}.q{margin:8px 0}
ins{background:var(--ins);color:var(--insf);text-decoration:none;padding:0 2px}del{background:var(--del);color:var(--delf);padding:0 2px}
.g3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;font-size:13px}.g3 h4{margin:4px 0;font-size:13px;color:var(--mut)}
.note{margin-top:8px;font-size:13px;border-left:3px solid var(--acc);padding-left:8px}"""
    page = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ca lỗi</title><style>{css}</style></head><body>
<h1>Ca lỗi: {html.escape(a.name)}</h1>
<p>Bản chạy ASR: <code>{html.escape(os.path.relpath(a.asr_run, ROOT))}</code> · bản transcript gold: <code>{html.escape(os.path.relpath(a.gold_run, ROOT))}</code>
· transcript: <code>{html.escape(os.path.relpath(a.asr_file, ROOT))}</code>. Dữ liệu cuộc thi: chỉ để xem trên máy, không chia sẻ.</p>
{''.join(parts)}</body></html>"""
    open(a.out, "w", encoding="utf-8").write(page)
    print(f"{n} samples, {len(fails)} failed, score {score:.2f} (gold text {gscore:.2f}) -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)", file=sys.stderr)
    for t in order:
        print(f"  {lost(by_type[t]):5.2f}  {len(by_type[t]):3d}  {t}", file=sys.stderr)


if __name__ == "__main__":
    main()
