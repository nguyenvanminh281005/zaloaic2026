"""Synthetic requests written by an LLM (Gemma 4 31B served by vLLM on this machine) from TRAIN samples only: for each source sample, paraphrases of
its last request and new requests in the same situation. Labels come later (tools/synth_build.py select). Development only, never at inference.

    python3 tools/synth_gen.py --ids inputs/splits/sft_train.txt --url http://127.0.0.1:62557/v1 --model gemma-4-31b --out outputs/synth/s1/gen.jsonl

What the LLM sees for a source sample: the time, the user's profile, the installed apps with their tools and parameters, the conversation so far
(user turns, assistant replies, the tools it called and short results), the last request and what the assistant did for it (the gold calls with
the results the simulator returns for them, inputs/shot_results.json). It never sees state.json; everything shown comes from the train row and
from replaying its gold calls. Each new request gets an assigned kind (simple action, multi-step, missing detail, conditional, back-reference)
so the set covers the cases the gold conventions care about.

Output, one line per text: {"src", "kind": "para"|"new", "k", "sub" (the assigned kind of a new request), "text"}. Failed or unparsable answers
are logged in <out>.errors.jsonl. An existing output is resumed: sources already in it are skipped.

A second round on the same sources: --seed 1 (other sampling), --avoid outputs/synth/synth1/gen.jsonl (the texts already written for a source are
shown to the model as "do not repeat" and exact repeats are dropped), --kinds "multi:2,text:2,time:2,money:2,cond:1,missing:1,simple:1,back:1"
(weights; each new request of a source gets a different kind, drawn by weight among the kinds that fit its installed apps: money needs banking,
ewallet or bill_payment, text an app that sends or writes text, time an app that takes a time; back needs a conversation). Without --kinds the
first round's choice is kept (simple, multi, missing, cond, back, equal chances).
"""
import argparse
import datetime as dt
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEEKDAY = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
KINDS = {
    "simple": "one simple action with every detail it needs",
    "multi": "two or three steps: something must be looked up first, then acted on with the result",
    "missing": "a request that leaves out a detail the action needs (an amount, a time, which person or item...), so the assistant would have to ask",
    "cond": "a conditional the assistant can check with a tool (\"nếu ... thì ..., không thì ...\")",
    "back": "a follow-up that refers back to something in the conversation or in a result above (\"cái đó\", \"người lúc nãy\", \"cái sớm nhất\")",
    # second round: the kinds where the fine-tuned model still loses points on dev (wrong accounts / amounts in transfers, times, dictated words)
    "money": "a money task with exact details (an amount said in words, which account or wallet to pay from, to whom or which bill), e.g. two "
             "transfers, or a transfer after checking a balance, a bill or a beneficiary list",
    "time": "an action at a time said the way people speak (\"tám giờ kém mười lăm tối mai\", \"bốn mươi lăm phút nữa\", \"thứ Sáu tuần sau lúc "
            "chín rưỡi\", \"trưa nay\"), so the assistant has to work out the exact date and time",
    "text": "a message, e-mail, note, task, reminder or event whose words the user dictates (\"nhắn cho ... là ...\", \"ghi chú lại là ...\", "
            "\"nhắc mình ...\"), so the assistant has to copy those words",
}
# a kind is offered only when an installed app can carry it out
KIND_APPS = {
    "money": {"banking", "ewallet", "bill_payment"},
    "text": {"sms", "chat_ott", "email", "notes", "reminders", "tasks", "calendar"},
    "time": {"reminders", "alarm", "calendar", "tasks", "ride_hailing", "video_meeting", "appliances", "home_automation", "learning"},
}

SYSTEM = ("You write training data for a Vietnamese voice assistant that controls the user's phone apps through tools. "
          "You write what the USER says, never the assistant's answer.")

TASK = """TASK
Write {n_para} paraphrase(s) of the LAST REQUEST and {n_new} new request(s) for this same situation, as the user would SAY them out loud.

Paraphrase rules: exactly the same request with the same meaning and the same details (names, amounts, times, dates, places, conditions, which
items); only the wording changes. Do not add, drop or resolve anything: if the original is vague or leaves something out, the paraphrase is just
as vague. Keep the same language level (if the original says "mai", do not turn it into a date).

New request rules: a different, realistic task in the same situation{conv_rule}. Use only the installed apps. Refer to people, events, devices or
items that appear above, or to new ones the assistant would have to look up. Kinds wanted, in this order:
{kinds}

Style for every text: natural spoken Vietnamese as transcribed from speech, casual and short (one or two sentences); it may start with "Ờ", "À",
"Em ơi", "Trợ lý ơi", "Ừ thế" and end with "nhé", "nha", "giúp mình", "với"; numbers, money and times are often said in words ("tám giờ rưỡi",
"hai trăm nghìn", "mười lăm phút nữa"); people are called the way the user would ("anh Tuấn", "mẹ", "Lan bên kế toán"). No emoji, no quotes,
no explanations.

Answer with JSON only: {{"paraphrases": ["..."], "new": ["..."]}}"""


def short(obj, n):
    s = json.dumps(obj, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "…"


def tools_block(row, cat):
    lines = []
    for app, a in sorted((row["context"].get("installed_apps") or {}).items()):
        for t in a.get("tools", []):
            spec = cat.get(t)
            if not spec:
                continue
            props = (spec.get("parameters") or {}).get("properties", {})
            req = set((spec.get("parameters") or {}).get("required", []))
            args = ", ".join(k + ("*" if k in req else "") for k in props)
            lines.append(f"  - {t}({args}): {spec.get('description', '')[:110]}")
    return "\n".join(lines)


def prompt(row, cat, results, n_para, n_new, kinds, avoid=()):
    ctx = row["context"]
    now = ctx.get("current_time", "")
    try:
        day = WEEKDAY[dt.datetime.fromisoformat(now).weekday()]
    except ValueError:
        day = ""
    prof = ctx.get("user_profile") or {}
    conv = []
    for h in row.get("history") or []:
        if h["role"] == "user":
            conv.append(f"  user: {h.get('audio_text', '')}")
        else:
            calls = "; ".join(f"{c['name']} {short(c.get('arguments') or {}, 120)} -> {short(r, 260)}"
                              for c, r in zip(h.get("tool_calls") or [], h.get("tool_results") or []))
            conv.append(f"  assistant: {h.get('text', '')}" + (f"   [tools: {calls}]" if calls else ""))
    gold = row["label"]["tool_calls"]
    did = "\n".join(f"  {i + 1}. {c['name']} {short(c.get('arguments') or {}, 200)} -> {short(r, 300)}" for i, (c, r) in enumerate(zip(gold, results))) \
        or "  (no tool call: nothing to do, or the request could not be carried out)"
    kind_lines = "\n".join(f"  {i + 1}. {KINDS[k]}" for i, k in enumerate(kinds)) or "  (none)"
    return (f"SITUATION\n- Now: {now} ({day})\n- User: {prof.get('name', '')}; home: {prof.get('home_address', '')}; work: {prof.get('work_address', '')}; "
            f"city: {prof.get('city', '')}\n- Installed apps and their tools (* = required parameter):\n{tools_block(row, cat)}\n\n"
            f"CONVERSATION SO FAR\n{chr(10).join(conv) if conv else '  (none: the last request starts the conversation)'}\n\n"
            f"LAST REQUEST (what the user said): {row.get('audio_text', '')}\n"
            f"WHAT THE ASSISTANT DID FOR IT (tool calls and results):\n{did}\n\n"
            + ("ALREADY WRITTEN FOR THIS SITUATION (write different requests, not rewordings of these):\n" + "\n".join(f"  - {t}" for t in avoid) + "\n\n"
               if avoid else "")
            + TASK.format(n_para=n_para, n_new=n_new, kinds=kind_lines,
                          conv_rule=" (it continues the same conversation, after the last request was handled)" if conv else ""))


def post(url, body, timeout):
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def parse(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    i, j = text.find("{"), text.rfind("}")
    obj = json.loads(text[i:j + 1])
    return [str(x).strip() for x in obj.get("paraphrases") or []], [str(x).strip() for x in obj.get("new") or []]


def clean(t):
    t = t.strip().strip('"“”').strip()
    return t if 3 <= len(t) <= 400 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--ids", required=True, help="source train ids, one per line (never dev ids when the result is measured on dev)")
    ap.add_argument("--cache", default=os.path.join(ROOT, "inputs", "shot_results.json"), help="results of the gold calls (lifemate.py shotcache)")
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--n_para", type=int, default=1); ap.add_argument("--n_new", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.9); ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=700); ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--kinds", default="", help='weights of the kinds of new requests, e.g. "multi:2,text:2,time:2,money:2,cond:1,missing:1,simple:1,back:1" '
                    "(empty: the first round's equal choice among simple, multi, missing, cond, back)")
    ap.add_argument("--avoid", nargs="*", default=[], help="gen.jsonl files of earlier rounds: their texts for a source are shown as already written "
                    "and exact repeats are dropped")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = {}
    for l in open(os.path.join(a.data, "train", "train.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        rows[r["id"]] = r
    cat = {t["name"]: t for app in json.load(open(os.path.join(a.data, "train", "train_tools_catalog.json"), encoding="utf-8"))["apps"] for t in app["tools"]}
    cache = json.load(open(a.cache, encoding="utf-8"))
    weights = {}
    for part in filter(None, (x.strip() for x in a.kinds.split(","))):
        k, _, w = part.partition(":")
        if k not in KINDS:
            sys.exit(f"--kinds: unknown kind {k!r} (known: {', '.join(KINDS)})")
        weights[k] = float(w or 1)
    avoid = {}
    for f in a.avoid:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                g = json.loads(l)
                avoid.setdefault(g["src"], []).append(g["text"])
    ids = [l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()]
    if a.limit:
        ids = ids[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["src"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [i for i in ids if i not in done]
    print(f"[synth gen] {len(ids)} sources, {len(done & set(ids))} already in {a.out}, {len(todo)} to write "
          f"({a.n_para} paraphrase(s) + {a.n_new} new request(s) each)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    lock, stats, t0 = threading.Lock(), {"ok": 0, "err": 0, "texts": 0}, time.time()
    fout, ferr = open(a.out, "a", encoding="utf-8"), open(a.out + ".errors.jsonl", "a", encoding="utf-8")

    def one(sid):
        row = rows[sid]
        rng = random.Random(f"{a.seed}:{sid}")
        if weights:  # weighted draw without replacement among the kinds this source's apps can carry out
            apps = set((row["context"].get("installed_apps") or {}))
            ok = {k: w for k, w in weights.items() if w > 0 and (k != "back" or row.get("history")) and (k not in KIND_APPS or apps & KIND_APPS[k])}
            kinds = []
            while len(kinds) < a.n_new and ok:
                k = rng.choices(list(ok), weights=list(ok.values()))[0]
                kinds.append(k); ok.pop(k)
            kinds = (kinds * a.n_new)[:a.n_new] if kinds else []
        else:
            pool = ["simple", "multi", "missing", "cond"] + (["back"] if row.get("history") else [])
            rng.shuffle(pool)
            kinds = (pool * a.n_new)[:a.n_new]
        seen_before = avoid.get(sid, [])
        body = {"model": a.model, "temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens, "seed": rng.randrange(1 << 30),
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(row, cat, cache.get(sid, []), a.n_para, a.n_new, kinds, seen_before)}],
                "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
        err = None
        for attempt in range(4):
            try:
                r = post(a.url, body, a.timeout)
                text = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                paras, news = parse(text)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code == 400 and "response_format" in body:  # a server without JSON mode: ask without it
                    body.pop("response_format"); continue
                err = f"HTTP {e.code}: {detail}"
            except Exception as e:  # noqa: BLE001 (network trouble or an answer that is not the JSON asked for)
                err = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
        else:
            with lock:
                stats["err"] += 1
                ferr.write(json.dumps({"src": sid, "error": err}, ensure_ascii=False) + "\n"); ferr.flush()
            return
        orig = row.get("audio_text", "").strip().lower()
        out, seen = [], {t.strip().lower() for t in seen_before}
        for kind, texts, subs in (("para", paras[:a.n_para], [""] * a.n_para), ("new", news[:a.n_new], kinds)):
            for k, (t, sub) in enumerate(zip(texts, subs)):
                t = clean(t)
                if not t or t.lower() in seen or t.lower() == orig:
                    continue
                seen.add(t.lower())
                out.append({"src": sid, "kind": kind, "k": k, "sub": sub, "text": t})
        with lock:
            stats["ok"] += 1; stats["texts"] += len(out)
            for o in out:
                fout.write(json.dumps(o, ensure_ascii=False) + "\n")
            fout.flush()
            n = stats["ok"] + stats["err"]
            if n % 50 == 0 or n == len(todo):
                print(f"  [synth gen] {n}/{len(todo)} sources, {stats['texts']} texts, {stats['err']} failed, {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
        list(ex.map(one, todo))
    print(f"[synth gen] done: {stats['ok']} sources answered, {stats['err']} failed (see {a.out}.errors.jsonl), {stats['texts']} texts -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
