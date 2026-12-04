"""Score-level ASR blend: start from the PhoWhisper transcript W, list the regions where an alternative hypothesis
(Gipformer folds, PhoWhisper TTA speeds) disagrees with W, and swap a region when

    dW + beta * dG + gamma * dL > tau

where dW / dG / dL = change in PhoWhisper / Gipformer / LM log-prob caused by the swap. Not a vote: every region is
decided by the models' probabilities of the audio (and of the dialogue, for the LM).
Dev (942 clips, PhoWhisper soup + TTA7 = 6.19% WER): Gipformer 5.14, + TTA candidates 4.95, + LM 4.63 (base Qwen3.5-4B and the SFT agent LLM alike).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lifemate.asr import number_words
from lifemate.asr.text import _SPELLING, _tone_key

TOK = re.compile(r"\d+(?:[.,]\d{3}\b)*(?:\s*%)?|[^\W\d_]+")
NUMWORDS = {_tone_key(w) for w in "không một hai ba bốn năm sáu bảy tám chín mười mươi mốt lăm trăm nghìn ngàn triệu tỷ tỉ linh lẻ rưỡi tư phần".split()}
DEFAULT_WEIGHTS = {"beta": 1.0, "tau": 1.0, "gamma": 0.75}  # tuned on dev (Gipformer MWER, LM SFT, --keep-numbers); public 71.26

Region = Tuple[int, int, int, int]  # w_lo, w_hi, alt_lo, alt_hi (token indices)


def tokens(text: str) -> List[Tuple[str, Tuple[int, int], bool]]:
    """Canonical WER tokens (== normalize_text(canonical=True)) with their char span in `text` and a from-digits flag."""
    text = unicodedata.normalize("NFC", text or "")
    out = []
    for m in TOK.finditer(text):
        s = m.group()
        if s[0].isdigit():
            ws = number_words(int(re.sub(r"[.,\s%]", "", s))) + (["phần", "trăm"] if s.endswith("%") else [])
            out += [(_tone_key(_SPELLING.get(w, w)), m.span(), True) for w in ws]
        else:
            w = s.lower()
            out.append((_tone_key(_SPELLING.get(w, w)), m.span(), False))
    return out


def align(a: Sequence[str], b: Sequence[str]) -> List[Tuple[Optional[int], Optional[int]]]:
    """Levenshtein alignment -> list of (i or None, j or None)."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1); d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, path = n, m, []
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            path.append((i - 1, None)); i -= 1
        else:
            path.append((None, j - 1)); j -= 1
    return path[::-1]


def regions(w: Sequence[str], g: Sequence[str]) -> List[Region]:
    """Maximal runs of the alignment where the two token lists disagree."""
    out, cur = [], None
    wi = gi = 0
    for i, j in align(w, g) + [("END", "END")]:
        same = i not in (None, "END") and j is not None and w[i] == g[j]
        if i == "END" or same:
            if cur:
                out.append((cur[0], wi, cur[1], gi)); cur = None
            if i == "END":
                break
        elif cur is None:
            cur = (wi, gi)
        wi += i is not None; gi += j is not None
    return out


def splice(wtext: str, wtok, gtok, chosen: Iterable[Region], gtext: str) -> str:
    """W string with the chosen regions replaced by the alternative's own surface text."""
    text = unicodedata.normalize("NFC", wtext)
    edits = []
    for wl, wh, gl, gh in chosen:
        new = unicodedata.normalize("NFC", gtext)[gtok[gl][1][0]:gtok[gh - 1][1][1]] if gh > gl else ""
        if wl == 0 and new:
            new = new[0].upper() + new[1:]
        if wl < wh:
            s, e = wtok[wl][1][0], wtok[wh - 1][1][1]
            # a digit group expands to several tokens; only replace when the region covers whole groups
            if (wl and wtok[wl - 1][1] == wtok[wl][1]) or (wh < len(wtok) and wtok[wh][1] == wtok[wh - 1][1]):
                continue
        else:
            s = e = wtok[wl - 1][1][1] if wl else 0
            new = (" " + new) if wl else (new + " ")
        edits.append((s, e, new))
    for s, e, new in sorted(edits, reverse=True):
        text = text[:s] + new + text[e:]
    return re.sub(r"\s+", " ", text).strip()


def gip_format(text: str) -> str:
    """Gipformer's text format: lowercase words, digits read out, no punctuation."""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)
    text = re.sub(r"(\d+)\s*%", r"\1 phần trăm", text)
    text = re.sub(r"\d+", lambda m: " " + " ".join(number_words(int(m.group()))) + " ", text)
    return " ".join(re.findall(r"[^\W\d_]+", text))


def candidates(wtext: str, alts: Sequence[Tuple[str, str]]) -> List[dict]:
    """[W itself] + one candidate per distinct single-region swap. alts = [(source, text)], source "gip" or "tta"."""
    wt = tokens(wtext); w = [t for t, _, _ in wt]
    cands = [{"text": wtext, "gip": gip_format(wtext), "region": None, "src": "W"}]
    seen = {wtext}
    for src, alt in alts:
        gt = tokens(alt); g = [t for t, _, _ in gt]
        for r in regions(w, g):
            txt = splice(wtext, wt, gt, [r], alt)
            if txt in seen:
                continue
            seen.add(txt)
            cands.append({"text": txt, "gip": gip_format(txt), "region": [r[0], r[1], " ".join(g[r[2]:r[3]])], "src": src})
    return cands


def _lcs(a: Sequence[str], b: Sequence[str]) -> List[str]:
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n):
        for j in range(m):
            d[i + 1, j + 1] = d[i, j] + 1 if a[i] == b[j] else max(d[i, j + 1], d[i + 1, j])
    out, i, j = [], n, m
    while i and j:
        if a[i - 1] == b[j - 1]:
            out.append(a[i - 1]); i -= 1; j -= 1
        elif d[i - 1, j] >= d[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def slots(hyps: Sequence[Sequence[str]]) -> List[List[Tuple[int, int]]]:
    """Disagreement slots shared by all token lists: anchors = words common to every list (progressive LCS, matched at
    the earliest position in each list); each gap between anchors where some list has words is a slot.
    Returns one [(lo, hi) per list] per slot (token spans)."""
    common = list(hyps[0])
    for h in hyps[1:]:
        common = _lcs(common, h)
    pos = []
    for h in hyps:
        p, j = [], 0
        for w in common:
            while h[j] != w:
                j += 1
            p.append(j); j += 1
        pos.append(p + [len(h)])
    out, prev = [], [-1] * len(hyps)
    for a in range(len(common) + 1):
        cur = [p[a] for p in pos]
        spans = [(s + 1, c) for s, c in zip(prev, cur)]
        if any(hi > lo for lo, hi in spans):
            out.append(spans)
        prev = cur
    return out


def slot_candidates(wtext: str, alts: Sequence[Tuple[str, str]]) -> List[dict]:
    """Like candidates(), but regions come from slots() over W + all alternatives at once: one candidate per distinct
    variant of each slot (W with that slot replaced). src = "tta" if any TTA speed proposes the variant (PhoWhisper's
    own words), else "gip"; "votes" = how many alternatives propose it."""
    wt = tokens(wtext); w = [t for t, _, _ in wt]
    ats = [tokens(t) for _, t in alts]
    cands = [{"text": wtext, "gip": gip_format(wtext), "region": None, "src": "W"}]
    seen = {wtext: 0}
    for spans in slots([w] + [[t for t, _, _ in at] for at in ats]):
        wl, wh = spans[0]
        for (src, alt), at, (gl, gh) in zip(alts, ats, spans[1:]):
            var = [t for t, _, _ in at[gl:gh]]
            if var == w[wl:wh]:
                continue
            txt = splice(wtext, wt, at, [(wl, wh, gl, gh)], alt)
            if txt in seen:
                c = cands[seen[txt]]
                if c["region"] is not None:
                    c["votes"] += 1
                    if src == "tta":
                        c["src"] = "tta"
                continue
            seen[txt] = len(cands)
            cands.append({"text": txt, "gip": gip_format(txt), "region": [wl, wh, " ".join(var)], "src": src, "votes": 1})
    return cands


def has_number(wtok, cand: dict) -> bool:
    wl, wh, alt = cand["region"]
    return any(t in NUMWORDS for t in alt.split()) or any(d or t in NUMWORDS for t, _, d in wtok[wl:wh])


def filter_cands(wtext: str, cands: List[dict], keep_numbers: bool = True, srcs: Iterable[str] = ("gip", "tta")) -> List[dict]:
    """keep_numbers: drop Gipformer swaps touching a number (Gipformer is weak on numbers; TTA swaps are PhoWhisper's own)."""
    srcs = set(srcs)
    wt = tokens(wtext)
    return [cands[0]] + [c for c in cands[1:] if c["src"] in srcs and not (keep_numbers and c["src"] == "gip" and has_number(wt, c))]


def combine(wtext: str, cands: List[dict], beta: float, tau: float, gamma: float = 0.0) -> str:
    """Apply every swap whose score clears tau (overlaps: higher score wins). cands[0] = W, each has lp_w, lp_g[, lp_l]."""
    base = cands[0]
    scored = []
    for c in cands[1:]:
        s = (c["lp_w"] - base["lp_w"]) + beta * (c["lp_g"] - base["lp_g"]) + gamma * (c.get("lp_l", 0.0) - base.get("lp_l", 0.0))
        if s > tau:
            scored.append((s, c))
    picked, used = [], set()
    for _, c in sorted(scored, key=lambda x: -x[0]):
        wl, wh, _ = c["region"]
        span = set(range(wl, max(wh, wl + 1)))
        if not span & used:
            used |= span; picked.append(c)
    if not picked:
        return wtext
    edits = []
    for c in picked:  # each candidate differs from wtext by one contiguous char span
        a, b = wtext, c["text"]
        i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]:
            i += 1
        j = 0
        while j < min(len(a), len(b)) - i and a[len(a) - 1 - j] == b[len(b) - 1 - j]:
            j += 1
        edits.append((i, len(a) - j, b[i:len(b) - j]))
    text = wtext
    for s, e, new in sorted(edits, reverse=True):
        text = text[:s] + new + text[e:]
    return " ".join(text.split())


def lm_contexts(samples: Iterable[dict], base: Dict[str, str], with_context: bool = True) -> Dict[str, str]:
    """LM prefix per user clip: user name + installed apps, earlier turns (user = base transcript, assistant = text),
    ending in "Người dùng:"; the candidate is scored as " " + text + "\\n"."""
    out = {}
    for s in samples:
        ctx = s.get("context", {})
        head = ""
        if with_context:
            apps = ", ".join(ctx.get("installed_apps", {}).keys())
            name = ctx.get("user_profile", {}).get("name", "")
            head = f"Trợ lý ảo tiếng Việt trên điện thoại. Người dùng: {name}. Ứng dụng đã cài: {apps}.\n\n"
        lines = []
        for t in s.get("history", []) + [{"role": "user", "audio": s["audio"]}]:
            if t["role"] == "user":
                out[t["audio"]] = head + "".join(lines) + "Người dùng:"
                lines.append(f"Người dùng: {base.get(t['audio'], '')}\n")
            elif with_context and t.get("text"):
                lines.append(f"Trợ lý: {t['text']}\n")
    return out


def read_rows(path: Path) -> List[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write_rows(path: Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def reuse_scores(rows: List[dict], paths: Sequence[Path], keys: Sequence[str]) -> int:
    """Copy `keys` from earlier scored candidate files onto candidates with the same (audio, text); returns how many
    candidates got them. Whisper / LM scores do not depend on the Gipformer model, so only new candidates need a GPU."""
    old = {}
    for path in paths:
        for r in read_rows(path):
            for c in r["cands"]:
                if all(k in c for k in keys):
                    old[(r["audio"], c["text"])] = {k: c[k] for k in keys}
    n = 0
    for r in rows:
        for c in r["cands"]:
            hit = old.get((r["audio"], c["text"]))
            if hit:
                c.update(hit); n += 1
    return n


def merge_scores(paths: Sequence[Path]) -> Dict[str, List[dict]]:
    """Merge candidate files scored by different models (same clips, same candidate order)."""
    files = [read_rows(p) for p in paths]
    out = {}
    for rs in zip(*files):
        assert len({r["audio"] for r in rs}) == 1
        cands = []
        for cs in zip(*[r["cands"] for r in rs]):
            assert len({c["text"] for c in cs}) == 1
            m = {}
            for c in cs:
                m.update(c)
            cands.append(m)
        out[rs[0]["audio"]] = cands
    return out
