"""Names the speech recognizer may have garbled, matched by sound against the names a tool just returned (lifemate.py --name_hint).

"Cô giáo Mai" heard as "cô giáo Mưa", "anh Long" as "anh Lâm", "CineViệt" as "xin việc": the model then searches for the wrong name, gets
nothing, or picks the wrong entry. When a read tool returns a list of at least two named entries (contacts, chats, programs, places ...),
this ranks the entries by how close their name SOUNDS to some words of the request, and the chat copy of the tool result gets a hint
with the closest ones. Nothing is looked up: only the result the model already has and the request text are used; the logged result,
the state and the calls are untouched, and the model still decides.

No hint when a name is said word for word (the model can match it), when nothing is close enough, or when the list has one entry.

    python3 namehint.py      runs the examples at the bottom
"""
import difflib
import re
import unicodedata

NAME_KEYS = ("name", "display_name")
# only lists of people and groups: on dev, places, accounts, events and restaurants gave mostly wrong hints (common words that sound alike)
LIST_KEYS = ("contacts", "chats", "beneficiaries", "members", "participants", "groups", "friends")
INITIALS = ["ngh", "ng", "gh", "gi", "kh", "nh", "ph", "th", "tr", "ch", "qu"] + list("bcdghklmnpqrstvx")
# initials Vietnamese speech recognition confuses (regional pronunciation, spelling variants of one sound)
SAME = [{"d", "gi", "r", "v"}, {"tr", "ch"}, {"s", "x"}, {"l", "n"}, {"c", "k", "q", "qu"}, {"g", "gh"}, {"ng", "ngh"}, {"h", "kh"}]
MIN_SCORE = 0.7      # a window of two or more syllables
MIN_SCORE_1 = 0.65   # one syllable (a given name): the word itself must be capitalised
MAX_SHOWN = 3


def fold(s):
    s = unicodedata.normalize("NFD", str(s or "").lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def syllables(s):
    return re.findall(r"\w+", fold(s))


def split(syl):
    for i in INITIALS:
        if syl.startswith(i) and len(syl) > len(i):
            return i, syl[len(i):]
    return "", syl


def syl_sim(a, b):
    """0.35 for the initial consonant (half for a confusable pair) + 0.65 for the rest, tones ignored."""
    if a == b:
        return 1.0
    (ia, ra), (ib, rb) = split(a), split(b)
    init = 1.0 if ia == ib else 0.5 if any(ia in g and ib in g for g in SAME) else 0.0
    return 0.35 * init + 0.65 * difflib.SequenceMatcher(None, ra, rb).ratio()


def name_like(request):
    """Positions (in the folded syllable list) of words written with a capital letter, sentence starts excluded: names in a cased transcript."""
    toks = re.findall(r"\w+|[.!?]", request)
    out, i, start = set(), 0, True
    for t in toks:
        if t in ".!?":
            start = True
            continue
        if t[:1].isupper() and not start:
            out.add(i)
        start = False
        i += 1
    return out


def name_score(name, words, raw, caps):
    """Best mean syllable similarity between the name (or its first or last one or two syllables: people are called by their given name,
    places by the start of theirs) and a window of the request's syllables of the same length that holds a capitalised word.
    Returns (score, window, exact): exact = the window is that part of the name letter for letter, tones included."""
    ns, rn = syllables(name), re.findall(r"\w+", name.lower())
    if not ns or not words or len(ns) != len(rn):
        return 0.0, "", False
    best, where, exact = 0.0, "", False
    for lo, hi in {(0, len(ns)), (len(ns) - 2, len(ns)), (len(ns) - 1, len(ns))}:
        lo = max(lo, 0)
        part, rpart = ns[lo:hi], rn[lo:hi]
        n = len(part)
        if not n or (n == 1 and len(part[0]) < 2):
            continue
        for i in range(len(words) - n + 1):
            if not caps & set(range(i, i + n)):
                continue
            s = sum(syl_sim(x, y) for x, y in zip(part, words[i:i + n])) / n
            if n == 1 and s < MIN_SCORE_1 or n > 1 and s < MIN_SCORE:
                continue
            if s > best or (s == best and raw[i:i + n] == rpart):
                best, where, exact = s, " ".join(words[i:i + n]), raw[i:i + n] == rpart
    return best, where, exact


def entries(result):
    """(list key, [(id, name)]) of the first list of named dicts in a tool result."""
    if not isinstance(result, dict):
        return None, []
    for k, v in result.items():
        if k in LIST_KEYS and isinstance(v, list) and len(v) >= 2 and all(isinstance(x, dict) for x in v):
            out = []
            for x in v:
                nm = next((x[f] for f in NAME_KEYS if isinstance(x.get(f), str) and x[f].strip()), None)
                if nm:
                    out.append((x.get("id"), nm))
            if len(out) >= 2:
                return k, out
    return None, []


def hint(result, request):
    """The hint text, or None."""
    _, items = entries(result)
    if not items:
        return None
    words, raw, caps = syllables(request), re.findall(r"\w+", request.lower()), name_like(request)
    if not caps or len(words) != len(raw):
        return None
    scored = []
    for i, nm in items:
        s, where, exact = name_score(nm, words, raw, caps)
        if exact:
            return None  # an entry is named as it is (tones included): the model can match it
        if s > 0:
            scored.append((s, i, nm, where))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    shown = "; ".join(f"'{nm}' (id {i}) sounds like '{w}'" for s, i, nm, w in scored[:MAX_SHOWN])
    return ("The request comes from speech recognition, which often garbles names. Entries above whose name sounds closest to words of the "
            f"request: {shown}. If the user meant one of them, use it; if two fit equally, ask.")


if __name__ == "__main__":
    book = {"ok": True, "contacts": [{"id": "c_01", "name": "Nguyễn Thị Mai", "relation": "cô giáo"}, {"id": "c_02", "name": "Trần Văn Long"},
                                     {"id": "c_03", "name": "Lê Hồng Hà"}]}
    for req in ["Xong nhắn SMS cho cô giáo Mưa giờ mới", "Gọi anh Lâm giúp em", "Gọi cho chị Hà nhé", "Bật đèn phòng khách", "Rồi gọi Mải giùm em"]:
        print(f"{req!r} -> {hint(book, req)}")
    progs = {"ok": True, "programs": [{"id": "p1", "name": "CineViệt"}, {"id": "p2", "name": "Cao Nguyên Coffee"}]}
    print(hint(progs, "Em xem hộ anh điểm Cao Nguyên, à thôi, điểm Xin Việt ấy"), "(programs: not a list of people, no hint)")
