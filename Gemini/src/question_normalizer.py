"""Clean up how shop owners type questions, before anything reads them.

Questions come without diacritics ("cho hoi khach Ha Anh Tam"), with Telex leftovers ("thangs 5", "tawng/giamr",
"ddeems soos", "thuoocj nhoms") and chat shorthand ("dthu", "bn", "bnhiu", "đc", "z", "total").
The data itself is NOT changed: names keep their diacritics (string answers are graded with diacritics) and
matching is accent-insensitive at compare time (src.ingest canonicalization, query_tool LIKE variants).

  normalize_question  Telex words -> Vietnamese, shorthand expanded; every other character kept as typed.
                      Shown to the LLM next to the original, and fed to period / entity / rulebook lookups.
  fold_question       normalize_question, then accent-stripped + lower-cased: the single form every regex
                      guard matches against (so "ban dc bn ly" and "bán được bao nhiêu ly" hit the same rule).
"""
from __future__ import annotations

import re
import unicodedata
from typing import AbstractSet, Iterable, List, Set, Tuple

from src.schema import strip_accents

# ---------------------------------------------------------------------------------------------------------
# Telex leftovers: a token that is not a Vietnamese syllable as typed, but is one once read as Telex
# ---------------------------------------------------------------------------------------------------------

_ONSET = r"(?:ngh|ng|nh|ch|gh|gi|kh|ph|th|tr|qu|[bcdghklmnprstvx])?"
_SYLLABLE_RE = re.compile(rf"^{_ONSET}[aeiouy]{{1,3}}(?:ng|nh|ch|[cmnpt])?$")
_TONES = {"s": "́", "f": "̀", "r": "̉", "x": "̃", "j": "̣"}
_MARKED = "âăêôơư"
_TELEX_MARKER_RE = re.compile(r"dd|aa|ee|oo|aw|ow|uw|w|[aeiouy][a-z]*[sfrxj]$")
# brand / product words seen in questions that read as Telex ("bếp gas", "Pro Max", "INSEE Power-S", "Air Blade");
# words of the shop's own item / customer names are protected per business (normalize_question keep_words)
_NOT_TELEX = {"gas", "max", "power", "air", "its", "plus", "pro", "bus", "box", "fax", "tax", "mix", "fix", "six"}


def _is_syllable(ascii_word: str) -> bool:
    return bool(_SYLLABLE_RE.match(ascii_word))


def _tone_index(word: str) -> int:
    """Position of the vowel that carries the tone mark (modern placement)."""
    m = re.match(r"^(ngh|ng|nh|ch|gh|gi(?=[aeiouyâăêôơư])|kh|ph|th|tr|qu|[bcdđghklmnprstvx])?", word)
    start = m.end() if m else 0
    vowels = [i for i in range(start, len(word)) if word[i] in "aeiouyâăêôơư"]
    if not vowels:
        return -1
    marked = [i for i in vowels if word[i] in _MARKED]
    if marked:
        return marked[-1]  # ươ -> ơ, uô -> ô
    has_final = vowels[-1] < len(word) - 1
    if len(vowels) == 1 or has_final:
        return vowels[-1] if has_final else vowels[0]
    return vowels[1] if len(vowels) == 3 else vowels[0]


def untelex_word(word: str, keep_words: AbstractSet[str] = frozenset()) -> str:
    """'thangs' -> 'tháng', 'ddeems' -> 'đếm', 'tawng' -> 'tăng', 'thuoocj' -> 'thuộc'. Anything that is already
    a syllable without marks ('tam', 'ha'), or that is not one after conversion ('total', 'size'), is kept."""
    low = word.lower()
    if not low.isascii() or not low.isalpha() or len(low) < 3 or _is_syllable(low):
        return word
    if low in _NOT_TELEX or low in keep_words:
        return word
    if not _TELEX_MARKER_RE.search(low):
        return word
    tone = None
    w = low
    if w[-1] in _TONES and len(w) > 2:
        tone, w = w[-1], w[:-1]
    w = re.sub(r"^dd", "đ", w)
    for a, b in (("uow", "ươ"), ("aa", "â"), ("aw", "ă"), ("ee", "ê"), ("oo", "ô"), ("ow", "ơ"), ("uw", "ư")):
        w = w.replace(a, b)
    # 'ơe', 'âo' never occur in Vietnamese: 'power' is not 'pởe'
    if "w" in w or re.search(r"[âăêôơ][aeo]", w) or not _is_syllable(strip_accents(w)):
        return word
    if tone:
        i = _tone_index(w)
        if i < 0:
            return word
        w = w[: i + 1] + _TONES[tone] + w[i + 1 :]
    w = unicodedata.normalize("NFC", w)
    return w.capitalize() if word[:1].isupper() else w


# ---------------------------------------------------------------------------------------------------------
# Chat shorthand. Patterns run on the text (case-insensitive, word bounded); the order matters.
# ---------------------------------------------------------------------------------------------------------

_SHORTHAND: List[Tuple[str, str]] = [
    (r"\b(?:bình|binh)\s+quaan\b", "bình quân"),
    (r"bao\s*nhi[eê]?u\b|bao\s*nhiu\b|bnhi[eê]?u\b|bnhiu\b|bnh\b|\bbn\b", "bao nhiêu"),
    (r"\bnh[iì]u\b", "nhiều"),
    (r"\bd\s?thu\b", "doanh thu"),
    (r"\brevenue\b", "doanh thu"),
    (r"\b(?:đc|dc|dk|đk)\b", "được"),
    (r"\bhnay\b", "hôm nay"),
    (r"\bhqua\b", "hôm qua"),
    (r"\bhum\s+nay\b", "hôm nay"),
    (r"\bhum\s+qua\b", "hôm qua"),
    (r"\bbữa\s+nay\b|\bbua\s+nay\b", "hôm nay"),
    (r"\bbữa\s+qua\b|\bbua\s+qua\b", "hôm qua"),
    (r"\btrc\b", "trước"),
    (r"\bso\s+vs\b", "so với"),
    (r"\bvs\b", "với"),
    (r"\btotal\b", "tổng"),
    (r"\bsl\b", "số lượng"),
    (r"\bsp\b", "sản phẩm"),
    (r"\b(?:mik|mk)\b", "mình"),
    (r"\b(?:ko|hok|hông|hong|khum|khg|khong)\b", "không"),
    (r"\bntn\b", "như thế nào"),
    (r"\bnv\b(?!\s*\d)", "nhân viên"),
    (r"\bkh\b(?=\s+(?:nào|nao|mua|hàng|hang|nợ|no|thân|than|vip|sỉ|si|lẻ|le)\b)", "khách"),
    (r"\bj\b(?=\s*\??$)", "gì"),
    (r"\s+\b(?:z|zậy|dzậy)\s*(?=\??\s*$)", " vậy"),
]
_SHORTHAND_RE = [(re.compile(p, re.IGNORECASE), r) for p, r in _SHORTHAND]


def normalize_question(text: str, keep_words: AbstractSet[str] = frozenset()) -> str:
    """keep_words: lower-case ascii words of the shop's own names (never read as Telex)."""
    s = unicodedata.normalize("NFC", text or "")
    s = re.sub(r"(?<![\w-])[A-Za-z]+(?![\w-])", lambda m: untelex_word(m.group(0), keep_words), s)
    for pat, rep in _SHORTHAND_RE:
        s = pat.sub(lambda m:m.group(0) if m.group(0).lower() in keep_words else m.expand(rep), s)
    return re.sub(r"[ \t]+", " ", s).strip()


def fold_question(text: str, keep_words: AbstractSet[str] = frozenset()) -> str:
    return re.sub(r"\s+", " ", strip_accents(normalize_question(text, keep_words))).strip()


def name_words(names: Iterable[str]) -> Set[str]:
    """Lower-case ascii words of data values (item / customer names) for `keep_words`."""
    out: Set[str] = set()
    for n in names:
        for w in re.findall(r"[A-Za-z]+", strip_accents(str(n))):
            if len(w) >= 3:
                out.add(w.lower())
    return out
