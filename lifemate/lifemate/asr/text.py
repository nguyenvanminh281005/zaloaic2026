from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Sequence, Tuple

_WORD = re.compile(r"\w+")
_DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()
_SCALES = ["", "nghìn", "triệu", "tỷ"]
_SPELLING = {"ngàn": "nghìn", "tỉ": "tỷ", "lẻ": "linh"}
_TONES = {"̀", "́", "̃", "̉", "̣"}


def _two_digits(n: int, inner: bool) -> List[str]:
    tens, unit = divmod(n, 10)
    if tens == 0:
        return (["linh"] if inner else []) + [_DIGITS[unit]]
    words = ["mười"] if tens == 1 else [_DIGITS[tens], "mươi"]
    if unit == 0:
        return words
    if unit == 1 and tens > 1:
        return words + ["mốt"]
    return words + ["lăm" if unit == 5 else _DIGITS[unit]]


def _three_digits(n: int, inner: bool) -> List[str]:
    hundreds, rest = divmod(n, 100)
    if hundreds == 0 and not inner:
        return _two_digits(rest, False) if rest else []
    words = [_DIGITS[hundreds], "trăm"]
    return words if rest == 0 else words + _two_digits(rest, True)


def number_words(n: int) -> List[str]:
    """Vietnamese reading of a non-negative integer: 1500000 -> một triệu năm trăm nghìn."""
    if n == 0:
        return ["không"]
    groups = []
    while n:
        n, group = divmod(n, 1000)
        groups.append(group)
    words: List[str] = []
    for i in range(len(groups) - 1, -1, -1):
        if groups[i]:
            words += _three_digits(groups[i], i < len(groups) - 1) + ([_SCALES[i]] if i < len(_SCALES) and _SCALES[i] else [])
    return words


def _tone_key(word: str) -> str:
    """Same key for both tone-mark placements (hủy / huỷ, hòa / hoà)."""
    chars = unicodedata.normalize("NFD", word)
    tone = "".join(c for c in chars if c in _TONES)
    return unicodedata.normalize("NFC", "".join(c for c in chars if c not in _TONES)) + tone


def normalize_text(text: str, canonical: bool = False) -> List[str]:
    """Words for WER: NFC, lowercase, punctuation dropped.

    canonical: also spell digits out (5 = năm, 1.500.000 = một triệu năm trăm nghìn), merge spelling variants
    (ngàn / nghìn) and tone-mark placement, so that only real recognition errors count."""
    text = unicodedata.normalize("NFC", text or "").lower()
    if not canonical:
        return _WORD.findall(text)
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)
    text = re.sub(r"(\d+)\s*%", r"\1 phần trăm", text)
    text = re.sub(r"\d+", lambda m: " " + " ".join(number_words(int(m.group()))) + " ", text)
    return [_tone_key(_SPELLING.get(w, w)) for w in _WORD.findall(text)]


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def wer(refs: Sequence[str], hyps: Sequence[str], canonical: bool = False) -> Tuple[float, int]:
    """Corpus WER (total word edits / total reference words) and the number of reference words."""
    edits = words = 0
    for ref, hyp in zip(refs, hyps):
        r, h = normalize_text(ref, canonical), normalize_text(hyp, canonical)
        edits += edit_distance(r, h)
        words += len(r)
    return (edits / words if words else 0.0), words


def consensus(hyps: Sequence[str], weights: Optional[Sequence[float]] = None) -> str:
    """Test-time augmentation vote: the hypothesis with the smallest weighted word edit distance to the others (the first wins ties).

    `weights[j]` is how much variant j counts as a voter; equal weights reproduce the plain vote."""
    words = [normalize_text(h, canonical=True) for h in hyps]
    weights = weights or [1.0] * len(hyps)
    costs = [sum(wt * edit_distance(w, o) for o, wt in zip(words, weights)) for w in words]
    return hyps[costs.index(min(costs))]
