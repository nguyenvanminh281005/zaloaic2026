"""Candidate time periods of a question (rulebook §2), resolved before planning.

Why: shop owners write periods freely ("th1/2026", "T11/2025", "2-2026", "th 12/25", "Th2, th3, th4/2026",
"tháng ni", "từ đầu tháng này đến hết hôm nay", "3 tháng liền nhau kết thúc ở tháng 6/2025"). A mention the
extractor missed left the model without a period, and it fell back to the month of `as_of_date` (the most
visible date in the prompt): "doanh thu th4/2026 và 3/2026" was answered for 2026-08 / 2026-07.

Pipeline:
  normalize_time_text  shorthand / dialect / 2-digit years / bare "M/YYYY" -> canonical ascii ("thang 4/2026")
  extract_time_phrases whole constructions first ("tu dau thang nay den het hom nay" is ONE phrase), then units
  resolve_time_phrase  one phrase -> candidate start/end (same rules as the `resolve_time` tool)
  question_periods     candidate periods for deterministic standard-tool evaluation and logging. These candidates
                       are not included in the LLM prompt.
"""
from __future__ import annotations

import datetime
import re
from typing import Any, Dict, List, Optional, Tuple

from src.schema import strip_accents
from src.temporal import (
    SolarLunarCalendar,
    compute_temporal_windows,
    get_month_bounds,
    get_quarter_bounds,
    resolve_unqualified_month,
    resolve_unqualified_quarter,
)

_SEP = r"\s*(?:,|va|den het|den|toi|-|–|\bvoi\b)\s*"

# (pattern, replacement) applied in order on the accent-stripped, lower-cased text
_NORMALIZE: List[Tuple[str, str]] = [
    (r"\bthangs\b", "thang"),
    (r"\b(?:hum|hm)\s*(nay|qua|kia)\b", r"hom \1"),
    (r"\bhnay\b", "hom nay"),
    (r"\bhqua\b", "hom qua"),
    (r"\b(thang|bua|hom|nam|tuan|quy)\s*ni\b", r"\1 nay"),
    (r"\btrc\b", "truoc"),
    (r"\b(?:thg|th)\s*(nay|truoc|roi)\b", r"thang \1"),
    (r"\b(?:tu\s*)?dau\s*nam\s*(?:nay\s*)?(?:toi|den|cho\s*den)\s*(?:chu|gio|bay\s*gio|nay)\b", "tu dau nam"),
    # month written as a word: thang ba -> thang 3 ("thang nam" only when it cannot be "tháng năm trước"...)
    (r"\bthang\s*muoi\s*(?:mot)\b", "thang 11"),
    (r"\bthang\s*muoi\s*hai\b", "thang 12"),
    (r"\bthang\s*muoi\b", "thang 10"),
    (r"\bthang\s*(mot|gieng)\b(?!\s*(?:am|al))", "thang 1"),
    (r"\bthang\s*hai\b", "thang 2"),
    (r"\bthang\s*ba\b", "thang 3"),
    # "tháng tư" (April) vs "tháng từ th4 đến ..." (from): accents are gone, so read the next word
    (r"\bthang\s*(?:tu\b(?!\s*(?:\d|th|ngay|dau|khi|hom|mung|t\d|nay|bay))|bon\b)", "thang 4"),
    (r"\bthang\s*nam\b(?!\s*(?:truoc|ngoai|nay|roi|\d))", "thang 5"),
    (r"\bthang\s*sau\b", "thang 6"),
    (r"\bthang\s*bay\b", "thang 7"),
    (r"\bthang\s*tam\b", "thang 8"),
    (r"\bthang\s*chin\b", "thang 9"),
    # th5/2026, thg 5, th 12/25 -> thang 5/...
    (r"\b(?:thg|th)\s*(\d{1,2})\b", r"thang \1"),
    # T11/2025, t1-2026 (only with a year: "T8 1.2m" is a product)
    (r"\bt(\d{1,2})\s*[/-]\s*(\d{4}|\d{2}\b)", r"thang \1/\2"),
    # Q1/2026 (only with a year: "Q1" alone is a district)
    (r"\bq([1-4])\s*[/-]\s*(\d{4})", r"quy \1/\2"),
    (r"\b(thang|quy)\s*(\d{1,2})\s*-\s*(\d{4}|\d{2}\b)", r"\1 \2/\3"),
    # 2-digit years after a month / quarter: thang 12/25 -> thang 12/2025
    (r"\b(thang|quy)\s*(\d{1,2})\s*[/-]\s*(\d{2})\b(?![/.-]\d)", r"\1 \2/20\3"),
    # bare M/YYYY or M-YYYY (not the tail of a d/m/yyyy date): 3/2026 -> thang 3/2026
    (r"(?<![\d/.-])(?<!thang )(?<!quy )\b(\d{1,2})\s*[/-]\s*(20\d\d)\b", r"thang \1/\2"),
    # bare M/YY when YY cannot be a month (23..29): "8/26 tiền bán ca chiều", "3/25, 4/25 và 5/25"
    (r"(?<![\d/.-])(?<!thang )(?<!quy )\b(1[0-2]|0?[1-9])\s*/\s*(2[3-9])\b(?![/.-]\d)", r"thang \1/20\2"),
    (r"\bthang\s+thang\b", "thang"),
]


_TIME_WORDS = {"hom", "bua", "nay", "qua", "kia", "thang", "tuan", "nam", "quy", "ngay", "gan", "nhat", "het", "den",
               "tu", "dau", "cuoi", "truoc", "roi", "toi", "ngoai", "day", "lien", "ky", "cung"}


def _untelex(word: str) -> str:
    """Telex typing leftovers on time words: hoom -> hom, nayf -> nay, gaanf -> gan, heets -> het."""
    w = re.sub(r"(aa|ee|oo)", lambda m: m.group(0)[0], word)
    w = re.sub(r"(?<=[aou])w", "", w.replace("dd", "d"))
    if w in _TIME_WORDS:
        return w
    if len(w) > 2 and w[-1] in "fsrxj" and w[:-1] in _TIME_WORDS:
        return w[:-1]
    return word


def normalize_time_text(text: str) -> str:
    s = re.sub(r"\s+", " ", strip_accents(text or "")).strip()
    s = re.sub(r"[a-z]+", lambda m: _untelex(m.group(0)), s)
    for pat, rep in _NORMALIZE:
        s = re.sub(pat, rep, s)
    # "thang 5, 6, 7/2025" / "thang 5, 6 va 7/2025": one "thang" and one year for the whole list
    s = re.sub(
        r"\bthang\s*((?:\d{1,2}\s*(?:,|va|–)\s*)+)(?:thang\s*)?(\d{1,2})\s*/\s*(\d{4})",
        lambda m: ", ".join(f"thang {x}/{m.group(3)}" for x in re.findall(r"\d{1,2}", m.group(1)) + [m.group(2)]),
        s,
    )
    # a year written once for a list / range of months: "thang 2, thang 3, thang 4/2026" (right to left)
    chain = re.compile(r"\bthang\s*(\d{1,2})(?!\s*[/-]?\s*\d)(?!\s*nam\s*\d)(" + _SEP + r")thang\s*(\d{1,2})\s*(/|nam\s*)(\d{4})")
    prev = None
    while prev != s:
        prev = s
        s = chain.sub(lambda m: f"thang {m.group(1)}/{m.group(5)}{m.group(2)}thang {m.group(3)}/{m.group(5)}", s)
    s = re.sub(r"\bthang\s*(\d{1,2})\s*nam\s*(\d{4})", r"thang \1/\2", s)
    s = re.sub(r"\bquy\s*(\d)\s*nam\s*(\d{4})", r"quy \1/\2", s)
    return s


_D = r"\d{1,2}[/-]\d{1,2}[/-]\d{4}"
_PHRASES = [
    r"\bthang\s*\d{1,2}\s*nam\s*(?:nay|ngoai|truoc|roi)\b",
    r"\b(?:thang|tuan|quy|nam)\s*nay\s*(?:tinh\s*)?(?:den|toi)\s*(?:het\s*)?(?:(?:hom|bua)\s*nay|gio|bay\s*gio)",
    r"tu\s*(?:dau|mung\s*1)\s*thang(?:\s*nay)?\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?(?:hom|bua)\s*nay",
    r"tu\s*dau\s*nam(?:\s*nay)?(?:\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?(?:(?:hom|bua)\s*)?nay)?",
    rf"tu\s*(?:nay|(?:hom|bua)\s*nay|bay\s*gio)\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?{_D}",
    rf"tu\s*(?:ngay\s*)?{_D}\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?{_D}",
    r"tu\s*(?:ngay\s*)?\d{1,2}[/-]\d{1,2}(?:[/-]\d{4})?\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?(?:hom|bua)\s*nay",
    r"tu\s*thang\s*\d{1,2}/\d{4}\s*(?:den|toi)\s*(?:het\s*)?thang\s*\d{1,2}/\d{4}",
    r"\d+\s*thang\s*(?:lien\s*(?:nhau|tiep)?|lien\s*tiep)\s*(?:ket\s*thuc|cuoi\s*cung)\s*(?:o|vao|la|bang|tai)?\s*thang\s*\d{1,2}/\d{4}",
    rf"\d+\s*ngay\s*ke\s*tu\s*(?:ngay\s*)?{_D}",
    rf"(?:tinh\s*)?(?:(?:den|toi)\s*(?:het\s*)?|cuoi\s*|het\s*)(?:ngay\s*)?(?:{_D}|hom\s*nay)",
    r"\d{4}-\d{1,2}-\d{1,2}",
    rf"\b{_D}\b",
    r"thang\s*\d{1,2}/\d{4}",
    r"quy\s*\d/\d{4}",
    r"(?:\d+\s*ngay\s*)?(?:truoc\s*)?\btet\b(?:\s*(?:am\s*lich\s*)?(?:nam\s*)?(?:nay|ngoai|truoc|\d{4}))?",
    r"\d+\s*ngay\s*(?:gan\s*(?:nhat|day)|qua|vua\s*qua)",
    r"\d+\s*ngay\s*(?:toi|sap\s*toi|tiep\s*theo)",
    r"\d+\s*ngay\s*(?:ke\s*tu\s*(?:ngay|khi|hom)|dau)",
    r"\b(?:hom|bua)\s*(?:kia|qua|nay)\b",
    r"\btuan\s*(?:nay|truoc|roi|vua\s*roi)\b",
    r"\bthang\s*(?:nay|truoc|roi|vua\s*roi)\b",
    r"\bquy\s*(?:nay|truoc|roi)\b",
    r"\bnam\s*(?:nay|ngoai|truoc|roi)\b",
    r"\bthang\s*\d{1,2}\b",
    r"\bquy\s*\d\b",
    r"\bnam\s*\d{4}\b",
    r"\b\d{1,2}[/-]\d{1,2}\b",
]
_PHRASE_RE = re.compile("|".join(f"(?:{p})" for p in _PHRASES))


def extract_time_phrases(question: str, limit: int = 6) -> List[str]:
    """Time expressions in the question (normalized ascii), in order of appearance."""
    out: List[str] = []
    for m in _PHRASE_RE.finditer(normalize_time_text(question)):
        ph = re.sub(r"\s+", " ", m.group(0)).strip()
        if ph and ph not in out:
            out.append(ph)
    return out[:limit]


def _dmy(d: str, m: str, y: str) -> datetime.date:
    return datetime.date(int(y), int(m), int(d))


def _shift_months(d: datetime.date, n: int) -> datetime.date:
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    last = get_month_bounds(y, m + 1)[1].day
    return datetime.date(y, m + 1, min(d.day, last))


def resolve_time_phrase(
    arg: str, as_of_date: str, cal: Optional[SolarLunarCalendar] = None, forward: bool = False
) -> Dict[str, Any]:
    """forward=True for expiry questions (hạn dùng in the next N days): periods after as_of_date are kept."""
    if not as_of_date:
        return {"ok": False, "error": "Thiếu as_of_date"}
    as_of = datetime.date.fromisoformat(as_of_date.strip())
    s = normalize_time_text(arg)
    w = compute_temporal_windows(as_of_date, cal)

    def out(start: datetime.date | str, end: datetime.date | str, rule: str, future: bool = False, **extra: Any) -> Dict[str, Any]:
        st = start.isoformat() if isinstance(start, datetime.date) else start
        en = end.isoformat() if isinstance(end, datetime.date) else end
        res: Dict[str, Any] = {"ok": True, "mention": arg, "start": st, "end": en, "rule": rule}
        if st > as_of.isoformat():
            res["note"] = "kỳ hỏi nằm hoàn toàn sau as_of_date"
        elif en > as_of.isoformat() and not (future or forward):  # data after as_of_date never counts (§2)
            res["end"] = as_of.isoformat()
            res["note"] = f"cắt tại as_of_date {as_of.isoformat()}"
        res.update(extra)
        return res

    m = re.search(r"\bthang\s*(\d{1,2})\s*nam\s*(nay|ngoai|truoc|roi)\b", s)
    if m and 1 <= int(m.group(1)) <= 12:
        year = as_of.year if m.group(2) == "nay" else as_of.year - 1
        st, en = get_month_bounds(year, int(m.group(1)))
        return out(st, en, f"cả tháng {int(m.group(1))} của năm {year}")
    m = re.search(r"\b(thang|tuan|quy|nam)\s*nay\s*(?:tinh\s*)?(?:den|toi)", s)
    if m:
        key = {"thang": "thang_nay", "tuan": "tuan_nay", "quy": "quy_nay", "nam": "tu_dau_nam"}[m.group(1)]
        label = {"thang": "tháng này", "tuan": "tuần này", "quy": "quý này", "nam": "năm nay"}[m.group(1)]
        return out(w[key][0], w[key][1], f"{label}: từ đầu kỳ đến hết hôm nay")
    if re.search(r"tu\s*dau\s*thang|tu\s*mung\s*1\s*thang\s*nay", s):
        return out(w["thang_nay"][0], w["thang_nay"][1], "từ đầu tháng này đến hết hôm nay")
    if re.search(r"tu\s*dau\s*nam", s):
        return out(w["tu_dau_nam"][0], w["tu_dau_nam"][1], "từ 01/01 năm nay đến hết hôm nay")
    m = re.search(rf"tu\s*(?:ngay\s*)?(\d{{1,2}})[/-](\d{{1,2}})[/-](\d{{4}})\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?(\d{{1,2}})[/-](\d{{1,2}})[/-](\d{{4}})", s)
    if m:
        return out(_dmy(*m.group(1, 2, 3)), _dmy(*m.group(4, 5, 6)), "từ X đến Y, gồm cả 2 đầu")
    m = re.search(r"tu\s*(?:nay|(?:hom|bua)\s*nay|bay\s*gio)\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
    if m:
        return out(as_of, _dmy(*m.group(1, 2, 3)), "từ hôm nay đến hết ngày X", future=True)
    m = re.search(r"tu\s*(?:ngay\s*)?(\d{1,2})[/-](\d{1,2})(?:[/-](\d{4}))?\s*(?:den|toi)\s*(?:het\s*)?(?:ngay\s*)?(?:hom|bua)\s*nay", s)
    if m:
        day, month = int(m.group(1)), int(m.group(2))
        year = int(m.group(3)) if m.group(3) else (as_of.year if (month, day) <= (as_of.month, as_of.day) else as_of.year - 1)
        return out(datetime.date(year, month, day), as_of, "từ ngày X đến hết hôm nay")
    m = re.search(r"tu\s*thang\s*(\d{1,2})/(\d{4})\s*(?:den|toi)\s*(?:het\s*)?thang\s*(\d{1,2})/(\d{4})", s)
    if m:
        st = get_month_bounds(int(m.group(2)), int(m.group(1)))[0]
        en = get_month_bounds(int(m.group(4)), int(m.group(3)))[1]
        return out(st, en, "từ tháng A đến hết tháng B")
    m = re.search(r"(\d+)\s*thang\s*lien.*?thang\s*(\d{1,2})/(\d{4})", s)
    if m:
        n, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        en = get_month_bounds(year, month)[1]
        st = _shift_months(datetime.date(year, month, 1), -(n - 1))
        return out(st, en, f"{n} tháng liền nhau kết thúc ở tháng {month}/{year}")
    m = re.search(r"(\d+)\s*ngay\s*ke\s*tu\s*(?:ngay\s*)?(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
    if m:
        n, d = int(m.group(1)), _dmy(*m.group(2, 3, 4))
        return out(
            d,
            d + datetime.timedelta(days=n - 1),
            f"{n} ngày kể từ D (tính cả D)",
            prev_start=(d - datetime.timedelta(days=n)).isoformat(),
            prev_end=(d - datetime.timedelta(days=1)).isoformat(),
        )
    # Balance "as of" a day (còn nợ / còn tồn đến hết ngày X): everything from the start of the data (§2)
    m = re.search(r"(?:(?:den|toi)\s*(?:het\s*)?|cuoi\s*|\bhet\s*)(?:ngay\s*)?(?:(\d{1,2})[/-](\d{1,2})[/-](\d{4})|(?:hom|bua)\s*nay)", s)
    if m and not re.search(r"\btu\b", s[: m.start()]):
        d = _dmy(*m.group(1, 2, 3)) if m.group(1) else as_of
        return out(
            "2000-01-01",
            d,
            _BALANCE_RULE,
        )
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        d = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return out(d, d, "ngày cụ thể")
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", s)
    if m:
        return out(_dmy(*m.group(1, 2, 3)), _dmy(*m.group(1, 2, 3)), "ngày cụ thể")
    m = re.search(r"thang\s*(\d{1,2})/(\d{4})", s)
    if m and 1 <= int(m.group(1)) <= 12:
        st, en = get_month_bounds(int(m.group(2)), int(m.group(1)))
        return out(st, en, "cả tháng có ghi năm")
    m = re.search(r"quy\s*([1-4])/(\d{4})", s)
    if m:
        st, en = get_quarter_bounds(int(m.group(2)), int(m.group(1)))
        return out(st, en, "cả quý có ghi năm")

    if re.search(r"\btet\b", s):
        year = as_of.year
        m_y = re.search(r"(\d{4})", s)
        if m_y:
            year = int(m_y.group(1))
        elif re.search(r"nam\s*(?:ngoai|truoc|roi)", s):
            year = as_of.year - 1
        prefix = "truoc_tet_" if re.search(r"truoc\s*tet", s) else "tet_"
        key = f"{prefix}{year}"
        if key in w:
            return out(w[key][0], w[key][1], f"{key} theo calendar.csv")
        return {"ok": False, "mention": arg, "error": f"Không có cửa sổ {key} trong calendar.csv"}

    m = re.search(r"(\d+)\s*ngay\s*(?:toi|sap\s*toi|tiep\s*theo)", s)
    if m:  # expiry windows look forward: no clipping at as_of_date
        n = int(m.group(1))
        return out(as_of, as_of + datetime.timedelta(days=n), f"{n} ngày tới: từ hôm nay đến hôm nay + {n}", future=True)
    m = re.search(r"(\d+)\s*ngay\s*(?:ke\s*tu\s*(?:ngay|khi|hom)|dau)", s)
    if m:
        n = int(m.group(1))
        return {
            "ok": False,
            "mention": arg,
            "error": f"mốc là ngày đổi giá / sự kiện: tìm ngày đó trong dữ liệu (D), rồi lấy D .. D+{n - 1} "
            f"(gồm D) và kỳ so sánh {n} ngày liền trước D-{n} .. D-1",
        }
    m = re.search(r"(\d+)\s*ngay\s*(?:gan\s*(?:nhat|day)|qua|vua\s*qua)", s)
    if m:
        n = int(m.group(1))
        return out(as_of - datetime.timedelta(days=n - 1), as_of, f"{n} ngày gần nhất kể cả hôm nay")
    relative: List[Tuple[str, str, str]] = [
        (r"\b(?:hom|bua)\s*kia\b", "hom_kia", "hôm kia"),
        (r"\b(?:hom|bua)\s*qua\b", "hom_qua", "hôm qua"),
        (r"\b(?:hom|bua)\s*nay\b", "hom_nay", "hôm nay"),
        (r"\btuan\s*nay\b", "tuan_nay", "tuần này: thứ Hai đến hết hôm nay"),
        (r"\btuan\s*(?:truoc|roi|vua\s*roi)\b", "tuan_truoc", "cả tuần trước, thứ Hai đến Chủ nhật"),
        (r"\bthang\s*nay\b", "thang_nay", "tháng này: ngày 1 đến hết hôm nay"),
        (r"\bthang\s*(?:truoc|roi|vua\s*roi)\b", "thang_truoc_ca_thang", "cả tháng trước"),
        (r"\bquy\s*nay\b", "quy_nay", "quý này đến hết hôm nay"),
        (r"\bquy\s*(?:truoc|roi)\b", "quy_truoc", "cả quý trước"),
        (r"\bnam\s*nay\b", "tu_dau_nam", "năm nay: 01/01 đến hết hôm nay"),
        (r"\bnam\s*(?:ngoai|truoc|roi)\b", "nam_ngoai", "cả năm trước"),
    ]
    for pat, key, rule in relative:
        if re.search(pat, s):
            if key == "hom_kia":
                d = as_of - datetime.timedelta(days=2)
                return out(d, d, rule)
            return out(w[key][0], w[key][1], rule)

    m = re.search(r"\bthang\s*(\d{1,2})\b", s)
    if m and 1 <= int(m.group(1)) <= 12:
        month = int(m.group(1))
        st, en = get_month_bounds(resolve_unqualified_month(as_of, month), month)
        return out(st, en, "tháng không ghi năm -> năm nay nếu không sau hôm nay, ngược lại năm trước")
    m = re.search(r"\bquy\s*([1-4])\b", s)
    if m:
        quarter = int(m.group(1))
        st, en = get_quarter_bounds(resolve_unqualified_quarter(as_of, quarter), quarter)
        return out(st, en, "quý không ghi năm", future=True)
    m = re.search(r"\bnam\s*(\d{4})\b", s)
    if m:
        y = int(m.group(1))
        return out(datetime.date(y, 1, 1), datetime.date(y, 12, 31), "cả năm")
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})\b", s)
    if m and 1 <= int(m.group(2)) <= 12:
        day, month = int(m.group(1)), int(m.group(2))
        year = as_of.year if (month, day) <= (as_of.month, as_of.day) else as_of.year - 1
        d = datetime.date(year, month, day)
        return out(d, d, "ngày không ghi năm")
    return {"ok": False, "mention": arg, "error": "Không phân tích được cụm thời gian; xem bảng thời gian trong prompt."}


_CMP_YEAR_RE = re.compile(r"cung\s*(?:ky|thang|quy|tuan)\s*(?:cua\s*)?nam\s*(?:truoc|ngoai|roi)")
_CMP_PREV_RE = re.compile(r"(?:thang|quy|ky)\s*(?:lien\s*truoc|truoc\s*do|lien\s*ke\s*truoc)")
_COMPARE_RE = re.compile(r"\bso\s*(?:voi|vs|sanh)?\b|\bhon\b|\bkem\b|tang|giam|thay\s*doi|chenh")
_PREV_RULES = ("cả tháng trước", "cả quý trước", "cả năm trước")
_FORWARD_RE = re.compile(
    r"het\s*han|han\s*(?:dung|su\s*dung|tra|gop|thanh\s*toan)|\bhsd\b|ngay\s*(?:toi|sap\s*toi)|phai\s*tra|den\s*han|toi\s*han"
)
_STATE_RE = re.compile(r"\bcon\s*(?:no|lai|ton|hang)\b|\bton\s*kho\b|qua\s*han|chua\s*(?:tra|giao|dong|thanh\s*toan)")
_EVENT_WINDOW_RE = re.compile(r"(\d+)\s*ngay\b(?!\s*(?:gan|qua|vua|toi|sap|tiep))")
_BALANCE_RULE = "tình trạng đến hết ngày X: mọi phát sinh TỪ ĐẦU DỮ LIỆU đến hết X (filter `<=` X), không lọc từ đầu tháng"
_EXPLICIT_RULES = ("cả tháng có ghi năm", "cả quý có ghi năm", "cả năm", "ngày cụ thể", "từ X đến Y, gồm cả 2 đầu")


def _period(mention: str, st: datetime.date, en: datetime.date, rule: str) -> Dict[str, Any]:
    return {"ok": True, "mention": mention, "start": st.isoformat(), "end": en.isoformat(), "rule": rule, "role": "so sánh"}


def _month_before(st: datetime.date) -> Tuple[datetime.date, datetime.date]:
    p = _shift_months(st.replace(day=1), -1)
    return get_month_bounds(p.year, p.month)


def question_periods(question: str, as_of_date: str, cal: Optional[SolarLunarCalendar] = None) -> List[Dict[str, Any]]:
    """Every period of the question, in order, plus the comparison periods it implies.
    Each item: {ok, mention, start, end, rule[, role]}; unresolvable mentions are kept with ok=False.

    Comparisons are anchored on the MAIN (first) period: "tháng 4/2026 so với tháng trước" is 2026-03, not the
    month before as_of_date; "cùng kỳ năm trước" shifts the main period one year; "tháng này so với tháng
    trước" takes the same number of days of last month (§2)."""
    s = normalize_time_text(question)
    forward = bool(_FORWARD_RE.search(s))
    periods: List[Dict[str, Any]] = []
    seen = set()
    for ph in extract_time_phrases(question):
        try:
            r = resolve_time_phrase(ph, as_of_date, cal, forward=forward)
        except (ValueError, KeyError) as e:  # 31/02, unknown window
            r = {"ok": False, "mention": ph, "error": str(e)}
        key = (r.get("start"), r.get("end")) if r.get("ok") else ph
        if key not in seen:  # "từ 1/1 đến hết hôm nay" + "năm nay": one period
            seen.add(key)
            periods.append(r)
    # A price change is an event anchor, not the center of a symmetric window.
    # resolve_time_phrase already computes the N days immediately before D for
    # "N ngày kể từ ngày D"; expose it as a real comparison period so the
    # planner cannot reinterpret the request as D-N..D-1 vs D+1..D+N.
    if _COMPARE_RE.search(normalize_time_text(question)):
        event_periods = [p for p in periods if p.get("ok") and p.get("prev_start") and p.get("prev_end")]
        for p in event_periods:
            key = (p["prev_start"], p["prev_end"])
            if key not in seen:
                seen.add(key)
                periods.append(_period(
                    f"{p.get('mention', '')} — kỳ N ngày ngay trước mốc",
                    datetime.date.fromisoformat(p["prev_start"]),
                    datetime.date.fromisoformat(p["prev_end"]),
                    "N ngày ngay trước D (D-N đến D-1; không gồm ngày tăng giá)",
                ))
    this_period = [p for p in periods if p.get("ok") and p["start"] != "2000-01-01" and p["end"] == as_of_date.strip()
                   and p["start"] != p["end"]]
    if this_period and not re.search(r"\bcon\s*(?:no|lai|ton|hang)|\bton\b|chua\s*(?:tra|giao|dong)", s):
        periods = [p for p in periods if not (p.get("ok") and p["start"] == "2000-01-01")]
    days = [p for p in periods if p.get("ok") and p["rule"] in ("ngày cụ thể", "ngày không ghi năm", "hôm nay")]
    if len(days) == 1 and len([p for p in periods if p.get("ok")]) == 1:
        d = datetime.date.fromisoformat(days[0]["start"])
        n_win = _EVENT_WINDOW_RE.search(s)
        if n_win and re.search(r"gia|ke\s*tu|sau\s*khi|truoc\s*do|lien\s*truoc", s):
            # price change on day D: N days from D (incl.) vs the N days right before D
            n = int(n_win.group(1))
            periods.append(_period(f"{n} ngày kể từ {d.isoformat()}", d, d + datetime.timedelta(days=n - 1), f"{n} ngày kể từ D (gồm D)"))
            periods.append(_period(f"{n} ngày ngay trước {d.isoformat()}", d - datetime.timedelta(days=n), d - datetime.timedelta(days=1),
                                   f"{n} ngày liền trước D"))
        elif _STATE_RE.search(s) and not re.search(r"\btrong\s*ngay\b|phat\s*sinh", s):
            # "tại ngày X còn nợ / quá hạn / tồn": the state at the end of X (§2)
            days[0].update(start="2000-01-01", rule=_BALANCE_RULE)
    if _CMP_YEAR_RE.search(s):  # "năm trước" of "cùng kỳ năm trước" is not a period of its own
        periods = [p for p in periods if not (p.get("ok") and p["rule"] == "cả năm trước")]
    ok = [p for p in periods if p.get("ok")]
    if not ok:
        return periods
    compare = bool(_COMPARE_RE.search(s))
    anchors = [p for p in ok if p["rule"] not in _PREV_RULES]
    main = anchors[0] if compare and anchors else ok[0]
    if main is not ok[0]:  # "so vs tháng trước, dthu tháng 3/2025": the explicit period leads
        periods.remove(main)
        periods.insert(0, main)
        ok = [p for p in periods if p.get("ok")]
    st, en = datetime.date.fromisoformat(main["start"]), datetime.date.fromisoformat(main["end"])
    w = compute_temporal_windows(as_of_date, cal)

    if main["rule"].startswith(("tháng này", "từ đầu tháng")):
        for p in ok[1:]:
            if p["rule"] == "cả tháng trước":
                p["start"], p["end"] = w["thang_truoc_cung_so_ngay"]
                p["rule"] = "tháng trước, CÙNG SỐ NGÀY với tháng này (§2)"
                p["role"] = "so sánh"
        if (re.search(r"cung\s*ky\s*thang\s*truoc", s) or _CMP_PREV_RE.search(s)) and len(ok) == 1:
            a, b = w["thang_truoc_cung_so_ngay"]
            periods.append(_period("cùng kỳ tháng trước", datetime.date.fromisoformat(a), datetime.date.fromisoformat(b),
                                   "tháng trước, cùng số ngày với tháng này (§2)"))
    elif main["rule"] in _EXPLICIT_RULES and compare:
        # relative words after an explicit period are relative to that period
        for p in ok[1:]:
            if p["rule"] == "cả tháng trước" and main["rule"] == "cả tháng có ghi năm":
                a, b = _month_before(st)
                p.update(start=a.isoformat(), end=b.isoformat(), rule=f"cả tháng liền trước tháng {st.month}/{st.year}", role="so sánh")
            elif p["rule"] == "cả quý trước" and main["rule"] == "cả quý có ghi năm":
                a = _shift_months(st, -3)
                p.update(start=a.isoformat(), end=(st - datetime.timedelta(days=1)).isoformat(), rule="cả quý liền trước", role="so sánh")
        if _CMP_PREV_RE.search(s) and len(ok) == 1:
            if main["rule"] == "cả tháng có ghi năm":
                a, b = _month_before(st)
                periods.append(_period("tháng liền trước", a, b, f"cả tháng liền trước tháng {st.month}/{st.year}"))
            elif main["rule"] == "cả quý có ghi năm":
                periods.append(_period("quý liền trước", _shift_months(st, -3), st - datetime.timedelta(days=1), "cả quý liền trước"))
    if _CMP_YEAR_RE.search(s):
        p_st, p_en = _shift_months(st, -12), _shift_months(en, -12)
        if main["rule"] in ("cả tháng có ghi năm", "cả quý có ghi năm"):
            p_en = get_month_bounds(p_en.year, p_en.month)[1]
        if len(ok) == 1:
            periods.append(_period("cùng kỳ năm trước", p_st, p_en, "cùng kỳ năm trước của kỳ chính"))
    return periods


def render_periods(periods: List[Dict[str, Any]]) -> str:
    if not periods:
        return "- (câu hỏi không nêu kỳ thời gian)"
    lines = []
    for i, p in enumerate(periods, 1):
        if p.get("ok"):
            role = f" [{p['role']}]" if p.get("role") else ""
            note = f"; {p['note']}" if p.get("note") else ""
            prev = f"; kỳ ngay trước cùng số ngày: `{p['prev_start']}` .. `{p['prev_end']}`" if p.get("prev_start") else ""
            lines.append(f"- Kỳ {i}{role} \"{p['mention']}\": `{p['start']}` .. `{p['end']}` ({p['rule']}{note}{prev})")
        else:
            lines.append(f"- Kỳ {i} \"{p['mention']}\": CHƯA GIẢI ĐƯỢC ({p.get('error', '')}) — tự quy đổi theo §2")
    return "\n".join(lines)


def _plus(day: str, n: int) -> str:
    """Exclusive bounds (`< 2026-06-20` for a period ending 2026-06-19) are fine."""
    try:
        return (datetime.date.fromisoformat(day) + datetime.timedelta(days=n)).isoformat()
    except ValueError:
        return day


_DATE_LIT_RE = re.compile(r"\b(20\d\d)-(\d{2})(?:-(\d{2}))?\b")


def dates_outside_periods(texts: List[str], periods: List[Dict[str, Any]]) -> List[str]:
    """Date literals of a plan that fall outside every resolved period of the question.
    Checked only when every period resolved (an unresolved one may need any date). '2000-01-01' (start of
    data for balances) is always allowed; a 'YYYY-MM' literal needs its month to overlap a period."""
    ok = [p for p in periods if p.get("ok")]
    if not ok or len(ok) != len(periods):
        return []
    spans = [(p["start"], p["end"]) for p in ok] + [(p["prev_start"], p["prev_end"]) for p in ok if p.get("prev_start")]
    bad: List[str] = []
    for t in texts:
        for m in _DATE_LIT_RE.finditer(str(t)):
            lit = m.group(0)
            if lit.startswith("2000-01-01"):
                continue
            if m.group(3):
                try:
                    datetime.date.fromisoformat(lit)
                except ValueError:  # 2026-02-29, 2025-04-31
                    if lit not in bad:
                        bad.append(lit)
                    continue
            lo, hi = (lit, lit) if m.group(3) else (lit + "-01", lit + "-31")
            if not any(lo <= _plus(en, 1) and hi >= _plus(st, -1) for st, en in spans) and lit not in bad:
                bad.append(lit)
    return bad
