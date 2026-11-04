"""Rulebook retrieval: split `rulebook.md` into rule units and pick the ones a question needs.

The rulebook ships with every split (train / public / private test) and grows between them (public test
adds whole industries and ranking definitions such as "khách sộp nhất", "giờ cao điểm"). Pasted whole
into the system prompt it is ~5-6k tokens the model mostly skims; the exact rows that decide an answer
("Bán chạy", "Bằng nhau", "Đơn COD ...") get lost. This index makes those rows explicit per question:

- core rules (always): preamble, §1 valid-order / revenue rows, §8 status rows, §9 rounding / ordering /
  tie-break bullets — the output-ranking rules every list or "nhất" question depends on;
- industry rules: the §6 subsection(s) of the shop's industry, detected from README + schema text;
- question rules: rows whose key phrase occurs in the question (placeholders like N, X, <đơn vị> match
  any word) plus BM25 over syllable unigrams/bigrams of the rule text.

Parsing is generic over the markdown layout (## sections, ### subsections, | key | value | rows, bullets,
paragraphs), so a test-split rulebook with new rows or sections is indexed without code changes.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.schema import strip_accents


# Distinctive words of each known industry, matched (accent-insensitive) in the shop's README, headers and
# item names. Keys are substrings of the rulebook's "### <ngành>" titles.
_INDUSTRY_VOCAB: Dict[str, List[str]] = {
    "ca phe": ["ca phe", "tra sua", "bac xiu", "topping", "tran chau", "matcha", "espresso", "latte", "sinh to"],
    "nha thuoc": ["thuoc ke don", "ke don", "hoat chat", "han dung", "han su dung", "paracetamol", "siro", "vien sui"],
    "vat lieu": ["xi mang", "gach", "thep", "cat xay", "da 1x2", "ngoi", "lan giao", "luot giao", "vat lieu"],
    "me va be": ["bim", "ta dan", "ta quan", "sua bot", "so sua", "size bim", "binh sua", "ngay dang ky"],
    "sua xe": ["sua xe", "bien so", "lam gi", "nhot", "bao duong", "phieu sua", "dong xe", "thay vo", "ruot xe"],
    "dien thoai": ["iphone", "samsung", "xiaomi", "oppo", "imei", "tra gop", "may cu", "dien thoai"],
}


@dataclass
class RuleUnit:
    uid: int
    section: str  # "## 3. Xếp hạng"
    subsection: str  # "### Nhà thuốc" or ""
    header: str  # table header lines ("| Luật | Mặc định |\n|---|---|"), "" for bullets/paragraphs
    key: str  # left cell of a table row ("" for bullets/paragraphs)
    text: str  # raw markdown line(s)
    key_patterns: List[re.Pattern] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)


_SEC_NUM_RE = re.compile(r"^##\s*(\d+)\.")
# Words in a rule key that stand for "any value": X, N, D, M/Y, <đơn vị>, k
_PLACEHOLDER_RE = re.compile(r"<[^>]+>|\b[XNDYMQk]\b")
# Generic words that make a key phrase too weak to count as a hit on their own
_WEAK_PHRASES = {"luat", "mac dinh", "cach ghi", "hieu la", "cach noi", "nghia", "tu", "type", "format"}


def _ascii(s: str) -> str:
    s = re.sub(r"[*`_]", " ", s)
    return re.sub(r"\s+", " ", strip_accents(s)).strip()


# Chat shorthand seen in questions ("dthu th5 bn z", "nhìu nhứt") -> rulebook wording
_SHORTHAND = [
    (r"\bdthu\b|\bdt\b", "doanh thu"),
    (r"\b(bn|bnh|bnhiu|bnhieu|bao nhiu|nhiu)\b", "bao nhieu"),
    (r"\bth\s*(?=\d)", "thang "),
    (r"\bt(?=\d{1,2}/)", "thang "),
    (r"\b(dc|dk|duoc)\b", "duoc"),
    (r"\b(ko|k|hok|khong)\b", "khong"),
    (r"\bsl\b", "so luong"),
    (r"\bkh\b", "khach"),
    (r"\bnv\b", "nhan vien"),
    (r"\btrc\b", "truoc"),
    (r"\bhqua\b", "hom qua"),
    (r"\bhnay\b", "hom nay"),
    (r"\b(ban|thu) duoc tong( cong)?\b", r"\1 duoc"),
    (r"\bduoc may\b", "duoc bao nhieu"),
    (r"\bvs\b", "voi"),
]


def _normalize_question(q: str) -> str:
    s = _ascii(q).lower()
    s = s.replace("nhiu", "nhieu").replace("nhut", "nhat")
    for pat, rep in _SHORTHAND:
        s = re.sub(pat, rep, s)
    return re.sub(r"\s+", " ", s).strip()


# Question filler that says nothing about which rule applies
_STOP = {
    "la", "cua", "trong", "thang", "nam", "ngay", "bao", "nhieu", "may", "thi", "va", "cac", "nhung", "mot", "co",
    "cho", "hoi", "oi", "z", "vay", "nha", "nhi", "a", "e", "ad", "shop", "tiem", "tong", "cong", "the", "nao", "o",
    "den", "tu", "toi", "duoc", "ban", "hang", "cua_hang", "bao_nhieu", "tong_cong",
}


def _tokens(s: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", _ascii(s))
    grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return [t for t in grams if t not in _STOP and not t.isdigit()]


def _key_patterns(key: str) -> List[re.Pattern]:
    """'Tết năm Y, dịp Tết, mùa Tết' -> 3 accent-insensitive patterns; placeholders match one or two words."""
    pats: List[re.Pattern] = []
    clean = re.sub(r"\*\*|`", "", key)
    for part in re.split(r",|;|/(?=\s)|\s+hoặc\s+", clean):
        part = part.strip()
        if not part:
            continue
        holes = _PLACEHOLDER_RE.split(part)
        pieces = [_ascii(h) for h in holes]
        if not any(p for p in pieces):
            continue
        # a placeholder is a unit / number / date, never the money word ("bán được bao nhiêu tiền")
        body = r"(?!tien\b)(?:\S+\s?){1,2}".join(re.escape(p) for p in pieces)
        literal = " ".join(p for p in pieces if p)
        if literal in _WEAK_PHRASES or len(literal) < 4:
            continue
        pats.append(re.compile(r"(?<![a-z0-9])" + body.strip() + r"(?![a-z0-9])"))
    return pats


def parse_rulebook(text: str) -> List[RuleUnit]:
    units: List[RuleUnit] = []
    section, subsection, header = "", "", ""
    header_lines: List[str] = []
    para: List[str] = []

    def add(key: str, raw: str, hdr: str) -> None:
        u = RuleUnit(uid=len(units), section=section, subsection=subsection, header=hdr, key=key, text=raw)
        u.key_patterns = _key_patterns(key) if key else []
        u.tokens = _tokens(key) * 3 + _tokens(raw) + _tokens(subsection)
        units.append(u)

    def flush_para() -> None:
        if para:
            add("", "\n".join(para), "")
            para.clear()

    for line in text.splitlines():
        s = line.rstrip()
        if s.startswith("## ") or s.startswith("# "):
            flush_para()
            if s.startswith("## "):
                section, subsection = s, ""
            header, header_lines = "", []
            continue
        if s.startswith("### "):
            flush_para()
            subsection, header, header_lines = s, "", []
            continue
        if s.startswith("|"):
            flush_para()
            cells = [c.strip() for c in s.strip("|").split("|")]
            if re.match(r"^\|\s*:?-{2,}", s):
                header_lines.append(s)
                header = "\n".join(header_lines)
                continue
            if not header:  # first row of a table = column titles
                header_lines = [s]
                continue
            add(cells[0], s, header)
            continue
        header, header_lines = "", []
        if not s.strip():
            flush_para()
            continue
        if re.match(r"^\s*[-*]\s+", s):
            flush_para()
            m = re.match(r"^\s*[-*]\s+\*\*([^*]+)\*\*", s)
            add(m.group(1) if m else "", s, "")
            continue
        para.append(s)
    flush_para()
    return units


def _section_no(u: RuleUnit) -> Optional[int]:
    m = _SEC_NUM_RE.match(u.section)
    return int(m.group(1)) if m else None


class RulebookIndex:
    def __init__(self, text: str) -> None:
        self.text = text
        self.units = parse_rulebook(text)
        n = max(len(self.units), 1)
        df: Counter = Counter()
        for u in self.units:
            df.update(set(u.tokens))
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._avg_len = sum(len(u.tokens) for u in self.units) / n
        self._tf = [Counter(u.tokens) for u in self.units]

    # ------------------------------------------------------------------ selection
    def core_ids(self) -> Set[int]:
        """Rules every question needs: preamble ('Hôm nay' = as_of_date), §1 order validity / revenue,
        §8 file conventions, §9 answer format, rounding, list order and tie-breaks."""
        ids: Set[int] = set()
        for u in self.units:
            no = _section_no(u)
            if not u.section:
                ids.add(u.uid)
            elif no == 1 and re.search(r"don tinh vao doanh thu|doanh thu mot don|don thuoc ky nao|so don\b", _ascii(u.key).lower()):
                ids.add(u.uid)
            elif no == 8:
                ids.add(u.uid)
            elif no == 9 and not u.header:  # bullets / paragraphs; the format table is enforced in code
                ids.add(u.uid)
        return ids

    def industry_ids(self, business_text: str) -> Set[int]:
        """§6-style subsections of the shop's industry. Known industries are recognised by vocabulary in the
        shop's own data (README, column headers, item names: "xi măng", "iPhone ... GB", "biển số"); a
        subsection not in _INDUSTRY_VOCAB (new in a test split) falls back to its name appearing in the README
        / data. Industry rows are short, so a spare match costs little; a missed one costs an answer."""
        bt = " " + _ascii(business_text).lower() + " "
        by_sub: Dict[str, List[RuleUnit]] = {}
        for u in self.units:
            if u.subsection:
                by_sub.setdefault(u.subsection, []).append(u)
        ids: Set[int] = set()
        for sub, us in by_sub.items():
            name = _ascii(sub.lstrip("# ")).lower()
            vocab = next((v for key, v in _INDUSTRY_VOCAB.items() if key in name), None)
            named = bool(re.search(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", bt))
            if vocab is not None:
                hits = sum(1 for w in vocab if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", bt))
                ok = named or hits >= 2
            else:
                ok = named
            if ok:
                ids.update(u.uid for u in us)
        return ids

    def _retrievable(self, u: RuleUnit) -> bool:
        # §9 type/format table is enforced by the answer formatter; it only adds noise here
        return not (_section_no(u) == 9 and u.header)

    def score(self, question: str) -> List[Tuple[float, RuleUnit]]:
        qa = _normalize_question(question)
        q_tokens = set(_tokens(qa))
        k1, b = 1.2, 0.75
        out: List[Tuple[float, RuleUnit]] = []
        for u, tf in zip(self.units, self._tf):
            if not self._retrievable(u):
                continue
            s = 0.0
            for t in q_tokens:
                f = tf.get(t)
                if not f:
                    continue
                w = self._idf.get(t, 0.0) * (2.0 if "_" in t else 1.0)
                s += w * f * (k1 + 1) / (f + k1 * (1 - b + b * len(u.tokens) / self._avg_len))
            if any(p.search(qa) for p in u.key_patterns):
                s += 25.0
            out.append((s, u))
        out.sort(key=lambda x: (-x[0], x[1].uid))
        return out

    def retrieve(
        self, question: str, k: int = 6, exclude: Iterable[int] = (), min_score: float = 8.0, rel: float = 0.3
    ) -> List[RuleUnit]:
        """Top rules for the question; rows far below the best match (common words only) are dropped."""
        skip = set(exclude)
        picked: List[RuleUnit] = []
        scored = self.score(question)
        floor = max(min_score, rel * scored[0][0]) if scored else min_score
        for s, u in scored:
            if s < floor or len(picked) >= k:
                break
            if u.uid not in skip:
                picked.append(u)
        return picked

    def output_rule_ids(self, question: str) -> Set[int]:
        """§9 answer-shape rules the question triggers: list order / tie-break for rankings and lists,
        table columns for "bảng / từng", rounding for averages and percentages."""
        qa = _normalize_question(question)
        want: List[str] = []
        if re.search(r"\btop\b|nhat\b|xep|liet ke|danh sach|nhung (mat hang|khach|mon)|\bcac\b|\bnao\b", qa):
            want += ["danh sach", "bang nhau"]
        if re.search(r"\bbang\b|tung (nguoi|khach|mat hang|thang|nhan vien|tho)|moi (khach|thang|nhan vien|tho)", qa):
            want += ["bang"]
        if re.search(r"trung binh|binh quan|%|phan tram|ti le|ty le|ti trong", qa):
            want += ["lam tron"]
        ids: Set[int] = set()
        for u in self.units:
            if _section_no(u) == 9 and not u.header and u.key:
                if _ascii(u.key).lower().rstrip(":").strip() in want:
                    ids.add(u.uid)
        return ids

    def question_rule_ids(self, question: str, exclude: Iterable[int] = (), k: int = 6) -> List[int]:
        ids = [u.uid for u in self.retrieve(question, k=k, exclude=exclude)]
        ids += [i for i in sorted(self.output_rule_ids(question)) if i not in ids]
        return ids

    # ------------------------------------------------------------------ rendering
    def render(self, ids: Iterable[int]) -> str:
        """Selected units in rulebook order, under their section / subsection / table headers."""
        chosen = sorted(set(ids))
        lines: List[str] = []
        cur_sec = cur_sub = cur_hdr = None
        for uid in chosen:
            u = self.units[uid]
            if u.section != cur_sec:
                if u.section:
                    lines.append(("\n" if lines else "") + u.section)
                cur_sec, cur_sub, cur_hdr = u.section, None, None
            if u.subsection != cur_sub:
                if u.subsection:
                    lines.append(u.subsection)
                cur_sub, cur_hdr = u.subsection, None
            if u.header != cur_hdr:
                if u.header:
                    lines.append(u.header)
                cur_hdr = u.header
            lines.append(u.text)
        return "\n".join(lines).strip()

    def lookup(self, query: str, k: int = 5) -> Dict[str, object]:
        """`rulebook(arg)` tool: the best matching rule rows for a phrase."""
        units = self.retrieve(query, k=k, min_score=1.0, rel=0.0)
        if not units:
            return {"ok": False, "query": query, "error": "Không có luật nào khớp; luật mặc định ở Mục I vẫn áp dụng."}
        return {
            "ok": True,
            "query": query,
            "rules": [
                {"muc": (u.subsection or u.section).lstrip("# "), "luat": re.sub(r"\s+", " ", u.text.strip("| "))}
                for u in units
            ],
        }


def business_profile_text(readme: str, table_headers: Sequence[str]) -> str:
    return readme + "\n" + " ".join(table_headers)
