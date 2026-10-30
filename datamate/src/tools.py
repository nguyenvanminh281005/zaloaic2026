from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from src.ingest import BusinessDatabase
from src.rulebook_index import RulebookIndex
from src.schema import BusinessSchemaProfile, strip_accents
from src.temporal import SolarLunarCalendar
from src.time_resolver import extract_time_phrases, resolve_time_phrase  # noqa: F401  (re-exported)

# Deterministic tools the LLM planner can call. Each tool takes a single string `arg`
# and returns a JSON-serializable observation dict ({"ok": bool, ...}).

TOOL_SPECS: Dict[str, str] = {
    "resolve_entity": "arg = cụm từ thực thể trong câu hỏi (tên hàng/khách/NCC/nhóm/hoạt chất/đơn vị...). "
    "Trả về giá trị CHÍNH XÁC trong DB (bảng.cột = giá trị) + MÃ khoá (ma_*) + các bảng chứa mã đó.",
    "resolve_time": "arg = cụm từ thời gian trong câu hỏi (vd 'tháng 1/2025', 'tuần rồi', 'Tết năm ngoái', 'hôm qua'). "
    "Trả về start/end dạng YYYY-MM-DD theo rulebook.",
    "distinct_values": "arg = 'bang.cot'. Trả về 10 giá trị phổ biến nhất kèm số dòng — dùng cho cột trạng thái/kênh/phương thức.",
    "join_path": "arg = 'bang_a,bang_b'. Trả về điều kiện JOIN đã kiểm chứng giữa 2 bảng (trực tiếp hoặc qua 1 bảng trung gian).",
    "describe_table": "arg = 'bang'. Trả về danh sách cột, kiểu và 3 dòng mẫu.",
    "rulebook": "arg = cụm từ khái niệm trong câu hỏi (vd 'khách sộp nhất', 'tuổi nợ', 'giờ cao điểm', 'đợt giao'). "
    "Trả về các dòng luật khớp nhất trong rulebook (định nghĩa, cách xếp hạng, cách làm tròn).",
}

_MAX_ENTITY_MATCHES = 5
_PREVIEW = 10  # max items of any tool output shown to the LLM


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _is_text(col_type: str) -> bool:
    return "VARCHAR" in col_type.upper()


def _is_key_col(col: str) -> bool:
    return col == "ma" or col.startswith("ma_") or col.endswith("_id") or col in ("id", "sku", "code")


_JOIN_KEY_RE = re.compile(r"^(ma|so_|id|sku|code)|(_id|_code|_ma|_sku|_ct|_phieu)$")
# Item-name columns: some shops' sales lines only carry the item name; spellings are unified at ingest (§8)
_NAME_KEY_RE = re.compile(r"^(ten_?(san_pham|sp|hang|hang_hoa|mat_hang|mon|thuoc)|san_pham|mat_hang|product|tenhang|hang_hoa)$")


def join_key_columns(db: BusinessDatabase, table: str) -> List[str]:
    """Text columns that look like identifiers (ma_*, so_phieu, so_ct, *_id, sku...)."""
    return [
        c
        for c, t in db.tables[table].column_types.items()
        if _is_text(t) and (_JOIN_KEY_RE.search(c) or _NAME_KEY_RE.match(c))
    ]


def is_unique_key(db: BusinessDatabase, table: str, col: str, cache: Dict[Tuple[str, str], bool]) -> bool:
    """~unique (tolerates a few duplicated export rows): the table is the '1' side of a join on col."""
    if (table, col) not in cache:
        try:
            n, nd = db.conn.execute(
                f"SELECT COUNT({_q(col)}), COUNT(DISTINCT {_q(col)}) FROM {_q(table)}"
            ).fetchone()
            cache[(table, col)] = bool(n) and nd >= 0.995 * n
        except Exception:
            cache[(table, col)] = False
    return cache[(table, col)]


def find_direct_joins(
    db: BusinessDatabase, a: str, b: str, cache: Dict[Tuple[str, str], List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """Verified join keys between two tables: identifier-like text columns whose values overlap
    (names may differ, e.g. don_hang.ma_chung_tu = chi_tiet_don.ma_don_hang)."""
    if (a, b) in cache:
        return cache[(a, b)]
    joins: List[Dict[str, Any]] = []
    for ca in join_key_columns(db, a):
        for cb in join_key_columns(db, b):
            try:
                n_a, n_b, hit_a, hit_b = db.conn.execute(
                    f"WITH x AS (SELECT DISTINCT CAST({_q(ca)} AS VARCHAR) v FROM {_q(a)} WHERE {_q(ca)} IS NOT NULL), "
                    f"y AS (SELECT DISTINCT CAST({_q(cb)} AS VARCHAR) v FROM {_q(b)} WHERE {_q(cb)} IS NOT NULL) "
                    f"SELECT (SELECT COUNT(*) FROM x), (SELECT COUNT(*) FROM y), "
                    f"(SELECT COUNT(*) FROM x WHERE v IN (SELECT v FROM y)), "
                    f"(SELECT COUNT(*) FROM y WHERE v IN (SELECT v FROM x))"
                ).fetchone()
            except Exception:
                continue
            if not (n_a and n_b) or hit_a < 3:
                continue
            overlap = max(hit_a / n_a, hit_b / n_b)
            if overlap >= 0.8:
                joins.append({"on": f"{a}.{ca} = {b}.{cb}", "overlap": round(overlap, 3), "left": ca, "right": cb})
    joins.sort(key=lambda j: (-j["overlap"], j["on"]))
    cache[(a, b)] = joins
    return joins


_SKIP_ENTITY_COL_RE = re.compile(r"trang_thai|tinh_trang|status|xu_ly|dvt|don_vi|ghi_chu|thoi_gian|ngay")
_STATUS_COL_RE = re.compile(r"trang_thai|tinh_trang|status|xu_ly|loai_ban|kenh|hinh_thuc|phuong_thuc|thanh_toan")


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


class ToolBox:
    """Executes planner tool calls against one business' in-memory DuckDB."""

    def __init__(
        self,
        db: BusinessDatabase,
        profile: BusinessSchemaProfile,
        cal: Optional[SolarLunarCalendar] = None,
        rules: Optional[RulebookIndex] = None,
    ) -> None:
        self.db = db
        self.profile = profile
        self.cal = cal
        self.rules = rules
        self._tools: Dict[str, Callable[[str, str], Dict[str, Any]]] = {
            "resolve_entity": self.resolve_entity,
            "resolve_time": self.resolve_time,
            "distinct_values": self.distinct_values,
            "join_path": self.join_path,
            "describe_table": self.describe_table,
            "rulebook": self.rulebook,
        }
        self._join_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    # ------------------------------------------------------------------ auto lookups
    def auto_entity_mentions(self, question: str, k: int = 3) -> List[str]:
        """DB values (names, codes, groups...) that literally occur in the question, longest first.
        Status and unit columns are skipped: their values come from `status_columns` / the schema."""
        q_norm = unicodedata.normalize("NFC", question).lower()
        q_ascii = strip_accents(question)
        scored: Dict[str, float] = {}
        for e in self.profile.value_entries:
            if _SKIP_ENTITY_COL_RE.search(e.column_name) or len(e.raw_value) < 4:
                continue
            if e.norm_lower in q_norm:
                sc = 100.0
            elif len(e.norm_ascii) >= 5 and e.norm_ascii in q_ascii:
                sc = 95.0
            elif len(e.norm_ascii) >= 8:
                sc = fuzz.partial_ratio(e.norm_ascii, q_ascii)
                if sc < 92.0:
                    continue
            else:
                continue
            scored[e.raw_value] = max(scored.get(e.raw_value, 0.0), sc + min(len(e.raw_value), 40) / 100.0)
        ranked = sorted(scored, key=lambda v: (-scored[v], v))
        picked: List[str] = []
        for v in ranked:
            # drop values contained in an already picked longer value ("Mì Omachi" inside "Mì Omachi sườn hầm")
            if any(strip_accents(v) in strip_accents(p) for p in picked):
                continue
            picked.append(v)
            if len(picked) >= k:
                break
        return picked

    def status_columns(self, limit: int = 4) -> List[str]:
        cols: List[str] = []
        for (t, c), vals in sorted(self.profile.low_cardinality_values.items()):
            if _STATUS_COL_RE.search(c) and len(vals) >= 2:
                cols.append(f"{t}.{c}")
        return cols[:limit]

    # ------------------------------------------------------------------ dispatch
    def call(self, tool: str, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        fn = self._tools.get(tool)
        if fn is None:
            return {"ok": False, "error": f"Tool không tồn tại: {tool}. Tool hợp lệ: {sorted(self._tools)}"}
        try:
            return fn((arg or "").strip(), as_of_date)
        except Exception as e:  # tools must never crash the pipeline
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ------------------------------------------------------------------ helpers
    def _split_table_col(self, arg: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        s = arg.replace('"', "").replace("`", "").strip()
        if "." not in s:
            return None, None, f"arg phải có dạng 'bang.cot', nhận được: {arg!r}"
        tname, col = s.split(".", 1)
        tname, col = tname.strip(), col.strip()
        tmeta = self.db.tables.get(tname)
        if tmeta is None:
            return None, None, f"Bảng không tồn tại: {tname}. Bảng hợp lệ: {sorted(self.db.tables)}"
        if col not in tmeta.column_types:
            return None, None, f"Cột không tồn tại: {tname}.{col}. Cột hợp lệ: {list(tmeta.column_types)}"
        return tname, col, None

    def _key_cols(self, tname: str) -> List[str]:
        tmeta = self.db.tables[tname]
        return [c for c, t in tmeta.column_types.items() if _is_key_col(c) and t.upper().strip('"') != "NULL"]

    def _tables_containing_value(self, value: Any, skip: Tuple[str, str]) -> List[str]:
        hits: List[str] = []
        for tname in self.db.tables:
            for col in self._key_cols(tname):
                if (tname, col) == skip:
                    continue
                try:
                    n = self.db.conn.execute(
                        f"SELECT COUNT(*) FROM {_q(tname)} WHERE CAST({_q(col)} AS VARCHAR) = ?",
                        [str(value)],
                    ).fetchone()[0]
                except Exception:
                    continue
                if n:
                    hits.append(f"{tname}.{col}")
        return hits

    # ------------------------------------------------------------------ tools
    def resolve_entity(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        if not arg:
            return {"ok": False, "error": "arg rỗng"}
        m_norm = unicodedata.normalize("NFC", arg).lower()
        m_ascii = strip_accents(arg)

        scored: List[Tuple[float, Any]] = []
        for entry in self.profile.value_entries:
            if entry.norm_lower == m_norm:
                score = 100.0
            elif entry.norm_ascii == m_ascii:
                score = 97.0
            else:
                score = max(
                    fuzz.token_sort_ratio(entry.norm_lower, m_norm),
                    0.95 * fuzz.token_sort_ratio(entry.norm_ascii, m_ascii),
                    # mention contained in a longer DB value (e.g. 'trà sữa' -> 'Trà sữa trân châu'); a shorter DB
                    # value inside the mention ('Amoxicillin' in 'amoxicillin 500mg') ranks below the full product
                    (0.9 if len(m_norm) <= len(entry.norm_lower) else 0.85) * fuzz.partial_ratio(m_norm, entry.norm_lower)
                    if len(m_norm) >= 4
                    else 0.0,
                )
            if score >= 70.0:
                scored.append((score, entry))
        scored.sort(key=lambda x: (-x[0], len(x[1].raw_value), x[1].table_name, x[1].column_name))

        # Group identical values across tables: one match per (value), listing every table.column holding it.
        matches: List[Dict[str, Any]] = []
        by_value: Dict[str, Dict[str, Any]] = {}
        for score, e in scored:
            m = by_value.get(e.raw_value)
            if m is None:
                if len(matches) >= _MAX_ENTITY_MATCHES:
                    continue
                m = {"value": e.raw_value, "score": round(score, 1), "found_in": [], "keys": []}
                by_value[e.raw_value] = m
                matches.append(m)
            m["found_in"].append(f"{e.table_name}.{e.column_name}")

            # Expand to identifying key codes on the same row (e.g. ten_hang -> ma_hang = 'SP0017')
            for kcol in self._key_cols(e.table_name):
                if kcol == e.column_name:
                    continue
                try:
                    rows = self.db.conn.execute(
                        f"SELECT DISTINCT {_q(kcol)} FROM {_q(e.table_name)} WHERE {_q(e.column_name)} = ? "
                        f"AND {_q(kcol)} IS NOT NULL LIMIT 4",
                        [e.raw_value],
                    ).fetchall()
                except Exception:
                    continue
                # A key column identifies the entity only if the value maps to <= 3 codes
                if not rows or len(rows) > 3:
                    continue
                for (code,) in rows:
                    key = {"column": f"{e.table_name}.{kcol}", "code": _jsonable(code)}
                    if any(k["code"] == key["code"] for k in m["keys"]):
                        continue
                    key["also_in"] = self._tables_containing_value(code, (e.table_name, kcol))
                    m["keys"].append(key)

        if not matches:
            return {"ok": False, "mention": arg, "error": "Không tìm thấy giá trị nào trong DB khớp với cụm từ này."}
        return {"ok": True, "mention": arg, "matches": matches}

    def rulebook(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        if self.rules is None:
            return {"ok": False, "error": "Rulebook đã có đầy đủ ở Mục I của system prompt."}
        return self.rules.lookup(arg)

    def resolve_time(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        return resolve_time_phrase(arg, as_of_date, self.cal)

    def distinct_values(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        tname, col, err = self._split_table_col(arg)
        if err:
            return {"ok": False, "error": err}
        n_distinct = self.db.conn.execute(f"SELECT COUNT(DISTINCT {_q(col)}) FROM {_q(tname)}").fetchone()[0]
        rows = self.db.conn.execute(
            f"SELECT {_q(col)}, COUNT(*) AS n FROM {_q(tname)} GROUP BY 1 ORDER BY n DESC, 1 LIMIT {_PREVIEW}"
        ).fetchall()
        vals = [{"value": _jsonable(v), "rows": int(n)} for v, n in rows]
        return {"ok": True, "column": f"{tname}.{col}", "values": vals, "total_distinct": int(n_distinct)}

    def _direct_joins(self, a: str, b: str) -> List[Dict[str, Any]]:
        return [
            {"on": j["on"], "overlap": j["overlap"]} for j in find_direct_joins(self.db, a, b, self._join_cache)
        ]

    def join_path(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        parts = [p.strip().replace('"', "").replace("`", "") for p in re.split(r"[,;\s]+", arg) if p.strip()]
        if len(parts) != 2:
            return {"ok": False, "error": "arg phải có dạng 'bang_a,bang_b'"}
        a, b = parts
        for t in (a, b):
            if t not in self.db.tables:
                return {"ok": False, "error": f"Bảng không tồn tại: {t}. Bảng hợp lệ: {sorted(self.db.tables)}"}
        direct = self._direct_joins(a, b)
        if direct:
            return {"ok": True, "tables": [a, b], "path": [direct[0]], "alternatives": direct[1:3]}
        for mid in sorted(self.db.tables):
            if mid in (a, b):
                continue
            left, right = self._direct_joins(a, mid), self._direct_joins(mid, b)
            if left and right:
                return {"ok": True, "tables": [a, mid, b], "path": [left[0], right[0]]}
        return {"ok": False, "tables": [a, b], "error": "Không tìm thấy cột khoá chung để JOIN 2 bảng này."}

    def describe_table(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        tname = arg.replace('"', "").replace("`", "").strip()
        tmeta = self.db.tables.get(tname)
        if tmeta is None:
            return {"ok": False, "error": f"Bảng không tồn tại: {tname}. Bảng hợp lệ: {sorted(self.db.tables)}"}
        cols = [
            {"column": c, "header": tmeta.column_mapping.get(c, c), "type": t}
            for c, t in tmeta.column_types.items()
            if t.upper().strip('"') != "NULL"
        ]
        rel = self.db.conn.execute(f"SELECT * FROM {_q(tname)} LIMIT 3")
        names = [d[0] for d in rel.description]
        samples = [{k: _jsonable(v) for k, v in zip(names, r)} for r in rel.fetchall()]
        return {"ok": True, "table": tname, "row_count": tmeta.row_count, "columns": cols, "samples": samples}
