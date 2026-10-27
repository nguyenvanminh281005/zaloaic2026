from __future__ import annotations

import datetime
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from src.ingest import BusinessDatabase
from src.schema import BusinessSchemaProfile, strip_accents
from src.temporal import (
    SolarLunarCalendar,
    compute_temporal_windows,
    get_month_bounds,
    get_quarter_bounds,
    resolve_unqualified_month,
    resolve_unqualified_quarter,
)

# Deterministic tools the LLM planner can call. Each tool takes a single string `arg`
# and returns a JSON-serializable observation dict ({"ok": bool, ...}).

TOOL_SPECS: Dict[str, str] = {
    "resolve_entity": "arg = cụm từ thực thể trong câu hỏi (tên hàng/khách/NCC/nhóm/hoạt chất/đơn vị...). "
    "Trả về giá trị CHÍNH XÁC trong DB (bảng.cột = giá trị) + MÃ khoá (ma_*) + các bảng chứa mã đó.",
    "resolve_time": "arg = cụm từ thời gian trong câu hỏi (vd 'tháng 1/2025', 'tuần rồi', 'Tết năm ngoái', 'hôm qua'). "
    "Trả về start/end dạng YYYY-MM-DD theo rulebook.",
    "distinct_values": "arg = 'bang.cot'. Trả về các giá trị phân biệt (tối đa 30) kèm số dòng — dùng cho cột trạng thái/kênh/phương thức.",
    "join_path": "arg = 'bang_a,bang_b'. Trả về điều kiện JOIN đã kiểm chứng giữa 2 bảng (trực tiếp hoặc qua 1 bảng trung gian).",
    "describe_table": "arg = 'bang'. Trả về danh sách cột, kiểu và 3 dòng mẫu.",
}

_MAX_ENTITY_MATCHES = 5


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _is_text(col_type: str) -> bool:
    return "VARCHAR" in col_type.upper()


def _is_key_col(col: str) -> bool:
    return col == "ma" or col.startswith("ma_") or col.endswith("_id") or col in ("id", "sku", "code")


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
    ) -> None:
        self.db = db
        self.profile = profile
        self.cal = cal
        self._tools: Dict[str, Callable[[str, str], Dict[str, Any]]] = {
            "resolve_entity": self.resolve_entity,
            "resolve_time": self.resolve_time,
            "distinct_values": self.distinct_values,
            "join_path": self.join_path,
            "describe_table": self.describe_table,
        }
        self._join_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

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
                    # mention contained in a longer DB value (e.g. 'trà sữa' -> 'Trà sữa trân châu')
                    0.9 * fuzz.partial_ratio(m_norm, entry.norm_lower) if len(m_norm) >= 4 else 0.0,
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

    def resolve_time(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        if not as_of_date:
            return {"ok": False, "error": "Thiếu as_of_date"}
        as_of = datetime.date.fromisoformat(as_of_date.strip())
        s = unicodedata.normalize("NFC", arg).lower().strip()
        w = compute_temporal_windows(as_of_date, self.cal)

        def out(start: datetime.date | str, end: datetime.date | str, rule: str) -> Dict[str, Any]:
            st = start.isoformat() if isinstance(start, datetime.date) else start
            en = end.isoformat() if isinstance(end, datetime.date) else end
            # Data after as_of_date never counts (rulebook §2)
            if en > as_of.isoformat():
                en = as_of.isoformat()
            return {"ok": True, "mention": arg, "start": st, "end": en, "rule": rule}

        # Explicit day: 15/1/2025, ngày 15-01-2025, 2025-01-15
        m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
        if m:
            d = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return out(d, d, "ngày cụ thể")
        m = re.search(r"(?<!tháng )(?<!quý )\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", s)
        if m:
            d = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            return out(d, d, "ngày cụ thể")

        # Month with year: tháng 1/2025, tháng 01-2025, tháng 1 năm 2025
        m = re.search(r"tháng\s*(\d{1,2})\s*(?:[/-]|năm)\s*(\d{4})", s)
        if m:
            st, en = get_month_bounds(int(m.group(2)), int(m.group(1)))
            return out(st, en, "cả tháng có ghi năm")
        m = re.search(r"quý\s*(\d)\s*(?:[/-]|năm)\s*(\d{4})", s)
        if m:
            st, en = get_quarter_bounds(int(m.group(2)), int(m.group(1)))
            return out(st, en, "cả quý có ghi năm")

        # Tết windows (calendar.csv, 23 tháng Chạp -> mùng 10)
        if "tết" in s or "tet" in s:
            year = as_of.year
            m_y = re.search(r"(\d{4})", s)
            if m_y:
                year = int(m_y.group(1))
            elif re.search(r"năm\s*(?:ngoái|trước|rồi)", s):
                year = as_of.year - 1
            prefix = "truoc_tet_" if "trước tết" in s else "tet_"
            key = f"{prefix}{year}"
            if key in w:
                return out(w[key][0], w[key][1], f"{key} theo calendar.csv")
            return {"ok": False, "mention": arg, "error": f"Không có cửa sổ {key} trong calendar.csv"}

        # Relative windows (rulebook §2)
        m = re.search(r"(\d+)\s*ngày\s*(?:gần\s*(?:nhất|đây)|qua|vừa\s*qua)", s)
        if m:
            n = int(m.group(1))
            return out(as_of - datetime.timedelta(days=n - 1), as_of, f"{n} ngày gần nhất kể cả hôm nay")
        relative: List[Tuple[str, str]] = [
            (r"hôm\s*kia", "hom_kia"),
            (r"hôm\s*qua|bữa\s*qua", "hom_qua"),
            (r"hôm\s*nay|bữa\s*nay", "hom_nay"),
            (r"tuần\s*(?:này|nay)", "tuan_nay"),
            (r"tuần\s*(?:trước|rồi|vừa\s*rồi)", "tuan_truoc"),
            (r"tháng\s*(?:này|nay)", "thang_nay"),
            (r"tháng\s*(?:trước|rồi|vừa\s*rồi)", "thang_truoc_ca_thang"),
            (r"quý\s*(?:này|nay)", "quy_nay"),
            (r"quý\s*(?:trước|rồi)", "quy_truoc"),
            (r"năm\s*(?:nay|này)|từ\s*đầu\s*năm", "tu_dau_nam"),
            (r"năm\s*(?:ngoái|trước|rồi)", "nam_ngoai"),
        ]
        for pat, key in relative:
            if re.search(pat, s):
                if key == "hom_kia":
                    d = as_of - datetime.timedelta(days=2)
                    return out(d, d, "hôm kia")
                return out(w[key][0], w[key][1], key)

        # Unqualified month / quarter / year
        m = re.search(r"tháng\s*(\d{1,2})\b", s)
        if m and 1 <= int(m.group(1)) <= 12:
            month = int(m.group(1))
            year = resolve_unqualified_month(as_of, month)
            st, en = get_month_bounds(year, month)
            return out(st, en, "tháng không ghi năm -> năm nay nếu không sau hôm nay, ngược lại năm trước")
        m = re.search(r"quý\s*(\d)\b", s)
        if m and 1 <= int(m.group(1)) <= 4:
            quarter = int(m.group(1))
            year = resolve_unqualified_quarter(as_of, quarter)
            st, en = get_quarter_bounds(year, quarter)
            return out(st, en, "quý không ghi năm")
        m = re.search(r"năm\s*(\d{4})", s)
        if m:
            y = int(m.group(1))
            return out(datetime.date(y, 1, 1), datetime.date(y, 12, 31), "cả năm")
        m = re.search(r"\b(\d{1,2})[/-](\d{1,2})\b", s)
        if m:
            day, month = int(m.group(1)), int(m.group(2))
            year = as_of.year if (month, day) <= (as_of.month, as_of.day) else as_of.year - 1
            d = datetime.date(year, month, day)
            return out(d, d, "ngày không ghi năm")

        return {
            "ok": False,
            "mention": arg,
            "error": "Không phân tích được cụm thời gian; xem BẢNG QUY ĐỔI THỜI GIAN trong prompt.",
        }

    def distinct_values(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        tname, col, err = self._split_table_col(arg)
        if err:
            return {"ok": False, "error": err}
        rows = self.db.conn.execute(
            f"SELECT {_q(col)}, COUNT(*) AS n FROM {_q(tname)} GROUP BY 1 ORDER BY n DESC, 1 LIMIT 31"
        ).fetchall()
        vals = [{"value": _jsonable(v), "rows": int(n)} for v, n in rows[:30]]
        return {"ok": True, "column": f"{tname}.{col}", "values": vals, "truncated": len(rows) > 30}

    def _direct_joins(self, a: str, b: str) -> List[Dict[str, Any]]:
        cache_key = (a, b)
        if cache_key in self._join_cache:
            return self._join_cache[cache_key]
        ta, tb = self.db.tables[a], self.db.tables[b]
        cands: List[Tuple[str, str]] = []
        for ca in ta.column_types:
            for cb in tb.column_types:
                if not (_is_key_col(ca) and _is_key_col(cb)):
                    continue
                if ca == cb or ca.startswith(cb) or cb.startswith(ca):
                    cands.append((ca, cb))
        joins: List[Dict[str, Any]] = []
        for ca, cb in cands:
            try:
                n_a, n_hit = self.db.conn.execute(
                    f"SELECT COUNT(DISTINCT x.{_q(ca)}), "
                    f"COUNT(DISTINCT CASE WHEN y.v IS NOT NULL THEN x.{_q(ca)} END) "
                    f"FROM {_q(a)} x LEFT JOIN (SELECT DISTINCT CAST({_q(cb)} AS VARCHAR) AS v FROM {_q(b)}) y "
                    f"ON CAST(x.{_q(ca)} AS VARCHAR) = y.v"
                ).fetchone()
            except Exception:
                continue
            if n_a and n_hit:
                joins.append(
                    {
                        "on": f"{a}.{ca} = {b}.{cb}",
                        "overlap": round(n_hit / n_a, 3),
                    }
                )
        joins.sort(key=lambda j: -j["overlap"])
        self._join_cache[cache_key] = joins
        return joins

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
