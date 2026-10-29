from __future__ import annotations

import ast
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from src.ingest import BusinessDatabase
from src.rulebook_index import RulebookIndex
from src.schema import BusinessSchemaProfile, strip_accents

# Deterministic data tools exposed to the planner. Intermediate transformations return
# question-scoped references so later calls can reuse their complete result.

TOOL_SPECS: Dict[str, str] = {
    "read_document": "read_document(document_id): Đọc README hoặc một mục trong rulebook. "
    "document_id nhận 'readme', 'rulebook', hoặc mã mục rulebook như 'rulebook:1'.",
    "describe_table": "describe_table(table_id): Trả về cột, kiểu dữ liệu, số dòng và các khóa duy nhất đã biết.",
    "preview_rows": "preview_rows(ref_id, offset, limit): Xem một đoạn dữ liệu để kiểm tra.",
    "search_values": "search_values(ref_id, column, text, limit): Tìm giá trị khớp trong một cột; trả về giá trị gốc và tần suất.",
    "filter_rows": "filter_rows(ref_id, column, operator, value): Lọc theo một phép so sánh.",
    "filter_range": "filter_range(ref_id, column, start, end): Lọc khoảng đóng start <= x <= end.",
    "select_columns": "select_columns(ref_id, columns): Chỉ giữ các cột được chọn.",
    "distinct_rows": "distinct_rows(ref_id, columns): Lấy các tổ hợp giá trị phân biệt trên các cột đã chọn.",
    "filter_in": "filter_in(ref_id, columns, keys_ref_id): Giữ dòng có khóa khớp với bảng khóa.",
    "filter_not_in": "filter_not_in(ref_id, columns, keys_ref_id): Giữ dòng có khóa không khớp với bảng khóa.",
    "aggregate": "aggregate(ref_id, group_columns, value_column, function): Tính một đại lượng cho mỗi nhóm.",
    "count_rows": "count_rows(ref_id, group_columns): Đếm số dòng theo nhóm.",
    "derive_column": "derive_column(ref_id, new_column, expression): Tạo cột tính toán từ cột hiện có và phép toán số học.",
    "sort_rows": "sort_rows(ref_id, sort_keys): Sắp xếp theo danh sách khóa; tiền tố '-' nghĩa là giảm dần.",
    "slice_rows": "slice_rows(ref_id, offset, limit): Tạo tham chiếu mới chứa một đoạn kết quả.",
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
        rules: Optional[RulebookIndex] = None,
    ) -> None:
        self.db = db
        self.profile = profile
        self.rules = rules
        self._tools: Dict[str, Callable[..., Dict[str, Any]]] = {
            "read_document": self.read_document,
            "describe_table": self.describe_table,
            "preview_rows": self.preview_rows,
            "search_values": self.search_values,
            "filter_rows": self.filter_rows,
            "filter_range": self.filter_range,
            "select_columns": self.select_columns,
            "distinct_rows": self.distinct_rows,
            "filter_in": self.filter_in,
            "filter_not_in": self.filter_not_in,
            "aggregate": self.aggregate,
            "count_rows": self.count_rows,
            "derive_column": self.derive_column,
            "sort_rows": self.sort_rows,
            "slice_rows": self.slice_rows,
        }
        self._join_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._unique_key_cache: Dict[Tuple[str, str], bool] = {}
        self._data_refs: Dict[str, Dict[str, str]] = {}
        self._ref_counts: Dict[str, int] = {}
        self._internal_ref_count = 0
        self._active_scope = "default"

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
    def call(
        self,
        tool: str,
        arguments: Dict[str, Any],
        scope: str = "default",
    ) -> Dict[str, Any]:
        fn = self._tools.get(tool)
        if fn is None:
            return {"ok": False, "error": f"Tool không tồn tại: {tool}. Tool hợp lệ: {sorted(self._tools)}"}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "arguments phải là một object JSON"}
        previous_scope = self._active_scope
        self._active_scope = scope
        try:
            return fn(**arguments)
        except Exception as e:  # tools must never crash the pipeline
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            self._active_scope = previous_scope

    def release_refs(self, scope: str) -> None:
        """Drop temporary relations after a question is complete."""
        for relation in self._data_refs.pop(scope, {}).values():
            self.db.conn.execute(f"DROP TABLE IF EXISTS {_q(relation)}")
        self._ref_counts.pop(scope, None)

    def read_result(self, ref_id: str, scope: str) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        previous_scope = self._active_scope
        self._active_scope = scope
        try:
            if ref_id not in self._data_refs.get(scope, {}):
                raise ValueError(f"answer_source phải là ref kết quả do tool tạo: {ref_id}")
            relation = self._resolve_relation(ref_id)
            cursor = self.db.conn.execute(f"SELECT * FROM {relation}")
            columns = [col[0] for col in cursor.description]
            return columns, cursor.fetchall()
        finally:
            self._active_scope = previous_scope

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

    def rulebook(self, arg: str, as_of_date: str = "") -> Dict[str, Any]:
        if self.rules is None:
            return {"ok": False, "error": "Rulebook đã có đầy đủ ở Mục I của system prompt."}
        return self.rules.lookup(arg)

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

    def describe_table(self, table_id: str) -> Dict[str, Any]:
        tname = table_id.replace('"', "").replace("`", "").strip()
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
        known_keys = [
            c for c in self._key_cols(tname)
            if is_unique_key(self.db, tname, c, self._unique_key_cache)
        ]
        return {
            "ok": True,
            "table": tname,
            "row_count": tmeta.row_count,
            "columns": cols,
            "known_keys": known_keys,
            "samples": samples,
        }

    def _resolve_relation(self, ref_id: str) -> str:
        if not isinstance(ref_id, str) or not ref_id.strip():
            raise ValueError("ref_id không được để trống")
        ref_id = ref_id.strip()
        scoped_refs = self._data_refs.setdefault(self._active_scope, {})
        if ref_id in scoped_refs:
            return _q(scoped_refs[ref_id])
        if ref_id in self.db.tables:
            return _q(ref_id)
        raise ValueError(f"ref_id không tồn tại: {ref_id}")

    def _relation_columns(self, relation: str) -> List[str]:
        cursor = self.db.conn.execute(f"SELECT * FROM {relation} LIMIT 0")
        return [col[0] for col in cursor.description]

    def _require_columns(self, ref_id: str, columns: List[str]) -> Tuple[str, List[str]]:
        relation = self._resolve_relation(ref_id)
        available = self._relation_columns(relation)
        if not isinstance(columns, list) or not columns:
            raise ValueError("columns phải là danh sách không rỗng")
        missing = [c for c in columns if not isinstance(c, str) or c not in available]
        if missing:
            raise ValueError(f"Cột không tồn tại trong {ref_id}: {missing}; hợp lệ: {available}")
        return relation, available

    def _materialize(self, query: str, params: List[Any]) -> Dict[str, Any]:
        self._internal_ref_count += 1
        relation_name = f"_tool_ref_{self._internal_ref_count}"
        self.db.conn.execute(f"CREATE TEMP TABLE {_q(relation_name)} AS {query}", params)
        refs = self._data_refs.setdefault(self._active_scope, {})
        count = self._ref_counts.get(self._active_scope, 0) + 1
        ref_id = f"r{count}"
        refs[ref_id] = relation_name
        self._ref_counts[self._active_scope] = count
        return self._ref_summary(ref_id, relation_name)

    def _ref_summary(self, ref_id: str, relation_name: str) -> Dict[str, Any]:
        relation = _q(relation_name)
        cursor = self.db.conn.execute(f"SELECT * FROM {relation} LIMIT {_PREVIEW}")
        columns = [col[0] for col in cursor.description]
        rows = [[_jsonable(v) for v in row] for row in cursor.fetchall()]
        row_count = self.db.conn.execute(f"SELECT COUNT(*) FROM {relation}").fetchone()[0]
        return {
            "ok": True,
            "ref_id": ref_id,
            "row_count": int(row_count),
            "columns": columns,
            "preview": rows,
        }

    @staticmethod
    def _nonnegative_int(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} phải là số nguyên không âm")
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} phải là số nguyên không âm") from exc
        if parsed < 0 or str(value).strip() != str(parsed):
            raise ValueError(f"{name} phải là số nguyên không âm")
        return parsed

    def read_document(self, document_id: str) -> Dict[str, Any]:
        doc_id = document_id.strip()
        if doc_id.lower() in ("readme", "readme.md"):
            text = self.db.readme_text
            if not text:
                return {"ok": False, "error": "README của cửa hàng không có nội dung"}
            return {"ok": True, "document_id": "readme", "content": text}
        if self.rules is None:
            return {"ok": False, "error": "Rulebook không khả dụng"}
        if doc_id.lower() in ("rulebook", "rulebook.md"):
            ids = range(len(self.rules.units))
        else:
            section = doc_id.split(":", 1)[-1].split("#", 1)[-1].strip().lower()
            if not section:
                return {"ok": False, "error": f"document_id không hợp lệ: {doc_id}"}
            units = [
                unit for unit in self.rules.units
                if (
                    unit.section.lstrip("# ").split(".", 1)[0].strip() == section
                    or section in (unit.section + " " + unit.subsection).lower()
                )
            ]
            if not units:
                return {"ok": False, "error": f"Không tìm thấy mục rulebook: {section}"}
            ids = [unit.uid for unit in units]
        return {"ok": True, "document_id": doc_id, "content": self.rules.render(ids)}

    def preview_rows(self, ref_id: str, offset: int, limit: int) -> Dict[str, Any]:
        offset = self._nonnegative_int(offset, "offset")
        limit = self._nonnegative_int(limit, "limit")
        relation = self._resolve_relation(ref_id)
        cursor = self.db.conn.execute(
            f"SELECT * FROM {relation} LIMIT ? OFFSET ?",
            [limit, offset],
        )
        columns = [col[0] for col in cursor.description]
        rows = [[_jsonable(v) for v in row] for row in cursor.fetchall()]
        return {"ok": True, "ref_id": ref_id, "columns": columns, "rows": rows, "offset": offset}

    def search_values(self, ref_id: str, column: str, text: str, limit: int) -> Dict[str, Any]:
        relation, available = self._require_columns(ref_id, [column])
        limit = self._nonnegative_int(limit, "limit")
        if not isinstance(text, str):
            raise ValueError("text phải là chuỗi")
        rows = self.db.conn.execute(
            f"SELECT {_q(column)}, COUNT(*) AS frequency FROM {relation} "
            f"WHERE contains(lower(CAST({_q(column)} AS VARCHAR)), lower(?)) "
            f"GROUP BY 1 ORDER BY frequency DESC, 1 LIMIT ?",
            [text, limit],
        ).fetchall()
        return {
            "ok": True,
            "ref_id": ref_id,
            "column": column,
            "matches": [{"value": _jsonable(value), "frequency": int(n)} for value, n in rows],
            "available_columns": available,
        }

    def filter_rows(self, ref_id: str, column: str, operator: str, value: Any) -> Dict[str, Any]:
        relation, _ = self._require_columns(ref_id, [column])
        operators = {
            "=": "=",
            "==": "=",
            "!=": "!=",
            ">": ">",
            ">=": ">=",
            "<": "<",
            "<=": "<=",
        }
        sql_operator = operators.get(operator)
        if sql_operator is None:
            raise ValueError(f"operator không hỗ trợ: {operator}; hợp lệ: {sorted(operators)}")
        return self._materialize(
            f"SELECT * FROM {relation} WHERE {_q(column)} {sql_operator} ?",
            [value],
        )

    def filter_range(self, ref_id: str, column: str, start: Any, end: Any) -> Dict[str, Any]:
        relation, _ = self._require_columns(ref_id, [column])
        return self._materialize(
            f"SELECT * FROM {relation} WHERE {_q(column)} >= ? AND {_q(column)} <= ?",
            [start, end],
        )

    def select_columns(self, ref_id: str, columns: List[str]) -> Dict[str, Any]:
        relation, _ = self._require_columns(ref_id, columns)
        selected = ", ".join(_q(column) for column in columns)
        return self._materialize(f"SELECT {selected} FROM {relation}", [])

    def distinct_rows(self, ref_id: str, columns: List[str]) -> Dict[str, Any]:
        relation, _ = self._require_columns(ref_id, columns)
        selected = ", ".join(_q(column) for column in columns)
        return self._materialize(f"SELECT DISTINCT {selected} FROM {relation}", [])

    def _filter_by_keys(
        self,
        ref_id: str,
        columns: List[str],
        keys_ref_id: str,
        negate: bool,
    ) -> Dict[str, Any]:
        relation, _ = self._require_columns(ref_id, columns)
        keys_relation, _ = self._require_columns(keys_ref_id, columns)
        comparisons = " AND ".join(
            f"k.{_q(column)} = source.{_q(column)}" for column in columns
        )
        predicate = "NOT EXISTS" if negate else "EXISTS"
        return self._materialize(
            f"SELECT source.* FROM {relation} AS source WHERE {predicate} "
            f"(SELECT 1 FROM {keys_relation} AS k WHERE {comparisons})",
            [],
        )

    def filter_in(self, ref_id: str, columns: List[str], keys_ref_id: str) -> Dict[str, Any]:
        return self._filter_by_keys(ref_id, columns, keys_ref_id, negate=False)

    def filter_not_in(self, ref_id: str, columns: List[str], keys_ref_id: str) -> Dict[str, Any]:
        return self._filter_by_keys(ref_id, columns, keys_ref_id, negate=True)

    def aggregate(
        self,
        ref_id: str,
        group_columns: List[str],
        value_column: str,
        function: str,
    ) -> Dict[str, Any]:
        relation, available = self._require_columns(ref_id, [value_column])
        if not isinstance(group_columns, list):
            raise ValueError("group_columns phải là danh sách")
        missing = [c for c in group_columns if c not in available]
        if missing:
            raise ValueError(f"Cột nhóm không tồn tại trong {ref_id}: {missing}; hợp lệ: {available}")
        functions = {
            "sum": "SUM",
            "avg": "AVG",
            "min": "MIN",
            "max": "MAX",
            "count": "COUNT",
        }
        agg = functions.get(function)
        if agg is None and function != "count_distinct":
            raise ValueError(f"function không hỗ trợ: {function}; hợp lệ: {sorted(functions)}")
        group_sql = ", ".join(_q(c) for c in group_columns)
        select_parts = [_q(c) for c in group_columns]
        if function == "count_distinct":
            value_expr = f"COUNT(DISTINCT {_q(value_column)})"
        else:
            value_expr = f"{agg}({_q(value_column)})"
        output_column = f"{function}_{value_column}"
        select_parts.append(f"{value_expr} AS {_q(output_column)}")
        query = f"SELECT {', '.join(select_parts)} FROM {relation}"
        if group_sql:
            query += f" GROUP BY {group_sql}"
        return self._materialize(query, [])

    def count_rows(self, ref_id: str, group_columns: List[str]) -> Dict[str, Any]:
        relation = self._resolve_relation(ref_id)
        available = self._relation_columns(relation)
        if not isinstance(group_columns, list):
            raise ValueError("group_columns phải là danh sách")
        missing = [c for c in group_columns if c not in available]
        if missing:
            raise ValueError(f"Cột nhóm không tồn tại trong {ref_id}: {missing}; hợp lệ: {available}")
        group_sql = ", ".join(_q(c) for c in group_columns)
        select_parts = [*(_q(c) for c in group_columns), 'COUNT(*) AS "count"']
        query = f"SELECT {', '.join(select_parts)} FROM {relation}"
        if group_sql:
            query += f" GROUP BY {group_sql}"
        return self._materialize(query, [])

    def _compile_expression(self, expression: str, available: List[str]) -> str:
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"expression không hợp lệ: {exc.msg}") from exc

        binary_ops = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
        }

        def render(node: ast.AST) -> str:
            if isinstance(node, ast.Name):
                if node.id not in available:
                    raise ValueError(f"Cột trong expression không tồn tại: {node.id}")
                return _q(node.id)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return str(node.value)
            if isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
                return f"({render(node.left)} {binary_ops[type(node.op)]} {render(node.right)})"
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                op = "+" if isinstance(node.op, ast.UAdd) else "-"
                return f"({op}{render(node.operand)})"
            raise ValueError("expression chỉ hỗ trợ tên cột, số và phép toán + - * / // %")

        return render(tree.body)

    def derive_column(self, ref_id: str, new_column: str, expression: str) -> Dict[str, Any]:
        relation = self._resolve_relation(ref_id)
        available = self._relation_columns(relation)
        if not isinstance(new_column, str) or not new_column.strip():
            raise ValueError("new_column không được để trống")
        if new_column in available:
            raise ValueError(f"Cột đã tồn tại: {new_column}")
        if not isinstance(expression, str):
            raise ValueError("expression phải là chuỗi")
        expr_sql = self._compile_expression(expression, available)
        return self._materialize(
            f"SELECT *, {expr_sql} AS {_q(new_column)} FROM {relation}",
            [],
        )

    def sort_rows(self, ref_id: str, sort_keys: List[str]) -> Dict[str, Any]:
        relation = self._resolve_relation(ref_id)
        available = self._relation_columns(relation)
        if not isinstance(sort_keys, list) or not sort_keys:
            raise ValueError("sort_keys phải là danh sách không rỗng")
        order_parts = []
        for key in sort_keys:
            if not isinstance(key, str):
                raise ValueError("sort_keys chỉ nhận chuỗi dạng 'column' hoặc '-column'")
            descending = key.startswith("-")
            column = key[1:] if descending else key
            if column not in available:
                raise ValueError(f"Cột sắp xếp không tồn tại: {column}; hợp lệ: {available}")
            order_parts.append(f"{_q(column)} {'DESC' if descending else 'ASC'} NULLS LAST")
        return self._materialize(
            f"SELECT * FROM {relation} ORDER BY {', '.join(order_parts)}",
            [],
        )

    def slice_rows(self, ref_id: str, offset: int, limit: int) -> Dict[str, Any]:
        offset = self._nonnegative_int(offset, "offset")
        limit = self._nonnegative_int(limit, "limit")
        relation = self._resolve_relation(ref_id)
        return self._materialize(
            f"SELECT * FROM {relation} ORDER BY rowid LIMIT ? OFFSET ?",
            [limit, offset],
        )
