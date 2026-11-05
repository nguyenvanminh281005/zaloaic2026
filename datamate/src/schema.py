from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rapidfuzz import fuzz, process

from src.ingest import BusinessDatabase, TableMetadata


def strip_accents(s: str) -> str:
    if not s:
        return ""
    s_nfc = unicodedata.normalize("NFC", str(s)).replace("đ", "d").replace("Đ", "D")
    s_nfd = unicodedata.normalize("NFD", s_nfc)
    return "".join(ch for ch in s_nfd if unicodedata.category(ch) != "Mn").lower()


@dataclass
class ValueEntry:
    table_name: str
    column_name: str
    original_header: str
    raw_value: str
    norm_lower: str
    norm_ascii: str


@dataclass
class BusinessSchemaProfile:
    business_id: str
    schema_prompt_block: str
    value_entries: List[ValueEntry] = field(default_factory=list)
    low_cardinality_values: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)
    min_max_dates: Dict[Tuple[str, str], Tuple[str, str]] = field(default_factory=dict)


def build_schema_profile(db: BusinessDatabase, max_unique_for_index: int = 5000) -> BusinessSchemaProfile:
    """Profile all tables in the in-memory DuckDB instance once per business_id:
    - Extract column names, original headers, types, sample values, and date ranges.
    - Extract low-cardinality categorical values (e.g. status, payment method, unit, group) to show directly in schema.
    - Build an in-memory RapidFuzz index over entity columns (product names, codes, customer names, active ingredients, etc.).
    """
    value_entries: List[ValueEntry] = []
    low_card: Dict[Tuple[str, str], List[str]] = {}
    min_max_dates: Dict[Tuple[str, str], Tuple[str, str]] = {}

    readme_end_date: Optional[str] = None
    m_end = re.search(r"Dữ liệu có đến hết\s+(\d{1,2})/(\d{1,2})/(\d{4})", db.readme_text)
    if m_end:
        readme_end_date = f"{int(m_end.group(3)):04d}-{int(m_end.group(2)):02d}-{int(m_end.group(1)):02d}"

    schema_lines: List[str] = []
    if db.readme_text.strip():
        schema_lines.append("### MÔ TẢ CỬA HÀNG & QUY ƯỚC DỮ LIỆU (`README.md`)")
        schema_lines.append(db.readme_text.strip())
        schema_lines.append("")

    schema_lines.append("### CẤU TRÚC BẢNG DỮ LIỆU TRONG DUCKDB")

    for tname, tmeta in db.tables.items():
        src_str = ", ".join(tmeta.source_files[:3])
        if len(tmeta.source_files) > 3:
            src_str += f" (+{len(tmeta.source_files) - 3} files)"
        schema_lines.append(f"\n#### Bảng `{tname}` ({tmeta.row_count} dòng, nguồn: {src_str})")
        schema_lines.append("| Cột SQL | Tên cột gốc | Kiểu DuckDB | Ghi chú / Giá trị mẫu |")
        schema_lines.append("|---|---|---|---|")

        for col, col_type in tmeta.column_types.items():
            if col_type.upper().strip('"') == "NULL":
                # Skip completely empty NULL columns to keep schema prompt compact
                continue
            orig_hdr = tmeta.column_mapping.get(col, col)
            note_parts: List[str] = []

            # Check if date column -> compute min/max date
            if any(k in col for k in ("ngay", "han_", "thoi_gian", "date")) and "VARCHAR" in col_type.upper():
                try:
                    res = db.conn.execute(
                        f'SELECT MIN("{col}"), MAX("{col}") FROM "{tname}" WHERE "{col}" IS NOT NULL'
                    ).fetchone()
                    if res and res[0] is not None and res[1] is not None:
                        min_d, max_d = str(res[0]), str(res[1])
                        if readme_end_date and re.match(r"^202[4-7]-\d{2}-\d{2}$", max_d) and max_d < readme_end_date and "sinh" not in col and "tao" not in col:
                            max_d = readme_end_date
                        min_max_dates[(tname, col)] = (min_d, max_d)
                        note_parts.append(f"Khoảng: `{min_d}` .. `{max_d}`")
                except Exception:
                    pass

            # If text column, inspect distinct values
            if "VARCHAR" in col_type.upper():
                try:
                    dist_rows = db.conn.execute(
                        f'SELECT DISTINCT "{col}" FROM "{tname}" WHERE "{col}" IS NOT NULL LIMIT {max_unique_for_index + 1}'
                    ).fetchall()
                    dist_vals = [str(r[0]).strip() for r in dist_rows if str(r[0]).strip()]
                except Exception:
                    dist_vals = []

                is_date_col = (tname, col) in min_max_dates
                if not is_date_col and 1 <= len(dist_vals) <= 15:
                    # Low cardinality categorical column -> display all distinct values directly in schema!
                    low_card[(tname, col)] = dist_vals
                    vals_preview = ", ".join(f"`{v[:40]}`" for v in dist_vals[:10])
                    note_parts.append(f"Giá trị ({len(dist_vals)}): {vals_preview}")
                elif not is_date_col and len(dist_vals) > 15:
                    vals_preview = ", ".join(f"`{v[:35]}`" for v in dist_vals[:3])
                    note_parts.append(f"VD ({len(dist_vals)}): {vals_preview}")

                # Index entity values for fuzzy linking (skip pure date strings or huge columns)
                if not is_date_col and 1 <= len(dist_vals) <= max_unique_for_index:
                    for v in dist_vals:
                        if len(v) >= 2:
                            value_entries.append(
                                ValueEntry(
                                    table_name=tname,
                                    column_name=col,
                                    original_header=orig_hdr,
                                    raw_value=v,
                                    norm_lower=unicodedata.normalize("NFC", v).lower(),
                                    norm_ascii=strip_accents(v),
                                )
                            )
            else:
                # Numeric / other column -> show sample values
                try:
                    s_rows = db.conn.execute(
                        f'SELECT MIN("{col}"), MAX("{col}") FROM "{tname}" WHERE "{col}" IS NOT NULL'
                    ).fetchone()
                    if s_rows and s_rows[0] is not None:
                        note_parts.append(f"Min: `{s_rows[0]}`, Max: `{s_rows[1]}`")
                except Exception:
                    pass

            note_str = "; ".join(note_parts) if note_parts else ""
            schema_lines.append(f"| `{col}` | {orig_hdr} | `{col_type}` | {note_str} |")

    return BusinessSchemaProfile(
        business_id=db.business_id,
        schema_prompt_block="\n".join(schema_lines),
        value_entries=value_entries,
        low_cardinality_values=low_card,
        min_max_dates=min_max_dates,
    )


def match_question_entities(
    question: str,
    profile: BusinessSchemaProfile,
    top_k: int = 8,
    score_cutoff: float = 65.0,
) -> str:
    """Use RapidFuzz (0 parameters, CPU < 2ms) to link entity mentions in the Vietnamese question
    to exact database values (product names, customer names, active ingredients, codes, categories).
    """
    if not profile.value_entries or not question.strip():
        return "Không có thực thể khớp đặc biệt."

    q_norm = unicodedata.normalize("NFC", question).lower()
    q_ascii = strip_accents(question)

    scored: List[Tuple[float, ValueEntry]] = []
    for entry in profile.value_entries:
        # Skip very short generic tokens unless exact word match
        if len(entry.raw_value) <= 2:
            continue
        # Substring / partial ratio against question
        s_Keep = fuzz.partial_ratio(entry.norm_lower, q_norm)
        s_Ascii = fuzz.partial_ratio(entry.norm_ascii, q_ascii)
        # Also token_set_ratio to avoid matching 2-char substrings inside longer words
        t_Keep = fuzz.token_set_ratio(entry.norm_lower, q_norm)
        t_Ascii = fuzz.token_set_ratio(entry.norm_ascii, q_ascii)

        best_keep = 0.6 * s_Keep + 0.4 * t_Keep
        best_ascii = 0.6 * s_Ascii + 0.4 * t_Ascii
        score = max(best_keep, 0.92 * best_ascii)

        # Boost if exact normalized value appears in question
        if len(entry.norm_lower) >= 4 and entry.norm_lower in q_norm:
            score = max(score, 98.0)
        elif len(entry.norm_ascii) >= 5 and entry.norm_ascii in q_ascii:
            score = max(score, 92.0)

        if score >= score_cutoff:
            scored.append((score, entry))

    scored.sort(key=lambda x: (x[0], len(x[1].raw_value)), reverse=True)

    seen_keys = set()
    lines: List[str] = []
    for sc, entry in scored:
        key = (entry.table_name, entry.column_name, entry.raw_value)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        lines.append(
            f"- Bảng `{entry.table_name}`, cột `{entry.column_name}` ({entry.original_header}): "
            f'`"{entry.raw_value}"` (độ khớp={sc:.1f}%)'
        )
        if len(lines) >= top_k:
            break

    return "\n".join(lines) if lines else "Không có thực thể khớp đặc biệt."
