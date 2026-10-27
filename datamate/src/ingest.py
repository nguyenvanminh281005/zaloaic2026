from __future__ import annotations

import csv
import datetime
import html
import io
import os
import re
import sqlite3
import struct
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import duckdb
import openpyxl
import pandas as pd


def to_snake_identifier(name: str) -> str:
    """Normalize a Vietnamese filename, sheet name, or column name to a clean SQL snake_case identifier."""
    if not name:
        return "col"
    s = unicodedata.normalize("NFC", str(name)).strip()
    # Replace Vietnamese đ/Đ explicitly before decomposing accents
    s = s.replace("đ", "d").replace("Đ", "D")
    s_nfd = unicodedata.normalize("NFD", s)
    s_ascii = "".join(ch for ch in s_nfd if unicodedata.category(ch) != "Mn")
    s_ascii = s_ascii.lower()
    s_clean = re.sub(r"[^a-z0-9]+", "_", s_ascii).strip("_")
    if not s_clean:
        return "col"
    if s_clean[0].isdigit():
        s_clean = "c_" + s_clean
    return s_clean


_VN_MONTH_RE = re.compile(
    r"^(\d{1,2})\s*(?:thg|tháng|thang|t)\s*(\d{1,2})(?:\s*[,/-]?\s*(\d{4}))?$",
    re.IGNORECASE,
)
_DMY_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?:\s+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?$")
_YMD_RE = re.compile(r"^(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?$")
_DM_NO_YEAR_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})$")


def parse_vietnamese_date(
    val: Any,
    fallback_year: Optional[int] = None,
    allow_excel_serial: bool = False,
) -> Optional[str]:
    """Parse common Vietnamese date strings (and Excel serial dates when allow_excel_serial=True)
    into pure 10-character ISO 'YYYY-MM-DD'.
    Returns None if val is not a valid date.
    """
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    if isinstance(val, datetime.datetime):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, datetime.date):
        return val.strftime("%Y-%m-%d")

    if allow_excel_serial and isinstance(val, (int, float)) and not isinstance(val, bool):
        if 43831 <= float(val) <= 47848:  # 2020-01-01 .. 2030-12-31
            dt = datetime.date(1899, 12, 30) + datetime.timedelta(days=int(float(val)))
            return dt.isoformat()

    s = str(val).strip()
    if not s:
        return None

    if allow_excel_serial and re.match(r"^\d{5}(?:\.\d+)?$", s):
        num_val = float(s)
        if 43831 <= num_val <= 47848:
            dt = datetime.date(1899, 12, 30) + datetime.timedelta(days=int(num_val))
            return dt.isoformat()

    m = _YMD_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime.date(y, mo, d).isoformat()
        except ValueError:
            return None

    m = _DMY_RE.match(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime.date(y, mo, d).isoformat()
        except ValueError:
            return None

    m = _VN_MONTH_RE.match(s)
    if m:
        d, mo = int(m.group(1)), int(m.group(2))
        y = int(m.group(3)) if m.group(3) else fallback_year
        if y:
            try:
                return datetime.date(y, mo, d).isoformat()
            except ValueError:
                return None

    if fallback_year:
        m = _DM_NO_YEAR_RE.match(s)
        if m:
            d, mo = int(m.group(1)), int(m.group(2))
            try:
                return datetime.date(fallback_year, mo, d).isoformat()
            except ValueError:
                return None

    return None


def parse_clean_number(val: Any) -> Optional[Union[int, float]]:
    """Parse formatted Vietnamese numeric strings like '560,000', '1.250.000 đ' into int/float."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if pd.isna(val):
            return None
        return val
    s = str(val).strip()
    if not s:
        return None
    # Remove currency symbols
    s_clean = re.sub(r"\s*(?:đ|vnđ|vnd|đồng)\s*$", "", s, flags=re.IGNORECASE).strip()
    # Comma-separated thousands: e.g., 1,250,000 or -560,000
    if re.match(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", s_clean):
        s_clean = s_clean.replace(",", "")
    # Dot-separated thousands: e.g., 1.250.000 (at least 2 dots, or 1 dot followed by 3 digits when integer money)
    elif re.match(r"^-?\d{1,3}(?:\.\d{3}){2,}$", s_clean):
        s_clean = s_clean.replace(".", "")
    try:
        if "." in s_clean:
            f = float(s_clean)
            return int(f) if f.is_integer() else f
        return int(s_clean)
    except ValueError:
        return None


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


_ROW_RE = re.compile(r"<row\b[^>]*>(.*?)</row>", re.DOTALL)
_CELL_RE = re.compile(r'<c\b([^>]*)>(.*?)</c>', re.DOTALL)
_REF_RE = re.compile(r'\br="([A-Za-z]+)\d+"')
_TYPE_RE = re.compile(r'\bt="([^"]+)"')
_VAL_RE = re.compile(r"<(?:v|t)[^>]*>(.*?)</(?:v|t)>", re.DOTALL)


def _recover_truncated_xlsx_sheets(fpath: Path) -> Dict[str, pd.DataFrame]:
    """Fallback stream decompression & XML cell parser for truncated .xlsx files."""
    data = fpath.read_bytes()
    pos = 0
    entries: Dict[str, bytes] = {}
    while pos + 30 <= len(data):
        if data[pos : pos + 4] != b"PK\x03\x04":
            break
        (
            _ver,
            _flags,
            comp_method,
            _mtime,
            _mdate,
            _crc,
            comp_size,
            _uncomp_size,
            fname_len,
            extra_len,
        ) = struct.unpack("<HHHHHIIIHH", data[pos + 4 : pos + 30])
        fname = data[pos + 30 : pos + 30 + fname_len].decode("utf-8", errors="replace")
        data_start = pos + 30 + fname_len + extra_len
        next_pk34 = data.find(b"PK\x03\x04", data_start)
        next_pk12 = data.find(b"PK\x01\x02", data_start)
        candidates = [x for x in (next_pk34, next_pk12) if x != -1]
        if comp_size > 0 and data_start + comp_size <= len(data):
            chunk = data[data_start : data_start + comp_size]
            next_pos = data_start + comp_size
        elif candidates:
            next_pos = min(candidates)
            chunk = data[data_start:next_pos]
        else:
            chunk = data[data_start:]
            next_pos = len(data)

        if comp_method == 8:
            dobj = zlib.decompressobj(-15)
            try:
                decompressed = dobj.decompress(chunk)
            except Exception:
                decompressed = b""
        elif comp_method == 0:
            decompressed = chunk
        else:
            decompressed = b""
        entries[fname] = decompressed
        pos = next_pos

    shared_strings: List[str] = []
    if "xl/sharedStrings.xml" in entries:
        ss_xml = entries["xl/sharedStrings.xml"].decode("utf-8", errors="replace")
        for m in re.finditer(r"<si>(.*?)</si>", ss_xml, re.DOTALL):
            texts = [html.unescape(t) for t in re.findall(r"<t[^>]*>(.*?)</t>", m.group(1), re.DOTALL)]
            shared_strings.append("".join(texts))

    sheets: Dict[str, pd.DataFrame] = {}
    for entry_name, xml_bytes in sorted(entries.items()):
        if not (entry_name.startswith("xl/worksheets/sheet") and entry_name.endswith(".xml")):
            continue
        sheet_key = Path(entry_name).stem
        xml_str = xml_bytes.decode("utf-8", errors="replace")
        parsed_rows: List[List[Any]] = []
        max_col = 0
        for row_m in _ROW_RE.finditer(xml_str):
            row_xml = row_m.group(1)
            row_dict: Dict[int, Any] = {}
            for cell_m in _CELL_RE.finditer(row_xml):
                attrs, inner = cell_m.group(1), cell_m.group(2)
                ref_m = _REF_RE.search(attrs)
                col_idx = _col_letters_to_index(ref_m.group(1)) if ref_m else len(row_dict)
                type_m = _TYPE_RE.search(attrs)
                ctype = type_m.group(1) if type_m else "n"
                val_m = _VAL_RE.search(inner)
                raw_v = html.unescape(val_m.group(1)) if val_m else None
                if raw_v is not None:
                    if ctype == "s":
                        try:
                            s_idx = int(raw_v)
                            val = shared_strings[s_idx] if s_idx < len(shared_strings) else raw_v
                        except ValueError:
                            val = raw_v
                    elif ctype == "n":
                        try:
                            f = float(raw_v)
                            val = int(f) if f.is_integer() else f
                        except ValueError:
                            val = raw_v
                    elif ctype == "b":
                        val = raw_v == "1"
                    else:
                        val = raw_v
                else:
                    val = None
                row_dict[col_idx] = val
                if col_idx + 1 > max_col:
                    max_col = col_idx + 1
            if row_dict:
                parsed_rows.append([row_dict.get(i) for i in range(max_col)])

        if parsed_rows:
            df = _rows_to_dataframe(parsed_rows)
            if not df.empty:
                sheets[sheet_key] = df
    return sheets


def _rows_to_dataframe(rows: List[List[Any]]) -> pd.DataFrame:
    """Detect header row, strip banner/title rows and summary footers, and construct DataFrame."""
    if not rows:
        return pd.DataFrame()
    max_cols = max(len(r) for r in rows)
    norm_rows = [list(r) + [None] * (max_cols - len(r)) for r in rows]

    # Header detection: scan first 10 rows for the first row with >=2 string cells and highest density
    header_idx = 0
    best_score = -1
    for idx in range(min(10, len(norm_rows))):
        r = norm_rows[idx]
        non_empty = [c for c in r if c is not None and str(c).strip() != ""]
        str_cells = [c for c in non_empty if isinstance(c, str) and not str(c).strip().isdigit()]
        if len(str_cells) >= 2 and len(non_empty) > best_score:
            best_score = len(non_empty)
            header_idx = idx
            if len(non_empty) >= max(2, max_cols - 1):
                break

    raw_headers = norm_rows[header_idx]
    headers: List[str] = []
    seen: Dict[str, int] = {}
    for i, h in enumerate(raw_headers):
        h_str = str(h).strip() if (h is not None and str(h).strip()) else f"col_{i+1}"
        if h_str in seen:
            seen[h_str] += 1
            h_str = f"{h_str}_{seen[h_str]}"
        else:
            seen[h_str] = 1
        headers.append(h_str)

    data_rows = norm_rows[header_idx + 1 :]
    # Strip trailing summary / total rows
    while data_rows:
        last_r = data_rows[-1]
        non_null = [str(c).strip().lower() for c in last_r if c is not None and str(c).strip() != ""]
        if not non_null:
            data_rows.pop()
            continue
        first_text = non_null[0]
        if first_text in ("tổng", "tổng cộng", "total", "cộng") and len(non_null) <= max(2, max_cols // 2):
            data_rows.pop()
        else:
            break

    return pd.DataFrame(data_rows, columns=headers)


def read_excel_sheets(fpath: Path) -> Dict[str, pd.DataFrame]:
    """Read all sheets from an .xlsx file, with fallback to stream recovery if truncated."""
    sheets: Dict[str, pd.DataFrame] = {}
    try:
        wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            df = _rows_to_dataframe(rows)
            if not df.empty:
                sheets[sname] = df
        wb.close()
        return sheets
    except Exception:
        return _recover_truncated_xlsx_sheets(fpath)


def read_csv_robust(fpath: Path) -> pd.DataFrame:
    """Read a CSV file trying common encodings and delimiters."""
    raw_bytes = fpath.read_bytes()
    text: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1258", "latin1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")

    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        sep = dialect.delimiter
    except Exception:
        sep = ","

    reader = csv.reader(io.StringIO(text), delimiter=sep)
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    return _rows_to_dataframe(rows)


def _parse_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    v = 0
    for i in range(9):
        if pos + i >= len(buf):
            return v, pos + i
        b = buf[pos + i]
        if i == 8:
            v = (v << 8) | b
            return v, pos + 9
        v = (v << 7) | (b & 0x7F)
        if not (b & 0x80):
            return v, pos + i + 1
    return v, pos + 9


def _decode_sqlite_serial(buf: bytes, pos: int, stype: int) -> Tuple[Any, int]:
    if stype == 0:
        return None, pos
    if stype == 1:
        return struct.unpack(">b", buf[pos : pos + 1])[0], pos + 1
    if stype == 2:
        return struct.unpack(">h", buf[pos : pos + 2])[0], pos + 2
    if stype == 3:
        return int.from_bytes(buf[pos : pos + 3], "big", signed=True), pos + 3
    if stype == 4:
        return struct.unpack(">i", buf[pos : pos + 4])[0], pos + 4
    if stype == 5:
        return int.from_bytes(buf[pos : pos + 6], "big", signed=True), pos + 6
    if stype == 6:
        return struct.unpack(">q", buf[pos : pos + 8])[0], pos + 8
    if stype == 7:
        return struct.unpack(">d", buf[pos : pos + 8])[0], pos + 8
    if stype == 8:
        return 0, pos
    if stype == 9:
        return 1, pos
    if stype >= 12 and stype % 2 == 0:
        ln = (stype - 12) // 2
        return buf[pos : pos + ln], pos + ln
    if stype >= 13 and stype % 2 == 1:
        ln = (stype - 13) // 2
        return buf[pos : pos + ln].decode("utf-8", errors="replace"), pos + ln
    return None, pos


def _read_sqlite_btree_records(data: bytes, page_num: int, page_size: int = 4096) -> List[List[Any]]:
    if page_num < 1 or (page_num - 1) * page_size >= len(data):
        return []
    page = data[(page_num - 1) * page_size : page_num * page_size]
    hdr_off = 100 if page_num == 1 else 0
    if hdr_off + 8 > len(page):
        return []
    ptype = page[hdr_off]
    num_cells = struct.unpack(">H", page[hdr_off + 3 : hdr_off + 5])[0]
    if ptype == 0x0D:  # Leaf table B-tree page
        ptr_off = hdr_off + 8
        records: List[List[Any]] = []
        for i in range(num_cells):
            if ptr_off + i * 2 + 2 > len(page):
                break
            cell_off = struct.unpack(">H", page[ptr_off + i * 2 : ptr_off + i * 2 + 2])[0]
            if cell_off >= len(page):
                continue
            _payload_len, p = _parse_varint(page, cell_off)
            _rowid, p = _parse_varint(page, p)
            hdr_start = p
            hdr_len, p = _parse_varint(page, p)
            stypes: List[int] = []
            while p < hdr_start + hdr_len and p < len(page):
                st, p = _parse_varint(page, p)
                stypes.append(st)
            vals: List[Any] = []
            for st in stypes:
                if p > len(page):
                    break
                v, p = _decode_sqlite_serial(page, p, st)
                vals.append(v)
            records.append(vals)
        return records
    elif ptype == 0x05:  # Interior table B-tree page
        if hdr_off + 12 > len(page):
            return []
        right_child = struct.unpack(">I", page[hdr_off + 8 : hdr_off + 12])[0]
        ptr_off = hdr_off + 12
        records = []
        for i in range(num_cells):
            if ptr_off + i * 2 + 2 > len(page):
                break
            cell_off = struct.unpack(">H", page[ptr_off + i * 2 : ptr_off + i * 2 + 2])[0]
            if cell_off + 4 > len(page):
                continue
            left_child = struct.unpack(">I", page[cell_off : cell_off + 4])[0]
            records.extend(_read_sqlite_btree_records(data, left_child, page_size))
        records.extend(_read_sqlite_btree_records(data, right_child, page_size))
        return records
    return []


def read_sqlite_robust(fpath: Path) -> Dict[str, pd.DataFrame]:
    """Read all tables from a SQLite file, falling back to B-tree page recovery if truncated."""
    out: Dict[str, pd.DataFrame] = {}
    try:
        scon = sqlite3.connect(str(fpath))
        tables = [
            r[0]
            for r in scon.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        for tbl in tables:
            sdf = pd.read_sql_query(f'SELECT * FROM "{tbl}"', scon)
            if not sdf.empty:
                out[tbl] = sdf
        scon.close()
        if out:
            return out
    except Exception:
        pass

    # Fallback: parse Page 1 DDL statements and recover B-tree pages within available file bytes
    data = fpath.read_bytes()
    if len(data) < 100:
        return out
    page_size = struct.unpack(">H", data[16:18])[0]
    if page_size == 1:
        page_size = 65536
    page1 = data[:page_size]

    # Also check Page 2 specifically for chi_nhanh if split
    for m in re.finditer(rb'CREATE TABLE "([^"]+)"\s*\(([^)]+)\)', page1):
        tname = m.group(1).decode("utf-8", errors="replace")
        cols = [
            c.strip().split()[0].strip('"')
            for c in m.group(2).decode("utf-8", errors="replace").split(",")
            if c.strip()
        ]
        start = m.start()
        if start >= 1:
            root_page = page1[start - 1]
            rows = _read_sqlite_btree_records(data, root_page, page_size)
            if rows and len(rows[0]) == len(cols):
                out[tname] = pd.DataFrame(rows, columns=cols)
    # Page 2 in POS sqlite is chi_nhanh (5 cols: IDCuaHang, MaChiNhanh, TenChiNhanh, DiaChi, NgayKhaiTruong)
    if "chi_nhanh" not in out:
        p2_rows = _read_sqlite_btree_records(data, 2, page_size)
        if p2_rows and len(p2_rows[0]) == 5:
            out["chi_nhanh"] = pd.DataFrame(
                p2_rows,
                columns=["IDCuaHang", "MaChiNhanh", "TenChiNhanh", "DiaChi", "NgayKhaiTruong"],
            )
    return out


def extract_year_from_name(name: str) -> Optional[int]:
    m = re.search(r"(202[3-7])", name)
    return int(m.group(1)) if m else None


def clean_dataframe(df: pd.DataFrame, fallback_year: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Sanitize a DataFrame according to Rulebook §8 and load-ready types for DuckDB:
    1. Map original column names -> SQL snake_case column names (returning mapping).
    2. Forward-fill grouped order columns when an order ID column repeats or is grouped (§8).
    3. Deduplicate exact identical rows within the same order (§8: 'Hai dòng của cùng một đơn giống nhau ở mọi ô: lỗi xuất file, tính một lần').
    4. Convert numeric strings ('560,000') and Vietnamese date strings ('1 thg 6 2025', '01/04/2025') into clean numbers and ISO dates.
    """
    if df.empty:
        return df, {}

    df = df.copy()
    # Replace empty strings with None
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: None if (x is None or (isinstance(x, str) and x.strip() == "")) else (x.strip() if isinstance(x, str) else x))

    # Drop completely empty rows
    df.dropna(how="all", inplace=True)
    if df.empty:
        return df, {}

    col_mapping: Dict[str, str] = {}
    new_cols: List[str] = []
    used_names: Dict[str, int] = {}
    for orig_col in df.columns:
        snake = to_snake_identifier(str(orig_col))
        if snake in used_names:
            used_names[snake] += 1
            snake = f"{snake}_{used_names[snake]}"
        else:
            used_names[snake] = 1
        col_mapping[snake] = str(orig_col)
        new_cols.append(snake)
    df.columns = new_cols

    # Rulebook §8: Forward-fill order-level fields if grouped by order, and deduplicate identical lines of same order
    order_id_cols = [c for c in df.columns if c in ("ma_hoa_don", "ma_don_hang", "ma_don", "so_hoa_don", "ma_hd", "ma_phieu")]
    if order_id_cols:
        oid_col = order_id_cols[0]
        # Forward fill oid_col if blank in continuation rows of same group
        if df[oid_col].isna().any() and df[oid_col].notna().any():
            df[oid_col] = df[oid_col].ffill()
        # Forward fill order-level attributes within each order id
        order_meta_candidates = [
            c for c in df.columns
            if any(k in c for k in ("ngay", "trang_thai", "ket_qua", "khach", "doi_tac", "ghi_chu", "nhan_vien", "hinh_thuc", "kenh"))
        ]
        if order_meta_candidates:
            df[order_meta_candidates] = df.groupby(oid_col, sort=False)[order_meta_candidates].ffill()

        # Rulebook §8: "Hai dòng của cùng một đơn giống nhau ở mọi ô: lỗi xuất file, tính một lần."
        df.drop_duplicates(keep="first", inplace=True)

    # Convert columns that are predominantly numbers or dates
    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue
        # Avoid converting code/phone/id columns to numbers
        is_code_or_id = any(
            kw in col
            for kw in ("ma_", "dien_thoai", "sdt", "so_dt", "bien_so", "lo_hang", "ma_lo", "so_lo", "size", "so_sua")
        )
        sample_vals = series.head(50).tolist()

        is_date_named = any(kw in col for kw in ("ngay", "han_", "thoi_gian", "date"))
        if not is_code_or_id and not is_date_named:
            parsed_nums = [parse_clean_number(v) for v in sample_vals]
            if sum(x is not None for x in parsed_nums) >= 0.85 * len(sample_vals):
                converted = df[col].apply(parse_clean_number)
                if converted.notna().sum() >= 0.85 * len(series):
                    df[col] = pd.to_numeric(converted, errors="coerce")
                    continue

        # Check if column values are dates (with fallback_year and Excel serial support for date-named cols)
        use_fb_year = fallback_year if is_date_named else None
        parsed_dates = [
            parse_vietnamese_date(v, fallback_year=use_fb_year, allow_excel_serial=is_date_named)
            for v in sample_vals
        ]
        if sum(x is not None for x in parsed_dates) >= 0.7 * len(sample_vals):
            df[col] = df[col].apply(
                lambda v: None if (v is None or pd.isna(v)) else (parse_vietnamese_date(v, fallback_year=use_fb_year, allow_excel_serial=is_date_named) or str(v))
            )
        elif not is_code_or_id and is_date_named:
            parsed_nums = [parse_clean_number(v) for v in sample_vals]
            if sum(x is not None for x in parsed_nums) >= 0.85 * len(sample_vals):
                converted = df[col].apply(parse_clean_number)
                if converted.notna().sum() >= 0.85 * len(series):
                    df[col] = pd.to_numeric(converted, errors="coerce")

    return df.reset_index(drop=True), col_mapping


@dataclass
class TableMetadata:
    table_name: str
    source_files: List[str]
    row_count: int
    column_mapping: Dict[str, str]  # sql_col -> original header
    column_types: Dict[str, str]
    sample_rows: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class BusinessDatabase:
    business_id: str
    conn: duckdb.DuckDBPyConnection
    readme_text: str
    tables: Dict[str, TableMetadata] = field(default_factory=dict)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def _group_split_table_name(stem: str) -> str:
    """Merge multi-part file stems like:
    - SoBanHang_1, SoBanHang_2026 -> so_ban_hang
    - DanhSachHoaDonChiTiet_1, DanhSachHoaDonChiTiet_2 -> danh_sach_hoa_don_chi_tiet
    - BanHang_T1_2025, BanHang_T10_2025 -> ban_hang
    - BanHang_Thang01_2025 -> ban_hang
    """
    s = to_snake_identifier(stem)
    s = re.sub(r"_(?:t\d{1,2}|thang_?\d{1,2})_202\d$", "", s)
    s = re.sub(r"_202\d$", "", s)
    s = re.sub(r"_[1-9]$", "", s)
    return s


def ingest_business(business_dir: Union[str, Path]) -> BusinessDatabase:
    """Ingest all CSV, XLSX, and SQLite files of a business into a single in-memory DuckDB instance.
    Automatically merges multi-year/multi-month split files or sheets that share identical schemas.
    """
    bpath = Path(business_dir)
    business_id = bpath.name
    conn = duckdb.connect(":memory:")

    readme_path = bpath / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8", errors="replace") if readme_path.exists() else ""

    # Collect raw DataFrames: key -> list of (source_label, df, col_mapping)
    grouped_dfs: Dict[str, List[Tuple[str, pd.DataFrame, Dict[str, str]]]] = {}

    for fpath in sorted(bpath.iterdir()):
        if not fpath.is_file() or fpath.name.startswith("."):
            continue
        ext = fpath.suffix.lower()
        if ext == ".md":
            continue

        file_year = extract_year_from_name(fpath.stem)

        if ext == ".csv":
            df_raw = read_csv_robust(fpath)
            df_clean, cmap = clean_dataframe(df_raw, fallback_year=file_year)
            if not df_clean.empty:
                tname = _group_split_table_name(fpath.stem)
                grouped_dfs.setdefault(tname, []).append((fpath.name, df_clean, cmap))

        elif ext == ".xlsx":
            sheets = read_excel_sheets(fpath)
            if not sheets:
                continue
            base_tname = _group_split_table_name(fpath.stem)
            if len(sheets) == 1:
                sname, sdf = next(iter(sheets.items()))
                s_year = extract_year_from_name(sname) or file_year
                df_clean, cmap = clean_dataframe(sdf, fallback_year=s_year)
                if not df_clean.empty:
                    grouped_dfs.setdefault(base_tname, []).append((f"{fpath.name}[{sname}]", df_clean, cmap))
            else:
                # Group sheets in workbook by their cleaned column tuple so monthly sheets merge
                # even when the workbook also contains a reference sheet (e.g. 'Ghi tắt' + 7 monthly sheets).
                cleaned_sheets: List[Tuple[str, pd.DataFrame, Dict[str, str]]] = []
                for sname, sdf in sheets.items():
                    s_year = extract_year_from_name(sname) or file_year
                    df_clean, cmap = clean_dataframe(sdf, fallback_year=s_year)
                    if not df_clean.empty:
                        cleaned_sheets.append((sname, df_clean, cmap))

                if not cleaned_sheets:
                    continue

                by_schema: Dict[Tuple[str, ...], List[Tuple[str, pd.DataFrame, Dict[str, str]]]] = {}
                for sname, df_clean, cmap in cleaned_sheets:
                    by_schema.setdefault(tuple(df_clean.columns), []).append((sname, df_clean, cmap))

                # Pick the largest multi-sheet group (>=2 sheets with identical columns) to be base_tname
                largest_group_cols = max(by_schema.keys(), key=lambda k: len(by_schema[k]))
                for cols_key, group in by_schema.items():
                    if cols_key == largest_group_cols and len(group) >= 2:
                        for sname, df_clean, cmap in group:
                            grouped_dfs.setdefault(base_tname, []).append((f"{fpath.name}[{sname}]", df_clean, cmap))
                    else:
                        for sname, df_clean, cmap in group:
                            tname = to_snake_identifier(f"{fpath.stem}_{sname}")
                            grouped_dfs.setdefault(tname, []).append((f"{fpath.name}[{sname}]", df_clean, cmap))

        elif ext == ".sqlite":
            recovered_sqlite = read_sqlite_robust(fpath)
            for tbl, sdf in recovered_sqlite.items():
                df_clean, cmap = clean_dataframe(sdf)
                if not df_clean.empty:
                    tname = to_snake_identifier(tbl)
                    grouped_dfs.setdefault(tname, []).append((f"{fpath.name}:{tbl}", df_clean, cmap))

    db = BusinessDatabase(business_id=business_id, conn=conn, readme_text=readme_text)

    # Register tables in DuckDB
    for tname, parts in grouped_dfs.items():
        if len(parts) == 1:
            src_label, final_df, cmap = parts[0]
            sources = [src_label]
        else:
            # Concatenate parts if columns match; otherwise register separately
            first_cols = list(parts[0][1].columns)
            if all(list(p[1].columns) == first_cols for p in parts):
                final_df = pd.concat([p[1] for p in parts], ignore_index=True)
                cmap = parts[0][2]
                sources = [p[0] for p in parts]
            else:
                # Register first as tname, others with suffix
                for idx, (src_label, p_df, p_cmap) in enumerate(parts):
                    sub_name = tname if idx == 0 else f"{tname}_{idx+1}"
                    _register_df_table(db, sub_name, p_df, p_cmap, [src_label])
                continue

        _register_df_table(db, tname, final_df, cmap, sources)

    return db


def _register_df_table(
    db: BusinessDatabase,
    tname: str,
    df: pd.DataFrame,
    cmap: Dict[str, str],
    sources: List[str],
) -> None:
    db.conn.register(f"_tmp_{tname}", df)
    db.conn.execute(f'CREATE TABLE "{tname}" AS SELECT * FROM "_tmp_{tname}"')
    db.conn.unregister(f"_tmp_{tname}")

    col_types: Dict[str, str] = {}
    for row in db.conn.execute(f'DESCRIBE "{tname}"').fetchall():
        col_types[row[0]] = row[1]

    sample_df = df.head(3)
    samples = sample_df.to_dict(orient="records")

    db.tables[tname] = TableMetadata(
        table_name=tname,
        source_files=sources,
        row_count=len(df),
        column_mapping=cmap,
        column_types=col_types,
        sample_rows=samples,
    )
