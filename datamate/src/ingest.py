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
    keep_time: bool = False,
) -> Optional[str]:
    """Parse common Vietnamese date strings (and Excel serial dates when allow_excel_serial=True)
    into pure 10-character ISO 'YYYY-MM-DD' (or 'YYYY-MM-DD HH:MM:SS' when keep_time=True).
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
        if keep_time and (val.hour != 0 or val.minute != 0 or val.second != 0):
            return val.strftime("%Y-%m-%d %H:%M:%S")
        return val.strftime("%Y-%m-%d")
    if isinstance(val, datetime.date):
        return val.strftime("%Y-%m-%d")

    if allow_excel_serial and isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if 43831 <= fval <= 47848:  # 2020-01-01 .. 2030-12-31
            if keep_time and (fval % 1.0) > 1e-6:
                dt_full = datetime.datetime(1899, 12, 30) + datetime.timedelta(days=fval)
                return dt_full.strftime("%Y-%m-%d %H:%M:%S")
            dt = datetime.date(1899, 12, 30) + datetime.timedelta(days=int(fval))
            return dt.isoformat()

    s = str(val).strip()
    if not s:
        return None

    if allow_excel_serial and re.match(r"^\d{5}(?:\.\d+)?$", s):
        num_val = float(s)
        if 43831 <= num_val <= 47848:
            if keep_time and (num_val % 1.0) > 1e-6:
                dt_full = datetime.datetime(1899, 12, 30) + datetime.timedelta(days=num_val)
                return dt_full.strftime("%Y-%m-%d %H:%M:%S")
            dt = datetime.date(1899, 12, 30) + datetime.timedelta(days=int(num_val))
            return dt.isoformat()

    m = _YMD_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dt = datetime.date(y, mo, d)
            if keep_time and m.group(4) is not None:
                hh, mm = int(m.group(4)), int(m.group(5))
                ss = int(m.group(6)) if m.group(6) else 0
                if hh != 0 or mm != 0 or ss != 0:
                    return f"{dt.isoformat()} {hh:02d}:{mm:02d}:{ss:02d}"
            return dt.isoformat()
        except ValueError:
            return None

    m = _DMY_RE.match(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dt = datetime.date(y, mo, d)
            if keep_time and m.group(4) is not None:
                hh, mm = int(m.group(4)), int(m.group(5))
                ss = int(m.group(6)) if m.group(6) else 0
                if hh != 0 or mm != 0 or ss != 0:
                    return f"{dt.isoformat()} {hh:02d}:{mm:02d}:{ss:02d}"
            return dt.isoformat()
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


_TR_SPLIT_RE = re.compile(r"^(-?\d+)\s*(?:tr|triệu|trieu)\s*(\d{1,3})\s*(?:đ|vnđ|vnd|đồng|d)?$", re.IGNORECASE)
_TR_DEC_RE = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(?:tr|triệu|trieu)\s*(?:đ|vnđ|vnd|đồng|d)?$", re.IGNORECASE)
_K_DEC_RE = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(?:k|nghìn|nghin|ngàn|ngan)\s*(?:đ|vnđ|vnd|đồng|d)?$", re.IGNORECASE)
_QTY_UNIT_RE = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s+[a-zA-ZÀ-ỹ]")


def parse_clean_number(val: Any, allow_unit_suffix: bool = False) -> Optional[Union[int, float]]:
    """Parse formatted Vietnamese numeric strings like:
    - '560,000', '1.250.000 đ', '10.000đ', '189.000', '129 000'
    - '1tr090' (1,090,000), '19tr990' (19,990,000), '16,56tr' (16,560,000), '294,7703tr' (294,770,300)
    - '29k' (29,000), '14036k' (14,036,000), '611 nghìn' (611,000)
    - '2 viên', '1 bao 25kg', '3 đĩa' when allow_unit_suffix=True
    into int/float.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            if pd.isna(val):
                return None
        except Exception:
            return None
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return val
    s = str(val).strip()
    if not s or s.upper() in ("#VALUE!", "#N/A", "#REF!", "#DIV/0!", "N/A", "NAN", "NONE", "-"):
        return None

    # Shorthand: 1tr090, 19tr990, 9tr960, 1tr2
    m_tr_split = _TR_SPLIT_RE.match(s)
    if m_tr_split:
        g1_str, g2_str = m_tr_split.group(1), m_tr_split.group(2)
        sign = -1 if g1_str.startswith("-") else 1
        millions = abs(int(g1_str)) * 1_000_000
        thousands = int(g2_str.ljust(3, "0")) * 1_000
        return sign * (millions + thousands)

    # Shorthand: 16,56tr, 294,7703tr, 4,544tr, 6tr
    m_tr_dec = _TR_DEC_RE.match(s)
    if m_tr_dec:
        num_f = float(m_tr_dec.group(1).replace(",", ".")) * 1_000_000.0
        rounded = round(num_f, 2)
        return int(rounded) if rounded.is_integer() else rounded

    # Shorthand: 29k, 79k, 14036k, 611 nghìn
    m_k_dec = _K_DEC_RE.match(s)
    if m_k_dec:
        num_f = float(m_k_dec.group(1).replace(",", ".")) * 1_000.0
        rounded = round(num_f, 2)
        return int(rounded) if rounded.is_integer() else rounded

    # Remove currency symbols
    has_currency = bool(re.search(r"(?:đ|vnđ|vnd|đồng)\s*$", s, flags=re.IGNORECASE))
    s_clean = re.sub(r"\s*(?:đ|vnđ|vnd|đồng)\s*$", "", s, flags=re.IGNORECASE).strip()

    # Space-separated thousands: e.g., '129 000', '16 076'
    if re.match(r"^-?\d{1,3}(?:\s+\d{3})+(?:\.\d+)?$", s_clean):
        s_clean = re.sub(r"\s+", "", s_clean)
    # Comma-separated thousands: e.g., 1,250,000 or 62,000.0000
    elif re.match(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", s_clean):
        s_clean = s_clean.replace(",", "")
    # Dot-separated thousands with optional comma decimal: e.g., 1.250.000, 10.000, 189.000, 581.333đ
    elif re.match(r"^-?\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?$", s_clean):
        s_clean = s_clean.replace(".", "").replace(",", ".")
    elif re.match(r"^-?\d{1,3}\.\d{3}$", s_clean) and (has_currency or s_clean.endswith("00") or s_clean.endswith("50") or int(s_clean.split(".")[0].lstrip("-")) >= 1):
        s_clean = s_clean.replace(".", "")

    try:
        if "." in s_clean:
            f = float(s_clean)
            return int(f) if f.is_integer() else f
        return int(s_clean)
    except ValueError:
        pass

    if allow_unit_suffix:
        m_qty = _QTY_UNIT_RE.match(s)
        if m_qty:
            try:
                f = float(m_qty.group(1).replace(",", "."))
                return int(f) if f.is_integer() else f
            except ValueError:
                return None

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


_SUMMARY_ROW_RE = re.compile(
    r"^(?:tổng(?:\s+(?:cộng|ngày|tháng|tuần|quý|năm|kỳ|đơn|tiền|số|kết|thu|chi))?|cộng(?:\s+(?:ngày|tháng|tuần|quý|năm|kỳ))?|total|subtotal|grand\s+total)(?:\s*[:\-]?\s*[\d/\-\w\s]*)?$",
    re.IGNORECASE,
)


def _is_summary_or_repeated_header_row(row: Sequence[Any], headers_lower: Sequence[str], max_cols: int) -> bool:
    """Detect in-table subtotal/summary rows (Rulebook §8: 'Cuối bảng hoặc cuối mỗi kỳ (ngày, tháng...)
    đôi khi có dòng tổng cộng... Không tính các dòng này vào số đơn hay doanh thu') and repeated header rows.
    """
    non_null_strs: List[str] = []
    header_matches = 0
    for idx, c in enumerate(row):
        if c is not None:
            s = str(c).strip()
            if s and s.lower() != "nan":
                non_null_strs.append(s)
                if idx < len(headers_lower) and s.lower() == headers_lower[idx]:
                    header_matches += 1

    if not non_null_strs:
        return True

    # Repeated header row inside sheet (e.g. dev_002)
    if header_matches >= max(2, min(4, max_cols - 1)):
        return True

    # Check if any of the first 4 non-empty cells is a summary/subtotal label
    for s in non_null_strs[:4]:
        s_low = unicodedata.normalize("NFC", s).lower()
        if s_low in ("tổng", "tổng cộng", "total", "subtotal", "cộng", "grand total"):
            return True
        if _SUMMARY_ROW_RE.match(s_low) and not s_low.startswith("tổng hợp"):
            if len(non_null_strs) <= max(4, max_cols // 2 + 1):
                return True
    return False


def _rows_to_dataframe(rows: List[List[Any]]) -> pd.DataFrame:
    """Detect header row, strip banner/title rows, in-table period subtotals, and summary footers."""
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

    headers_lower = [unicodedata.normalize("NFC", h).lower() for h in headers]
    raw_data_rows = norm_rows[header_idx + 1 :]
    data_rows = [
        r for r in raw_data_rows if not _is_summary_or_repeated_header_row(r, headers_lower, max_cols)
    ]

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


_CANCELLED_STATUSES = {
    "hủy",
    "huỷ",
    "đã hủy",
    "đã huỷ",
    "hủy đơn",
    "huỷ đơn",
    "đã hủy đơn",
    "đã huỷ đơn",
    "khách hủy",
    "khách huỷ",
    "cancel",
    "cancelled",
    "canceled",
    "không giao được",
    "khong giao duoc",
}

_RETURNED_STATUSES = {
    "trả hàng",
    "đã trả hàng",
    "trả lại",
    "đã trả lại",
    "hàng trả về",
    "hoàn trả",
    "đã hoàn trả",
    "hoàn hàng",
    "đã hoàn hàng",
    "đổi trả",
    "đã đổi trả",
    "khách trả",
    "khách trả lại",
    "return",
    "returned",
}

_STATUS_COL_NAMES = {
    "trang_thai",
    "trang_thai_don_hang",
    "trang_thai_don",
    "trang_thai_xu_ly",
    "trang_thai_giao",
    "tinh_trang",
    "tinh_trang_don",
    "tinhtrang",
    "xu_ly",
    "tien_do",
    "ghi_chu_tt",
    "status",
    "ket_qua",
}


# Order-id columns: a table with one is "ghi theo đơn" (§8), so fully identical rows are export duplicates.
# Tables without one (hand-written ledgers) keep identical rows: each is a separate sale.
_ORDER_ID_COL_RE = re.compile(
    r"^(ma_hoa_don|ma_don_hang|ma_don|ma_dh|so_hoa_don|ma_hd|so_hd|ma_phieu|ma_bill|mahoadon|"
    r"ma_giao_dich|ma_gd|order_id|ma_chung_tu|so_don)$"
)


def _normalize_status_value(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    s_norm = unicodedata.normalize("NFC", val.strip()).lower()
    if s_norm in _CANCELLED_STATUSES:
        return "Đã hủy"
    if s_norm in _RETURNED_STATUSES:
        return "Đã trả hàng"
    return val


def _is_text_series(s: pd.Series) -> bool:
    """Object or pandas >= 3 `str` dtype (a plain `dtype == object` check misses the latter)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def clean_dataframe(df: pd.DataFrame, fallback_year: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Sanitize a DataFrame according to Rulebook §8 and load-ready types for DuckDB:
    1. Map original column names -> SQL snake_case column names (returning mapping).
    2. Forward-fill grouped order columns when an order ID column repeats or is grouped (§8).
    3. Deduplicate exact identical rows within the same order (§8: 'Hai dòng của cùng một đơn giống nhau ở mọi ô: lỗi xuất file, tính một lần').
    4. Convert numeric strings ('560,000', '1tr090', '29k', '2 viên') and Vietnamese date strings into clean numbers and ISO dates.
    5. Normalize order status variants ('cancel', 'cancelled', 'Đã hoàn hàng', 'Không giao được', etc.) to canonical 'Đã hủy' / 'Đã trả hàng'.
    """
    if df.empty:
        return df, {}

    df = df.copy()
    # Replace empty strings with None
    for col in df.columns:
        if _is_text_series(df[col]):
            df[col] = df[col].apply(
                lambda x: None
                if (x is None or (isinstance(x, str) and x.strip() == ""))
                else (x.strip() if isinstance(x, str) else x)
            )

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

    # Normalize order status columns first
    for col in df.columns:
        if col in _STATUS_COL_NAMES and _is_text_series(df[col]):
            df[col] = df[col].apply(_normalize_status_value)

    # Rulebook §8: Forward-fill order-level fields if grouped by order, and deduplicate identical lines of same order
    order_id_cols = [c for c in df.columns if _ORDER_ID_COL_RE.match(c)]
    if order_id_cols:
        oid_col = order_id_cols[0]
        if df[oid_col].isna().any() and df[oid_col].notna().any():
            df[oid_col] = df[oid_col].ffill()
        order_meta_candidates = [
            c
            for c in df.columns
            if any(
                k in c
                for k in (
                    "ngay",
                    "thoi_gian",
                    "trang_thai",
                    "tinh_trang",
                    "tinhtrang",
                    "xu_ly",
                    "tien_do",
                    "ghi_chu_tt",
                    "status",
                    "ket_qua",
                    "khach",
                    "tenkh",
                    "doi_tac",
                    "ghi_chu",
                    "nhan_vien",
                    "hinh_thuc",
                    "kenh",
                )
            )
        ]
        if order_meta_candidates:
            df[order_meta_candidates] = df.groupby(oid_col, sort=False)[order_meta_candidates].ffill()

        # Rulebook §8: "Hai dòng của cùng một đơn giống nhau ở mọi ô: lỗi xuất file, tính một lần."
        df.drop_duplicates(keep="first", inplace=True)

    # Auto-detect fallback_year from any datetime cell in the DataFrame if not provided
    inferred_sheet_year = fallback_year
    if inferred_sheet_year is None:
        for col in df.columns:
            for v in df[col].dropna().head(30):
                if isinstance(v, (datetime.date, datetime.datetime)) and 2023 <= v.year <= 2027:
                    inferred_sheet_year = v.year
                    break
                m_y = re.search(r"\b(202[4-7])\b", str(v))
                if m_y:
                    inferred_sheet_year = int(m_y.group(1))
                    break
            if inferred_sheet_year is not None:
                break

    # Convert columns that are predominantly numbers or dates
    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue
        is_code_or_id = any(
            kw in col
            for kw in (
                "ma_",
                "mahoadon",
                "makhach",
                "mahang",
                "mancc",
                "maphieu",
                "malo",
                "dien_thoai",
                "sdt",
                "so_dt",
                "sodienthoai",
                "phone",
                "cccd",
                "barcode",
                "ma_vach",
                "bien_so",
                "lo_hang",
                "so_lo",
                "size",
                "so_sua",
                "so_phieu",
                "so_hd",
                "so_ct",
                "so_hoa_don",
            )
        )
        is_date_named = any(kw in col for kw in ("ngay", "han_su_dung", "han_tra", "hansudung", "thoi_gian", "thoigian", "taoluc", "date"))
        is_timestamp_named = any(kw in col for kw in ("thoi_gian_tao", "thoigianlap", "ngaygiothu", "ngaygiotra", "ngaygiophatsinh", "taoluc", "gio"))
        is_qty_named = any(kw in col for kw in ("so_luong", "sl", "slg", "sluong", "ton", "quy_doi", "quydoi"))

        sample_vals = series.head(60).tolist()

        if not is_code_or_id and not is_date_named and not is_timestamp_named:
            parsed_nums = [parse_clean_number(v, allow_unit_suffix=is_qty_named) for v in sample_vals]
            if sum(x is not None for x in parsed_nums) >= 0.80 * len(sample_vals):
                converted = df[col].apply(lambda v: parse_clean_number(v, allow_unit_suffix=is_qty_named))
                if converted.notna().sum() >= 0.80 * len(series):
                    df[col] = pd.to_numeric(converted, errors="coerce")
                    continue

        # Check if column values are dates
        use_fb_year = inferred_sheet_year if is_date_named else None
        parsed_dates = [
            parse_vietnamese_date(
                v,
                fallback_year=use_fb_year,
                allow_excel_serial=is_date_named or is_timestamp_named,
                keep_time=is_timestamp_named,
            )
            for v in sample_vals
        ]
        if sum(x is not None for x in parsed_dates) >= 0.70 * len(sample_vals):
            df[col] = df[col].apply(
                lambda v: None
                if (v is None or pd.isna(v))
                else (
                    parse_vietnamese_date(
                        v,
                        fallback_year=use_fb_year,
                        allow_excel_serial=is_date_named or is_timestamp_named,
                        keep_time=is_timestamp_named,
                    )
                    or str(v)
                )
            )
        elif not is_code_or_id and (is_date_named or is_timestamp_named):
            parsed_nums = [parse_clean_number(v, allow_unit_suffix=is_qty_named) for v in sample_vals]
            if sum(x is not None for x in parsed_nums) >= 0.85 * len(sample_vals):
                converted = df[col].apply(lambda v: parse_clean_number(v, allow_unit_suffix=is_qty_named))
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
    conn = duckdb.connect(
        ":memory:",
        config={
            "enable_external_access": "false",
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
        },
    )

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
                # §8 duplicates can straddle the split files (_1/_2, monthly sheets)
                if any(_ORDER_ID_COL_RE.match(c) for c in final_df.columns):
                    final_df = final_df.drop_duplicates(keep="first").reset_index(drop=True)
            else:
                # Register first as tname, others with suffix
                for idx, (src_label, p_df, p_cmap) in enumerate(parts):
                    sub_name = tname if idx == 0 else f"{tname}_{idx+1}"
                    _register_df_table(db, sub_name, p_df, p_cmap, [src_label])
                continue

        _register_df_table(db, tname, final_df, cmap, sources)

    _propagate_partial_returns(db)
    _split_return_lines(db)
    _canonicalize_spellings(db)
    from src.quantities import add_base_quantity_columns

    add_base_quantity_columns(db)
    return db


_QTY_COL_NAMES = ("so_luong", "so_luong_hang", "so_luong_san_pham", "sl", "sl_ban", "slg", "sluong")


def _split_return_lines(db: BusinessDatabase) -> None:
    """Hand-written sales books record a return as a negative-quantity line of the same order, dated on the
    return day. The order already carries 'Đã trả hàng' (see _propagate_partial_returns); leaving the line in
    the sales table would put the order into the return day's period too (§1: an order belongs to the
    period of its order date) and inflate order counts. Move such lines to `<table>_dong_tra_hang`."""
    conn = db.conn
    for tname in list(db.tables):
        tmeta = db.tables[tname]
        cols = list(tmeta.column_types)
        if not any(_ORDER_ID_COL_RE.match(c) for c in cols) or not any(c in _STATUS_COL_NAMES for c in cols):
            continue
        for qc in cols:
            if qc not in _QTY_COL_NAMES or not any(t in tmeta.column_types[qc].upper() for t in ("INT", "DOUBLE", "DECIMAL", "FLOAT")):
                continue
            n_neg = conn.execute(f'SELECT COUNT(*) FROM "{tname}" WHERE "{qc}" < 0').fetchone()[0]
            if not n_neg:
                continue
            rname = f"{tname}_dong_tra_hang"
            conn.execute(f'CREATE TABLE "{rname}" AS SELECT * FROM "{tname}" WHERE "{qc}" < 0')
            conn.execute(f'DELETE FROM "{tname}" WHERE "{qc}" < 0')
            samples = conn.execute(f'SELECT * FROM "{rname}" LIMIT 3').df().to_dict(orient="records")
            db.tables[rname] = TableMetadata(
                table_name=rname,
                source_files=[f"{s} (dòng trả hàng: số lượng âm, ngày = ngày trả)" for s in tmeta.source_files],
                row_count=n_neg,
                column_mapping=dict(tmeta.column_mapping),
                column_types=dict(tmeta.column_types),
                sample_rows=samples,
            )
            tmeta.row_count -= n_neg
            break


# Old vs new Vietnamese tone placement (hóa / hoá): the same spelling for §8 purposes
_TONE_PAIRS = [
    ("uỷ", "ủy"), ("uý", "úy"), ("uỳ", "ùy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
    ("oá", "óa"), ("oà", "òa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("oé", "óe"), ("oè", "òe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
]
_SKIP_CANON_COL_RE = re.compile(r"ngay|thoi_gian|date|han_|gio")


def _ascii_fold(s: str) -> str:
    s = unicodedata.normalize("NFC", s).replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _tight_key(s: str) -> str:
    """Case, spacing and tone placement only: 'PANADOL  500MG hoá' == 'Panadol 500mg hóa'."""
    t = re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip().lower()
    for new, old in _TONE_PAIRS:
        t = t.replace(new, old)
    return t


def _canonicalize_spellings(db: BusinessDatabase) -> None:
    """§8: names that differ only in how they are written (case, spacing, tone placement, typed without
    diacritics) are the same item / customer, in the files and in the question. Rewrite every variant to one
    spelling, preferring the one in the smallest table (the catalog), so filters, group-bys and name joins
    (sales lines without product codes -> catalog) see a single value. Spellings with *different*
    diacritics ('Lan' vs 'Lân') are different names and are left alone."""
    conn = db.conn
    # loose key -> {value: (count, smallest row_count of a table holding it)}
    groups: Dict[str, Dict[str, List[int]]] = {}
    text_cols: List[Tuple[str, str]] = []
    for tname, tmeta in db.tables.items():
        for col, ctype in tmeta.column_types.items():
            if "VARCHAR" not in ctype.upper() or _SKIP_CANON_COL_RE.search(col):
                continue
            rows = conn.execute(
                f'SELECT "{col}", COUNT(*) FROM "{tname}" WHERE "{col}" IS NOT NULL GROUP BY 1 LIMIT 50001'
            ).fetchall()
            if not rows or len(rows) > 50000:
                continue
            text_cols.append((tname, col))
            for val, n in rows:
                if not isinstance(val, str) or not val.strip():
                    continue
                loose = re.sub(r"\s+", " ", _ascii_fold(val)).strip().lower()
                stat = groups.setdefault(loose, {}).setdefault(val, [0, tmeta.row_count])
                stat[0] += n
                stat[1] = min(stat[1], tmeta.row_count)

    mapping: Dict[str, str] = {}
    for variants in groups.values():
        if len(variants) < 2:
            continue

        def rank(v: str) -> Tuple[int, int, int, str]:
            has_marks = int(_ascii_fold(v) != v)
            return (-has_marks, variants[v][1], -variants[v][0], v)

        ordered = sorted(variants, key=rank)
        canon = ordered[0]
        # an unaccented spelling is ambiguous when two differently-accented names share it
        marked = {_tight_key(v) for v in variants if _ascii_fold(v) != v}
        for v in ordered[1:]:
            no_marks = _ascii_fold(v) == v and len(marked) <= 1
            if _tight_key(v) == _tight_key(canon) or no_marks:
                if v != canon:
                    mapping[v] = canon
    if not mapping:
        return

    conn.execute("CREATE TEMP TABLE _canon_map (src VARCHAR, dst VARCHAR)")
    conn.executemany("INSERT INTO _canon_map VALUES (?, ?)", list(mapping.items()))
    for tname, col in text_cols:
        try:
            conn.execute(
                f'UPDATE "{tname}" SET "{col}" = m.dst FROM _canon_map m WHERE "{tname}"."{col}" = m.src'
            )
        except Exception:
            pass
    conn.execute("DROP TABLE _canon_map")


def _propagate_partial_returns(db: BusinessDatabase) -> None:
    """Enforce Rulebook §1: 'Đơn có trả hàng (kể cả trả một phần) không tính vào doanh thu hay số đơn bán.'
    Propagates partial returns from lot/return tables or negative-quantity rows to the order status column ('Đã trả hàng').
    """
    conn = db.conn
    t_names = set(db.tables.keys())

    # Workbook exports prefix sheet names with the workbook name (e.g.
    # dulieuxuat_donhang_lo). Detect explicit return quantities by schema,
    # not a fixed filename. A partial return invalidates EVERY sales line.
    order_keys = ("ma_hoa_don", "ma_don_hang", "ma_don", "mahoadon")
    for return_table, return_meta in db.tables.items():
        return_qty = next((c for c in return_meta.column_types
                           if re.fullmatch(r"so_luong_tra(?:_dvt_co_ban)?|sltraquydoi", c)), None)
        if not return_qty:
            continue
        for target, target_meta in db.tables.items():
            if target == return_table:
                continue
            key = next((c for c in order_keys if c in return_meta.column_types and c in target_meta.column_types), None)
            status = next((c for c in target_meta.column_types if c in _STATUS_COL_NAMES), None)
            if not key or not status:
                continue
            quote = lambda name: '"' + name.replace('"', '""') + '"'
            conn.execute(
                f"UPDATE {quote(target)} SET {quote(status)} = 'Đã trả hàng' "
                f"WHERE {quote(key)} IN (SELECT {quote(key)} FROM {quote(return_table)} "
                f"WHERE TRY_CAST({quote(return_qty)} AS DOUBLE) > 0) "
                f"AND LOWER(COALESCE({quote(status)}, '')) NOT LIKE '%hủy%' "
                f"AND LOWER(COALESCE({quote(status)}, '')) NOT LIKE '%huỷ%' "
                f"AND LOWER(COALESCE({quote(status)}, '')) NOT LIKE '%cancel%'"
            )

    # 1. Separate lot return table: danhsachhoadonchitietlo (so_luong_tra_dvt_co_ban > 0) -> danhsachhoadon
    if "danhsachhoadonchitietlo" in t_names and "danhsachhoadon" in t_names:
        try:
            conn.execute("""
                UPDATE "danhsachhoadon"
                SET "trang_thai" = 'Đã trả hàng'
                WHERE "ma_hoa_don" IN (
                    SELECT DISTINCT "ma_hoa_don" FROM "danhsachhoadonchitietlo"
                    WHERE "so_luong_tra_dvt_co_ban" > 0
                ) AND LOWER(COALESCE("trang_thai", '')) NOT LIKE '%hủy%'
            """)
        except Exception:
            pass

    # 2. Separate SQLite POS tables: tra_hang or chi_tiet_don_lo (sltraquydoi > 0) -> don_hang
    if "don_hang" in t_names:
        if "tra_hang" in t_names:
            try:
                conn.execute("""
                    UPDATE "don_hang"
                    SET "tinhtrang" = 'Đã trả hàng'
                    WHERE "mahoadon" IN (SELECT DISTINCT "mahoadon" FROM "tra_hang")
                      AND LOWER(COALESCE("tinhtrang", '')) NOT LIKE '%hủy%'
                """)
            except Exception:
                pass
        if "chi_tiet_don_lo" in t_names:
            try:
                conn.execute("""
                    UPDATE "don_hang"
                    SET "tinhtrang" = 'Đã trả hàng'
                    WHERE "mahoadon" IN (
                        SELECT DISTINCT "mahoadon" FROM "chi_tiet_don_lo" WHERE "sltraquydoi" > 0
                    ) AND LOWER(COALESCE("tinhtrang", '')) NOT LIKE '%hủy%'
                """)
            except Exception:
                pass

    # 3. Within any sales table: if an order ID has a negative quantity row (e.g. biz_117) or 1 row marked 'Đã trả hàng',
    # mark all rows of that order ID as 'Đã trả hàng' (unless 'Đã hủy')
    for tname, tmeta in db.tables.items():
        cols = list(tmeta.column_types.keys())
        oid_cols = [c for c in cols if c in ("ma_hoa_don", "ma_don_hang", "ma_don", "so_hoa_don", "ma_hd", "ma_phieu", "ma_bill", "mahoadon", "stt")]
        st_cols = [c for c in cols if c in _STATUS_COL_NAMES]
        qty_cols = [c for c in cols if c in ("so_luong", "so_luong_hang", "so_luong_san_pham", "sl", "sl_ban", "slg", "sluong")]
        if oid_cols and st_cols:
            oid_c = oid_cols[0]
            st_c = st_cols[0]
            # Propagate 'Đã trả hàng' across all rows of the same order
            try:
                conn.execute(f"""
                    UPDATE "{tname}"
                    SET "{st_c}" = 'Đã trả hàng'
                    WHERE "{oid_c}" IN (
                        SELECT DISTINCT "{oid_c}" FROM "{tname}" WHERE "{st_c}" = 'Đã trả hàng'
                    ) AND LOWER(COALESCE("{st_c}", '')) NOT LIKE '%hủy%'
                """)
            except Exception:
                pass
            # Propagate negative quantity return rows across all rows of the same order
            for qc in qty_cols:
                if any(t in tmeta.column_types[qc].upper() for t in ("INT", "DOUBLE", "DECIMAL", "FLOAT")):
                    try:
                        conn.execute(f"""
                            UPDATE "{tname}"
                            SET "{st_c}" = 'Đã trả hàng'
                            WHERE "{oid_c}" IN (
                                SELECT DISTINCT "{oid_c}" FROM "{tname}" WHERE "{qc}" < 0
                            ) AND LOWER(COALESCE("{st_c}", '')) NOT LIKE '%hủy%'
                        """)
                    except Exception:
                        pass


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
