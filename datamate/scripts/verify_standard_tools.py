"""Run standard tools on source exports without an LLM or DuckDB.

This validates tool arithmetic/schema dispatch independently; full pytest still
tests the production ingestion and full pipeline on the server.
"""
from __future__ import annotations

import csv
import argparse
from datetime import datetime, timedelta
import itertools
import json
from pathlib import Path
import re
import sqlite3
import sys
from types import SimpleNamespace

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.standard_tools import StandardTools, ROLES, key, day, fold


def source_date(value):
    if isinstance(value, (float, int)):
        return openpyxl.utils.datetime.from_excel(value).date().isoformat()
    value = str(value)
    m = re.fullmatch(r"(\d{1,2})\s*(?:thg|thang|tháng)\s*(\d{1,2})(?:\s+(\d{4}))?", value)
    if m and m[3]:
        return f"{int(m[3]):04d}-{int(m[2]):02d}-{int(m[1]):02d}"
    return day(value)


def register(db, table, headers, rows):
    empty_headers = {i for i, header in enumerate(headers) if header is None}
    headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(headers)]
    quote = lambda name: '"' + name.replace('"', '""') + '"'
    columns = ", ".join(quote(h) for h in headers)
    db.conn.execute(f'CREATE TABLE {quote(table)} ({columns})')
    db.tables[table] = SimpleNamespace(column_types={h: "NULL" if i in empty_headers else "VARCHAR" for i, h in enumerate(headers)}, column_mapping={h: h for h in headers})
    date_keys = set(ROLES["placed"] + ROLES["paid_at"])
    carry_keys = set(ROLES["placed"] + ROLES["order"] + ROLES["status"])
    date_cols = [i for i, h in enumerate(headers) if key(h) in date_keys]
    carry_cols = [i for i, h in enumerate(headers) if key(h) in carry_keys]
    previous = {}
    batch = []
    query = f'INSERT INTO {quote(table)} VALUES ({",".join("?" for _ in headers)})'
    for raw in rows:
        if not raw or not any(v is not None and v != "" for v in raw):
            continue
        row = list(raw[:len(headers)]) + [None] * max(0, len(headers) - len(raw))
        for i in carry_cols:
            if row[i] is None or row[i] == "":
                row[i] = previous.get(i)
            else:
                previous[i] = row[i]
        for i in date_cols:
            if row[i] is not None:
                row[i] = source_date(row[i])
        row = [v.isoformat() if isinstance(v, datetime) else v for v in row]
        batch.append(row)
        if len(batch) >= 2000:
            db.conn.executemany(query, batch)
            batch.clear()
    if batch:
        db.conn.executemany(query, batch)


def load_business(business, selected=None, schema_only=False):
    folder = ROOT / "train/train/data" / business
    db = SimpleNamespace(conn=sqlite3.connect(":memory:"), tables={}, readme_text=(folder / "README.md").read_text(encoding="utf-8"))
    sqlite_files = list(folder.glob("*.sqlite"))
    if sqlite_files:
        db.conn.close()
        db.conn = sqlite3.connect(sqlite_files[0].resolve().as_uri() + "?mode=ro", uri=True)
        for (name,) in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            columns = {row[1]: row[2] for row in db.conn.execute(f'PRAGMA table_info("{name}")').fetchall()}
            db.tables[name] = SimpleNamespace(column_types=columns, column_mapping={c: c for c in columns})
        return db
    for file in sorted(folder.iterdir()):
        if selected and file.name not in selected:
            continue
        if file.suffix == ".csv":
            with file.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.reader(stream)
                headers = next(rows)
                register(db, file.stem, headers, [] if schema_only else rows)
        elif file.suffix == ".xlsx":
            workbook = openpyxl.load_workbook(file, read_only=True, data_only=True)
            try:
                for sheet in workbook:
                    rows = iter(sheet.values)
                    first = list(itertools.islice(rows, 12))
                    # Actual exports put the header above any transaction rows;
                    # a title row has 1 cell, headers have multiple labelled columns.
                    header_index = next((i for i, row in enumerate(first) if sum(isinstance(x, str) for x in row) >= 3), None)
                    if header_index is None:
                        continue
                    headers = first[header_index]
                    rest = itertools.chain(first[header_index + 1:], rows)
                    register(db, file.stem + "_" + sheet.title, headers, [] if schema_only else rest)
            finally:
                workbook.close()
    db.conn.commit()
    return db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--business", action="append", help="Only verify selected businesses; may be repeated")
    args = parser.parse_args()
    train = ROOT / "train/train"
    rules = (train / "rulebook.md").read_text(encoding="utf-8")
    questions = {r["id"]: r for line in (train / "questions.jsonl").read_text(encoding="utf-8").splitlines() for r in [json.loads(line)]}
    gold = {r["id"]: r for line in (train / "answers.jsonl").read_text(encoding="utf-8").splitlines() for r in [json.loads(line)]}
    # Test fixtures only. No IDs are used by src/standard_tools.py or the dispatch path.
    fixtures = [
        ("q_0c8f3e07768f", "2025-10-01", "2025-12-31"),
        ("q_d345bddf40bc", None, None), ("q_1af6e691fc94", None, None),
        ("q_073aee886aef", "2000-01-01", "2025-09-20"),
        ("q_59ababa26d62", "2000-01-01", "2025-04-11"),
        ("q_0a6d039818f6", "2000-01-01", "2026-09-14"),
        ("q_1f99d93acad3", "2000-01-01", "2025-07-26"),
        ("q_08c12a0fd506", "2000-01-01", "2025-06-23"),
        ("q_0bf0638eaa4d", "2000-01-01", "2026-05-15"),
        ("q_0a76d3680594", "2000-01-01", "2025-07-12"),
        ("q_1dffe8f178a3", "2025-11-01", "2025-11-30"),
        ("q_e6c4184d2b83", "2025-08-01", "2025-08-31"),
    ]
    databases = {}
    results = []
    for qid, start, end in fixtures:
        question = questions[qid]
        business = question["business_id"]
        if args.business and business not in args.business:
            continue
        if business not in databases:
            selected = ["DanhSachHoaDon.xlsx", "SoQuy.xlsx", "BaoCaoTonKho.xlsx", "DanhSachSanPham.xlsx"] if business == "biz_106" else ["DuLieuBanHang.xlsx"] if business == "biz_109" else None
            print(f"Reading source exports: {business}", flush=True)
            databases[business] = load_business(business, selected=selected, schema_only=business == "biz_105")
        tools = StandardTools(databases[business])
        cap = tools.capability(question["question"], rules)
        result = tools.solve(question["question"], [{"ok": True, "start": start, "end": end}] if start else [], question["as_of_date"], rules)
        answer = {"type": "unanswerable"} if cap["unsupported"] else result.answer if result else {"type": "unhandled"}
        expected = gold[qid]
        correct = answer["type"] == expected["type"] and (answer["type"] == "unanswerable" or answer.get("answer") == expected.get("answer"))
        row = {"id": qid, "actual": answer, "gold": {k: expected[k] for k in ("type", "answer") if k in expected}, "matches": correct}
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    target = ROOT / "outputs/reported_cases/standard_tool_checks.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(target.read_text(encoding="utf-8")) if args.business and target.exists() else []
    merged = {row["id"]: row for row in previous}
    merged.update({row["id"]: row for row in results})
    target.write_text(json.dumps(list(merged.values()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for db in databases.values():
        db.conn.close()
    if not all(row["matches"] for row in results):
        raise SystemExit("Some source regressions differ; inspect standard_tool_checks.json")


if __name__ == "__main__":
    main()
