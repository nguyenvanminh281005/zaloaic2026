"""Independent source checks for biz_106; requires openpyxl, no model or DuckDB.

This deliberately checks source arithmetic independently of the agent runtime.
It does not replace pytest or an LLM evaluation.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import re
from pathlib import Path
import unicodedata

import openpyxl


def rows(path, required):
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in book:
            header = None
            for row in sheet.values:
                if header is None:
                    if required in row:
                        header = row
                    continue
                if row and any(value is not None for value in row):
                    yield dict(zip(header, row))
    finally:
        book.close()


def number(value):
    if value is None:
        return Decimal(0)
    if isinstance(value, (int, float, Decimal)):
        return Decimal(str(value))
    text = re.sub(r"\s*(?:đ|vnđ|vnd|đồng)\s*$", "", str(value), flags=re.IGNORECASE).strip()
    if re.fullmatch(r"-?\d{1,3}(?:[., ]\d{3})+", text):
        text = re.sub(r"[., ]", "", text)
    return Decimal(text.replace(",", "."))


def day(value):
    if isinstance(value, (int, float)):
        return openpyxl.utils.datetime.from_excel(value).date().isoformat()
    if isinstance(value, datetime):
        return value.date().isoformat()
    for fmt in ("%d/%m/%Y", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(str(value), fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Unrecognized source date: {value!r}")


def fold(value):
    text = unicodedata.normalize("NFD", str(value or "").lower().replace("đ", "d"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def main():
    root = Path(__file__).resolve().parents[1]
    business = root / "train/train/data/biz_106"
    answers = {r["id"]: r for line in (root / "train/train/answers.jsonl").read_text(encoding="utf-8").splitlines()
               for r in [json.loads(line)]}
    dates = {"q_073aee886aef": "2025-09-20", "q_59ababa26d62": "2025-04-11"}
    paid = {date: defaultdict(Decimal) for date in dates.values()}
    for row in rows(business / "SoQuy.xlsx", "Mã phiếu"):
        if not row.get("Mã hóa đơn"):
            continue
        for cutoff in paid:
            if day(row["Thời gian"]) <= cutoff:
                paid[cutoff][row["Mã hóa đơn"]] += number(row["Giá trị"])
    totals = {date: Decimal(0) for date in dates.values()}
    seen = {}
    for row in rows(business / "DanhSachHoaDon.xlsx", "Mã hóa đơn"):
        oid = row.get("Mã hóa đơn")
        if not oid:
            continue
        if oid in seen:
            if seen[oid] != row:
                raise ValueError(f"Conflicting order headers: {oid}")
            continue
        seen[oid] = row
        status = fold(row.get("Trạng thái"))
        method = fold(row.get("Phương thức thanh toán"))
        if "huy" in status or "cancel" in status or any(word in method for word in ("cod", "thu ho", "shopee", "lazada", "tiktok", "san tmdt")):
            continue
        for cutoff in totals:
            if day(row["Thời gian"]) <= cutoff:
                totals[cutoff] += max(number(row["Tổng sau giảm giá"]) - paid[cutoff][oid], Decimal(0))
    costs = {r["Mã hàng"]: number(r["Giá vốn"]) for r in rows(business / "DanhSachSanPham.xlsx", "Mã hàng") if r.get("Mã hàng")}
    stock = sum((number(r["Tồn cuối kỳ"]) * costs[r["Mã hàng"]]
                 for r in rows(business / "BaoCaoTonKho.xlsx", "Mã hàng")
                 if r.get("Mã hàng") in costs and number(r["Tồn cuối kỳ"]) > 0), Decimal(0))
    observed = {qid: totals[cutoff] for qid, cutoff in dates.items()}
    observed["q_0a6d039818f6"] = stock
    result = []
    for qid, amount in observed.items():
        actual = int(amount.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        expected = answers[qid]["answer"]
        result.append({"id": qid, "source_answer": actual, "gold": expected, "matches": actual == expected})
    output = root / "outputs/reported_cases/source_checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not all(row["matches"] for row in result):
        raise SystemExit("Source arithmetic differs from gold; inspect source semantics before changing runtime.")


if __name__ == "__main__":
    main()
