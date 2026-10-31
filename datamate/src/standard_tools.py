"""Small, auditable tools for standard questions with an unambiguous schema.

No question IDs, business IDs, gold answers, or model-generated numbers are used.
Ambiguous schemas and nonstandard rulebooks fall back to the normal planner.
Only SELECT of named source columns is needed from the database connection.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
import re
import unicodedata
from typing import Any, Optional


def fold(value: Any) -> str:
    value = unicodedata.normalize("NFD", str(value or "").lower().replace("đ", "d"))
    return "".join(c for c in value if unicodedata.category(c) != "Mn")


def words(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", fold(value)).strip()


def key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", fold(value))


ROLES = {
    "order": ("mahoadon", "madonhang", "madon", "sohoadon", "mahd"),
    "placed": ("ngaydat", "ngaydathang", "ngaylap", "thoigian", "ngayban", "ngaythang", "ngayhoadon", "ngay"),
    "created_at": ("gio", "thoigiandat", "thoigianlap", "ngaygio"),
    "status": ("trangthaidonhang", "trangthai", "tinhtrang", "tinhtrangdonhang", "ketqua", "ghichutt"),
    "total": ("tongsaugiamgia", "tongthanhtoan", "canthanhtoan", "tongphaitra"),
    "method": ("phuongthucthanhtoan", "phuongthuctt", "hinhthucthanhtoan", "hinhthuctt", "pttt"),
    "customer": ("makhachhang", "makh", "makhach"),
    "customer_name": ("tenkhachhang", "khachhang", "tenkhach", "tengoi"),
    "paid_at": ("ngaygiothu", "ngaythanhtoan", "ngaytra", "thoigian", "ngaythu", "ngay"),
    "amount": ("sotienthu", "sotientra", "tienthu", "sotien", "giatri"),
    "product": ("mahang", "mahanghoa", "masku", "masanpham", "masp"),
    "product_name": ("tenhang", "tensanpham", "tenhanghoa", "tensp", "tenhh", "tengoi"),
    "base_quantity": ("soluongquydoi", "slquydoi", "soluongcoban", "slcoban"),
    "stock": ("toncuoiky",),
    "cost": ("giavon", "giavonhang"),
}


def decimal(value: Any) -> Decimal:
    if value is None:
        raise ValueError("Missing source amount")
    if isinstance(value, bool):
        raise ValueError("Boolean is not a monetary amount")
    text = str(value).strip()
    if isinstance(value, str):
        text = re.sub(r"\s*(?:đ|vnđ|vnd|đồng)\s*$", "", text, flags=re.I).strip()
        if re.fullmatch(r"-?\d{1,3}(?:[., ]\d{3})+", text):
            text = re.sub(r"[., ]", "", text)
        else:
            text = text.replace(",", ".")
    result = Decimal(text)
    if not result.is_finite():
        raise ValueError("Non-finite source amount")
    return result


def day(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    text = str(value).strip()
    if re.fullmatch(r"\d{5}(?:\.\d+)?", text) and 43831 <= float(text) <= 47848:
        return (date(1899, 12, 30) + timedelta(days=int(float(text)))).isoformat()
    if re.match(r"^\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text[:10]).isoformat()
    dmy = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text)
    if dmy:
        return date(int(dmy[3]), int(dmy[2]), int(dmy[1])).isoformat()
    vietnamese = re.match(r"^(\d{1,2})\s*(?:thg|thang|tháng)\s*(\d{1,2})\s+(\d{4})", text, re.I)
    if vietnamese:
        return date(int(vietnamese[3]), int(vietnamese[2]), int(vietnamese[1])).isoformat()
    raise ValueError(f"Unresolved source date: {value!r}")


def currency(value: Decimal) -> int:
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


@dataclass
class StandardResult:
    answer: dict[str, Any]
    evidence: dict[str, Any]


def rule_is(rulebook: str, heading: str, expected: str) -> bool:
    for line in rulebook.splitlines():
        cells = line.split("|")
        if len(cells) >= 4 and words(cells[1]) == words(heading):
            return words(cells[2]) == words(expected)
    return False


def standard_debt_rules(rulebook: str) -> bool:
    return all(rule_is(rulebook, heading, expected) for heading, expected in [
        ("Đơn được tính vào nợ", "đơn không huỷ; đơn trả hàng vẫn tính nếu còn nợ"),
        ("Nợ một đơn tại ngày X", "phần chưa trả của tổng đơn (số khách phải trả cả đơn: đã trừ giảm giá trên cả đơn, gồm phí giao), tính các khoản trả đến hết ngày X. Còn nợ = cộng các đơn còn nợ > 0"),
        ("Đơn COD, đơn bán qua sàn TMĐT", "không phải khách nợ, kể cả khi chưa thu được tiền; bỏ khỏi công nợ và tuổi nợ"),
    ])


def _walkin(value: Any) -> bool:
    return words(value) in ("", "khach le", "le", "kl", "khach vang lai", "vang lai")


class StandardTools:
    def __init__(self, db: Any):
        self.db = db
        self._rows: dict[tuple, list[dict]] = {}

    def column(self, table: str, role: str) -> Optional[str]:
        meta = self.db.tables[table]
        for alias in ROLES[role]:
            found = [col for col in meta.column_types
                     if key(col) == alias or key(meta.column_mapping.get(col, col)) == alias]
            if len(found) == 1:
                return found[0]
            if len(found) > 1:
                return None
        return None

    def candidates(self, *roles: str) -> list[tuple[str, dict[str, str]]]:
        found = []
        for table in self.db.tables:
            mapping = {role: self.column(table, role) for role in roles}
            if all(mapping.values()):
                found.append((table, mapping))
        return found

    def rows(self, table: str, mapping: dict[str, str]) -> list[dict]:
        cache = (table, tuple(mapping.items()))
        if cache not in self._rows:
            quote = lambda s: '"' + s.replace('"', '""') + '"'
            cols = ", ".join(quote(col) for col in mapping.values())
            data = self.db.conn.execute(f"SELECT {cols} FROM {quote(table)}").fetchall()
            self._rows[cache] = [dict(zip(mapping, row)) for row in data]
        return self._rows[cache]

    def capability(self, question: str, rulebook: str = "") -> dict:
        """Check REQUIRED attributes against actual column labels before any answer.

        Missing a literal in one column is never sufficient for an unanswerable decision.
        An undocumented export column means unknown, and falls back to the planner.
        """
        q = fold(question)
        requirements = []
        if re.search(r"zalo\s*oa|kenh ban|ban (?:qua |tai quay|qua dien thoai|qua mang|online)|ban tren san", q):
            requirements.append(("kênh bán", r"kenh|ban[_ ]qua|nguon[_ ]don|loai[_ ](?:ban|don)|hinh[_ ]thuc[_ ]ban|sales.?channel|channel"))
        if re.search(r"gioi tinh|khach (?:hang )?(?:nam|nu)\b", q):
            requirements.append(("giới tính khách hàng", r"gioi.?tinh|nam.?nu|gender|sex"))
        if re.search(r"khach.*(?:o duong|duong|dia chi|nha o)", q):
            requirements.append(("địa chỉ khách hàng", r"dia.?chi|address|duong|street"))
        if re.search(r"lanh nghe|tay nghe|duoc khen|khen.*nhan vien|nhan vien.*khen|khach.*khen", q):
            requirements.append(("tay nghề/khen thưởng nhân viên", r"tay.?nghe|lanh.?nghe|ky.?nang|khen|danh.?gia|skill|rating"))
        if re.search(r"thanh toan (?:bang|qua)|phuong thuc thanh toan|hinh thuc thanh toan", q):
            requirements.append(("phương thức thanh toán", r"phuong.?thuc|hinh.?thuc|pttt|httt|payment.?method|payment.?type|cach[_ ]thanh[_ ]toan"))
        evidence = []
        labels = [(t, col, fold(col + " " + meta.column_mapping.get(col, col)))
                  for t, meta in self.db.tables.items() for col in meta.column_types
                  if meta.column_types[col].upper().strip('"') != "NULL"]
        # Unknown labels can encode an attribute via a README mapping. Do not claim absence.
        undocumented = [f"{t}.{c}" for t, c, label in labels if re.fullmatch(r"(?:col|cot|field|column)[_ ]?\d+.*", label)]
        def in_scope(table: str, col: str, concept: str) -> bool:
            if concept in ("giới tính khách hàng", "địa chỉ khách hàng"):
                columns = " ".join(self.db.tables[table].column_types)
                label = table + " " + columns
                return bool(self.column(table, "customer") or re.search(r"khach|customer|doi_tac", fold(label)))
            if concept == "tay nghề/khen thưởng nhân viên":
                label = table + " " + " ".join(self.db.tables[table].column_types)
                return bool(re.search(r"nhan.?vien|employee|staff|ma[_ ]nv", fold(label)))
            return True
        for concept, pattern in requirements:
            candidates = [f"{t}.{c}" for t, c, label in labels if re.search(pattern, label) and in_scope(t, c, concept)]
            evidence.append({"required": concept, "columns": candidates,
                             "state": "available" if candidates else "unknown" if undocumented else "unrecorded"})
        # A README or rulebook may explicitly define an otherwise missing attribute.
        # A general rule saying how to group by channel/payment is not evidence
        # that THIS shop records that attribute. Only its own README can map fields.
        documentation = fold(self.db.readme_text)
        for item in evidence:
            if item["state"] == "unrecorded":
                pattern = next(pattern for concept, pattern in requirements if concept == item["required"])
                docs = documentation
                if item["required"] in ("giới tính khách hàng", "địa chỉ khách hàng"):
                    docs = "\n".join(line for line in documentation.splitlines() if re.search(r"khach|customer", line))
                mapped_in_readme = any(re.search(pattern, line) and re.search(
                    r"theo cot|lay tu|tuong ung|nghia la|chinh la|mapping|quy uoc", line)
                    for line in docs.splitlines())
                if mapped_in_readme:
                    item["state"] = "unknown"
                elif item["required"] == "tay nghề/khen thưởng nhân viên" and re.search(r"lanh nghe|tay nghe|duoc khen", fold(rulebook)):
                    item["state"] = "unknown"
        missing = [item["required"] for item in evidence if item["state"] == "unrecorded"]
        return {"tool": "check_question_capabilities", "ok": True, "requirements": evidence,
                "missing": missing, "unsupported": bool(missing)}

    def solve(self, question: str, periods: list[dict], as_of: str, rulebook: str) -> Optional[StandardResult]:
        """Return None rather than guess whenever a tool's contract is not met."""
        valid = [p for p in periods if p.get("ok")]
        if len(valid) != 1:
            return None
        start, end = valid[0]["start"], valid[0]["end"]
        try:
            q = fold(question)
            if re.search(r"\be\b|khong (?:ai )?(?:ban|mua) duoc|khong ban ra duoc|khong phat sinh (?:don )?ban|chua ban duoc", q):
                result = self.unsold_items(q, start, end)
                if result is not None:
                    return result
            if re.search(r"\bno\b|\bcon thieu\b", q) and standard_debt_rules(rulebook):
                return self.debt(q, start, end, rulebook)
            stock_rule = rule_is(rulebook, "Giá trị hàng tồn kho", "tồn hết hôm nay của từng mặt hàng nhân giá vốn một đơn vị cơ bản ghi trong danh mục hàng; chỉ tính hàng còn tồn")
            if stock_rule and re.search(r"gia von", q) and re.search(r"ton|trong kho", q):
                return self.stock_value(q, end, as_of)
            count_rule = rule_is(rulebook, "Số đơn", "chỉ tính đơn không huỷ, không trả; cả khi đếm số đơn có một mặt hàng, số đơn của một khách. Khách đã mua trong kỳ là khách có ít nhất một đơn như vậy trong kỳ")
            if count_rule:
                return self.order_count(q, start, end)
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        return None

    def unsold_items(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Count/list previously sold products with no valid sale in the requested interval.

        This deliberately uses only a uniquely identified sales table and named columns;
        ambiguous schemas fall back to the planner.
        """
        candidates = self.candidates("placed", "product_name", "status")
        if len(candidates) != 1:
            return None
        table, mapping = candidates[0]
        created_at = self.column(table, "created_at")
        if created_at:
            mapping = {**mapping, "created_at": created_at}
        qty_col = self.column(table, "base_quantity")
        if qty_col:
            mapping = {**mapping, "base_quantity": qty_col}
        rows = self.rows(table, mapping)

        def valid(row: dict) -> bool:
            status = fold(row.get("status"))
            if re.search(r"huy|cancel|tra hang|return|refund|hoan hang", status):
                return False
            if row.get("base_quantity") is not None:
                try:
                    if decimal(row["base_quantity"]) <= 0:
                        return False
                except (ValueError, ArithmeticError):
                    return False
            return True

        previous, in_period = set(), set()
        for row in rows:
            product = row.get("product_name")
            if product is None or not str(product).strip() or not valid(row):
                continue
            try:
                sold_on = day(row.get("placed"))
            except (TypeError, ValueError):
                if row.get("created_at") is None:
                    continue
                try:
                    sold_on = day(row["created_at"])
                except (TypeError, ValueError):
                    continue
            item = key(product)
            if sold_on < start:
                previous.add(item)
            elif start <= sold_on <= end:
                in_period.add(item)
        unsold = sorted(previous - in_period)
        # Recover display names after set comparison; preserve one source spelling.
        names = {}
        for row in rows:
            product = row.get("product_name")
            if product is not None and key(product) in previous - in_period and valid(row):
                names.setdefault(key(product), str(product).strip())
        result_names = [names[item] for item in unsold]
        if re.search(r"liet ke|danh sach|ten (?:mat hang|hang)|mat hang nao|nhung mat hang nao", q):
            answer = {"type": "list", "answer": result_names}
        elif re.search(r"bao nhieu|\bmay\b|dem|so mat hang|tong so", q):
            answer = {"type": "number", "answer": len(unsold)}
        else:
            return None
        return StandardResult(answer, {"tool": "unsold_items", "table": table,
                                       "columns": mapping, "start": start, "end": end,
                                       "previous_skus": len(previous), "sold_in_period": len(in_period),
                                       "unsold_skus": len(unsold)})

    def order_count(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        # Only an unqualified count; named products, customers, ranges and channels use the planner.
        tail = re.sub(r"\b(?:quy\s*[1-4]|thang\s*\d{1,2})(?:\s*(?:nam|/|-)\s*\d{4})?", " ", q)
        tail = re.sub(r"\b(?:nam\s*\d{4}|hom nay|hom qua|thang nay|thang truoc|quy nay|quy truoc)\b", " ", tail)
        tail = words(tail)
        grammar = (r"(?:(?:e|cho|minh|toi|hoi|giup|tinh|tong|cong|trong)\s+)*"
                   r"(?:so don(?: hang)?|bao nhieu don(?: hang)?|may don(?: hang)?)"
                   r"(?:\s+(?:la|bao|nhieu|nhiu|bn|vay|nhi|do|the|a|ha|trong|cua|hang|shop|tong|cong))*")
        if not re.fullmatch(grammar, tail):
            return None
        candidates = self.candidates("order", "placed", "status")
        if len(candidates) != 1:
            # Prefer an explicitly monetary order header to a detail relation.
            candidates = [(t, m) for t, m in candidates if self.column(t, "total")]
        if len(candidates) != 1:
            return None
        table, mapping = candidates[0]
        ids = {str(r["order"]) for r in self.rows(table, mapping)
               if r["order"] is not None and start <= day(r["placed"]) <= end
               and not re.search(r"huy|cancel|tra|return|refund|hoan hang", fold(r["status"]))}
        return StandardResult({"type": "number", "answer": len(ids)},
                              {"tool": "count_valid_orders", "table": table, "columns": mapping,
                               "start": start, "end": end, "distinct_orders": len(ids)})

    def debt(self, q: str, start: str, end: str, rulebook: str) -> Optional[StandardResult]:
        if re.search(r"\bnhom\b(?! tuoi no)|\bkenh\b|%|phan tram|ti le|ty le|so voi|chenh lech|tang|giam|qua han|tre han", q):
            return None
        headers = self.candidates("order", "placed", "status", "total", "method")
        if len(headers) != 1:
            return None
        table, mapping = headers[0]
        for role in ("customer", "customer_name"):
            col = self.column(table, role)
            if col:
                mapping[role] = col
        payments = [(t, m) for t, m in self.candidates("order", "paid_at", "amount")
                    if t != table and not self.column(t, "product") and not self.column(t, "status")]
        if len(payments) != 1:
            return None
        pay_table, pay_mapping = payments[0]
        orders = {}
        for row in self.rows(table, mapping):
            if row["order"] is None:
                continue
            oid = str(row["order"])
            if oid in orders and orders[oid] != row:
                return None
            orders[oid] = row
        customer_catalog = None
        if "customer" in mapping and "customer_name" not in mapping:
            catalogs = [(t, m) for t, m in self.candidates("customer", "customer_name")
                        if t != table and not self.column(t, "order") and not self.column(t, "product")]
            if len(catalogs) == 1:
                catalog_table, catalog_cols = catalogs[0]
                name_by_id = {}
                for row in self.rows(catalog_table, catalog_cols):
                    cid = str(row["customer"])
                    if cid in name_by_id and name_by_id[cid] != row["customer_name"]:
                        return None
                    name_by_id[cid] = row["customer_name"]
                orders = {oid: {**row, "customer_name": name_by_id.get(str(row["customer"]))} for oid, row in orders.items()}
                customer_catalog = {"table": catalog_table, "columns": catalog_cols}
        # Use an exact customer identity when the question names someone.
        names = {str(row.get("customer_name")): str(row.get("customer")) for row in orders.values()
                 if not _walkin(row.get("customer_name"))}
        matches = [name for name in names if len(words(name)) >= 4 and (" " + words(name) + " ") in (" " + words(q) + " ")]
        if len(matches) > 1:
            return None
        named = matches[0] if matches else None
        generic_customer = re.search(r"\bkhach\b", q) and not re.search(
            r"khach (?:hang|con|dang|no|tra|da|mua|nao)|(?:so|may|nhieu|dem|top|\d+) khach", q)
        if generic_customer and not named:
            return None
        if named:
            if len({row.get("customer") for row in orders.values() if str(row.get("customer_name")) == named}) > 1:
                return None
            orders = {oid: row for oid, row in orders.items() if str(row.get("customer_name")) == named}
        eligible = {oid: row for oid, row in orders.items()
                    if day(row["placed"]) <= end and not re.search(r"huy|cancel", fold(row["status"]))
                    and not re.search(r"cod|thu ho|shopee|lazada|tiktok|san tmdt|marketplace", fold(row["method"]))}
        paid = defaultdict(Decimal)
        immediate = defaultdict(Decimal)
        repayment = Decimal(0)
        for row in self.rows(pay_table, pay_mapping):
            oid = str(row["order"])
            if oid not in eligible:
                continue
            when, amount = day(row["paid_at"]), decimal(row["amount"])
            bought = day(eligible[oid]["placed"])
            if when <= end:
                paid[oid] += amount
            if when == bought:
                immediate[oid] += amount
            if start <= when <= end and when > bought and amount > 0 and re.search(r"ghi no|credit|tra sau|debt", fold(eligible[oid]["method"])):
                repayment += amount
        base_evidence = {"tool": "debt_ledger", "orders": table, "payments": pay_table,
                         "order_columns": mapping, "payment_columns": pay_mapping, "start": start, "end": end}
        if customer_catalog:
            base_evidence["customer_catalog"] = customer_catalog
        flow = bool(re.search(r"no them|tra (?:bot )?no|thu no|mua chiu", q))
        if flow:
            if not rule_is(rulebook, "Nợ thêm, trả nợ, thu nợ trong kỳ", "chỉ đơn ghi nợ, không huỷ. Nợ thêm: phần tổng đơn chưa trả ngay trong ngày mua, của đơn đặt trong kỳ. Trả nợ / thu nợ: các khoản trả sau ngày mua có ngày trả trong kỳ, của mọi đơn ghi nợ (kể cả đơn kỳ trước, đơn trả hàng). Tiền trả cùng ngày mua là trả lúc mua. Hoàn tiền trả hàng không trừ"):
                return None
            added = sum((max(decimal(row["total"]) - immediate[oid], Decimal(0))
                         for oid, row in eligible.items() if start <= day(row["placed"]) <= end
                         and re.search(r"ghi no|credit|tra sau|debt", fold(row["method"]))), Decimal(0))
            if "no them" in q and re.search(r"\btra\b|thu no", q):
                answer = {"type": "list", "answer": [currency(added), currency(repayment)]}
            else:
                answer = {"type": "number", "answer": currency(added if "no them" in q else repayment)}
            return StandardResult(answer, {**base_evidence, "definition": "separate debt additions and later repayments"})
        balances = [(oid, row, max(decimal(row["total"]) - paid[oid], Decimal(0))) for oid, row in eligible.items()]
        balances = [(oid, row, amount) for oid, row, amount in balances if amount > 0]
        buckets = list(re.finditer(r"(\d+)\s*[-–—]\s*(\d+)\s*ngay|(?:tren|hon|qua)\s+(\d+)\s*ngay", q))
        if buckets:
            values = []
            for bucket in buckets:
                lo, hi = (int(bucket[1]), int(bucket[2])) if bucket[1] else (int(bucket[3]) + 1, None)
                total = sum((amount for _, row, amount in balances
                             if lo <= (date.fromisoformat(end) - date.fromisoformat(day(row["placed"]))).days
                             and (hi is None or (date.fromisoformat(end) - date.fromisoformat(day(row["placed"]))).days <= hi)), Decimal(0))
                values.append(currency(total))
            return StandardResult({"type": "list", "answer": values}, {**base_evidence, "definition": "positive balance per order, age from purchase date"})
        ranking = re.search(r"\b(?:top\s*)?(\d+)\s+khach\b", q)
        if ranking and "nhat" in q and re.search(r"so tien|bao nhieu|moi nguoi|kem|\bbang\b", q):
            grouped = defaultdict(Decimal)
            display = {}
            for _, row, amount in balances:
                name = row.get("customer_name")
                cid = str(row.get("customer") or words(name))
                if _walkin(cid) or _walkin(name):
                    continue
                grouped[cid] += amount
                display[cid] = name
            if not display:
                return None
            ranked = sorted(grouped, key=lambda cid: (-grouped[cid], cid))[:int(ranking[1])]
            return StandardResult({"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"],
                                  "rows": [[display[cid], currency(grouped[cid])] for cid in ranked]}}, base_evidence)
        if re.search(r"nhat|\btop\b|\bnao\b|\bbang\b|liet ke|theo khach|tung khach|moi khach", q):
            return None  # leave ranking/customer-name projection to the normal planner
        if re.search(r"(?:so|may|bao nhieu) khach|so khach.*bao nhieu", q):
            if "customer" not in mapping and "customer_name" not in mapping:
                return None
            clients = {str(row.get("customer") or row.get("customer_name")) for _, row, _ in balances
                       if ("customer_name" not in row or not _walkin(row.get("customer_name")))
                       and not _walkin(row.get("customer") or row.get("customer_name"))}
            return StandardResult({"type": "number", "answer": len(clients)}, base_evidence)
        if re.search(r"(?:so|may|bao nhieu) don\b", q):
            return StandardResult({"type": "number", "answer": len(balances)}, base_evidence)
        if not re.search(r"tong|bao nhieu|bn|nhieu|cong no", q):
            return None
        return StandardResult({"type": "number", "answer": currency(sum((amount for _, _, amount in balances), Decimal(0)))}, base_evidence)

    def stock_value(self, q: str, end: str, as_of: str) -> Optional[StandardResult]:
        match = re.search(r"du lieu co den het\s+(\d{1,2})/(\d{1,2})/(\d{4})", fold(self.db.readme_text))
        if not match:
            return None
        snapshot = f"{int(match[3]):04d}-{int(match[2]):02d}-{int(match[1]):02d}"
        if end != snapshot or end != as_of or re.search(r"\blo\b|het han|\bnhom\b|\bcua\b(?! (?:cua hang|shop|tiem|quan|nha thuoc))", q):
            return None
        stocks = self.candidates("product", "stock")
        costs = [(t, m) for t, m in self.candidates("product", "cost")
                 if self.column(t, "product_name") and not self.column(t, "order")]
        if len(stocks) != 1 or len(costs) != 1:
            return None
        ct, cm = costs[0]
        cm["product_name"] = self.column(ct, "product_name")
        catalog = {}
        for row in self.rows(ct, cm):
            code = str(row["product"])
            if code in catalog and catalog[code] != row:
                return None
            if len(words(row["product_name"])) >= 4 and words(row["product_name"]) in words(q):
                return None
            catalog[code] = row
        st, sm = stocks[0]
        total = Decimal(0)
        seen = set()
        for row in self.rows(st, sm):
            code = str(row["product"])
            if code in seen:
                return None
            seen.add(code)
            qty = decimal(row["stock"])
            if qty > 0:
                if code not in catalog:
                    return None
                total += qty * decimal(catalog[code]["cost"])
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "inventory_value", "snapshot_date": snapshot, "stock_table": st,
                               "cost_table": ct, "stock_columns": sm, "cost_columns": cm,
                               "definition": "sum of positive base-unit stock times catalog base-unit cost"})
