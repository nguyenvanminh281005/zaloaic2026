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
    return re.sub(r"[^a-z0-9]", "", fold(str(value or "").replace("³", "3").replace("²", "2")))


def ingredient_key(value: Any) -> str:
    normalized = key(value)
    aliases = {
        "phenylephrin": "phenylephrine",
        "clorpheniramin": "chlorpheniramine",
        "chlorpheniramin": "chlorpheniramine",
    }
    return aliases.get(normalized, normalized)


ROLES = {
    "order": ("mahoadon", "madonhang", "madon", "sohoadon", "mahd", "machungtu", "sohd", "soct", "sophieu", "maphieu", "orderid", "magiaodich", "mabill"),
    "placed": ("ngaydat", "ngaydathang", "ngaylap", "thoigian", "ngayban", "ngaythang", "ngayhoadon", "ngay", "ngaynhap", "ngaygiaodich"),
    "purchase_order": ("manhaphang", "maphieunhap", "sophieunhap", "sophieu"),
    "purchase_date": ("thoigian", "ngaynhap", "thoigiannhap", "ngaynhapkho"),
    "purchase_total": ("tonggiatrinhap", "tongtiennhap", "thanhtiennhap", "giatrinhap"),
    "supplier": ("manhacungcap", "mancc", "supplierid", "supplier_id"),
    "supplier_name": ("tennhacungcap", "tenncc", "nhacungcap", "suppliername", "tengoi"),
    "purchase_quantity": ("soluongnhap", "slnhap", "soluong", "sl"),
    "purchase_price": ("gianhap", "dongia", "giatien"),
    "purchase_unit": ("dvt", "dvtnhap", "donvi", "donvitinh"),
    "created_at": ("gio", "thoigiandat", "thoigianlap", "thoigiantao", "ngaygio"),
    "status": ("trangthaidonhang", "trangthai", "tinhtrang", "tinhtrangdonhang", "tinhtrangdon", "ketqua", "ghichutt", "xuly", "status"),
    "total": ("tongsaugiamgia", "tongthanhtoan", "canthanhtoan", "tongphaitra", "phaithu", "tongdon", "tongbill", "tongtienhang", "tongtien"),
    "revenue_total": ("tongsaugiamgia", "tongtienhang", "tongtienban", "doanhthu", "tienhang"),
    "method": ("phuongthucthanhtoan", "phuongthuctt", "hinhthucthanhtoan", "hinhthuctt", "pttt", "trabang"),
    "sales_channel": ("kenhban", "kenhbanhang", "kenh", "saleschannel", "channel", "nguondon", "nguonban"),
    "employee": ("manhanvien", "manv", "nguoiban", "nhanvienban", "employeeid", "staffid"),
    "customer": ("makhachhang", "makh", "makhach", "makhachmua", "makhachlesi", "customerid", "sokh"),
    "customer_name": ("tenkhachhang", "khachhang", "khachhangten", "tenkhach", "tengoi"),
    "customer_group": ("nhomkhachhang", "nhom", "loaikhach", "loaikhachhang", "tier"),
    "paid_at": ("ngaygiothu", "thoigianthu", "ngaythanhtoan", "ngaytra", "thoigian", "thoidiem", "ngaythu", "ngay"),
    "amount": ("sotienthu", "sotientra", "tienthu", "sotien", "tien", "tienban", "giatri", "amount", "thanhtien", "tongtien", "ttien", "t_tien"),
    "product": ("mahang", "mahanghoa", "mahh", "mavachean", "masku", "masanpham", "masp", "mamathang", "masanphamban", "idsp", "mamon"),
    "product_name": ("tenhang", "tensanpham", "sanpham", "tenhanghoa", "tensp", "tenhh", "tengoi", "product", "hang", "mon"),
    "product_group": ("nhomhanghoa", "nhomhang", "loaihang", "loaithucpham", "productgroup", "category", "danhmuc", "danhmucsanpham"),
    "base_quantity": ("soluongquydoi", "slquydoi", "soluongcoban", "slcoban", "soluongle", "slcoban", "slthucgiao"),
    "base_unit": ("donvicoban", "donvicosoban", "donvicoso", "donvicogoc", "donvichuan", "dvnho", "donvi", "dvt", "donvitinh"),
    "stock": ("toncuoiky", "tonthuc", "tonkho", "toncuoi", "toncuoingay"),
    "balance": ("conno", "conphaithu", "sotienno", "conthieu", "balance", "outstandingbalance"),
    "large_unit": ("donviquydoi", "dvlon", "donvilon", "donviban", "donvi", "dvt", "donvitinh"),
    "conversion_factor": ("hesoqd", "hesoquydoi", "bang", "quydoi", "tilequydoi"),
    "cost": ("giavon", "giavonhang", "giavonlucban"),
    "lot_id": ("malo", "malohang", "lotid", "lo"),
    "expiry": ("hansudung", "hsd", "han"),
    "lot_stock_quantity": ("slnhapquydoi", "slnhapdvtcoban", "soluongquydoi", "slquydoi", "soluongnhap"),
    "lot_purchase_cost": ("dongianhap", "gianhap"),
    "sold_from_lot": ("slquydoi", "soluongquydoi", "slsuat", "slquyrale", "soluong"),
    "returned_from_lot": ("sltraquydoi", "sltradvtcoban", "sltraquyrale", "soluongtraquydoi", "sltra", "soluongtra"),
    "sales_quantity": ("soluongsanpham", "soluong", "sl", "slg"),
    "sales_unit": ("donvitinh", "dvt", "donvi"),
    "prescription": ("thuockedon", "kedon", "bantheodon", "prescriptionrequired", "requiresprescription"),
    "ingredient": ("hoatchat", "activeingredient", "ingredient", "thanhphanhoatchat", "thanhphanchinh"),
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
        if re.search(r"zalo\s*oa|kenh ban|ban (?:qua |tai quay|qua (?:dien thoai|d+ie+n+j?\s*thoai)|qua mang|online)|ban tren san", q):
            requirements.append(("kênh bán", r"kenh|ban[_ ]qua|nguon[_ ]don|loai[_ ](?:ban|don)|hinh[_ ]thuc[_ ]ban|sales.?channel|channel"))
        if re.search(r"gioi tinh|khach (?:hang )?(?:nam|nu)\b", q):
            requirements.append(("giới tính khách hàng", r"gioi.?tinh|nam.?nu|gender|sex"))
        if re.search(r"khach.*(?:o duong|duong|dia chi|nha o)", q):
            requirements.append(("địa chỉ khách hàng", r"dia.?chi|address|duong|street"))
        if re.search(r"(?:trong kho|ton kho|con ton).*(?:con|bao nhieu|may|hop|cai|le)|(?:con|ton cuoi).*(?:trong kho|hop|cai|le)", q):
            requirements.append(("tồn kho tại thời điểm hỏi", r"ton.?kho|ton.?cuoi|ton.?thuc|stock|inventory"))
        if re.search(r"(?:trong so |so )khach.*(?:da mua|mua|don)|khach da mua", q):
            requirements.append(("ma dinh danh khach hang de dem khach", r"ma.?khach|ten.?khach|customer.?id|customer.?name|khach.?hang"))
        if re.search(r"lanh nghe|tay nghe|duoc khen|khen.*nhan vien|nhan vien.*khen|khach.*khen", q):
            requirements.append(("tay nghề/khen thưởng nhân viên", r"tay.?nghe|lanh.?nghe|ky.?nang|khen|danh.?gia|skill|rating"))
        if re.search(r"thanh toan (?:bang|qua)|phuong thuc thanh toan|hinh thuc thanh toan", q):
            requirements.append(("phương thức thanh toán", r"phuong.?thuc|hinh.?thuc|pttt|httt|payment.?method|payment.?type|cach[_ ]thanh[_ ]toan"))
        if re.search(r"loi nhat|lai gop|loi gop|lai rong|loi nhuan", q):
            requirements.append(("giá vốn/chi phí để tính lợi nhuận", r"gia.?von|gia.?nhap|cost|chi.?phi"))
        if re.search(r"lai rong|loi nhuan rong", q):
            requirements.append(("sổ chi phí", r"so.?chi|chi.?phi|expense"))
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
            if concept == "sổ chi phí":
                expense_tables = [t for t, meta in self.db.tables.items()
                                  if re.search(r"chi.?phi|expense", fold(t))
                                  and any(re.search(r"so.?tien|amount|gia.?tri", fold(c))
                                          for c in meta.column_types)]
                candidates.extend(f"{t}.{c}" for t in expense_tables for c in self.db.tables[t].column_types
                                  if re.search(r"so.?tien|amount|gia.?tri", fold(c)))
            evidence.append({"required": concept, "columns": candidates,
                             "state": "available" if candidates else "unknown" if undocumented else "unrecorded"})
        customer_frequency = bool(re.search(r"khach", q) and re.search(r"(?:trong so|so|ti le|ty le|phan tram|%)", q)
                                  and re.search(r"(?:da mua|mua).*(?:don|lan)|(?:don|lan).*(?:khach|mua)", q))
        if customer_frequency:
            def has_values(table: str, role: str) -> bool:
                column = self.column(table, role)
                return bool(column and self.db.tables[table].column_types.get(column, "").upper().strip('"') != "NULL")
            linked = self.candidates("order", "placed", "status", "customer") + self.candidates(
                "order", "placed", "status", "customer_name")
            # Flattened exports carry customer identity on every order line too.
            # The planner can count distinct orders/customers from those rows.
            linked = [(t, m) for t, m in linked
                      if any(has_values(t, role) for role in ("customer", "customer_name"))]
            evidence.append({"required": "customer identity linked to sales orders",
                             "columns": [f"{t}.{m['customer']}" if "customer" in m
                                         else f"{t}.{m['customer_name']}" for t, m in linked],
                             "state": "available" if linked else "unknown" if undocumented else "unrecorded"})
        # A README or rulebook may explicitly define an otherwise missing attribute.
        # A general rule saying how to group by channel/payment is not evidence
        # that THIS shop records that attribute. Only its own README can map fields.
        documentation = fold(self.db.readme_text)
        for item in evidence:
            if item["state"] == "unrecorded":
                # Some evidence describes a relationship rather than a direct
                # attribute regex (e.g. customer identity linked to orders).
                pattern = dict(requirements).get(item["required"])
                if pattern is None:
                    continue
                docs = documentation
                if item["required"] in ("giới tính khách hàng", "địa chỉ khách hàng"):
                    docs = "\n".join(line for line in documentation.splitlines() if re.search(r"khach|customer", line))
                mapped_in_readme = any(re.search(pattern, line) and re.search(
                    r"theo cot|lay tu|tuong ung|nghia la|chinh la|mapping|quy uoc", line)
                    for line in docs.splitlines())
                if mapped_in_readme:
                    item["state"] = "unknown"
        missing = [item["required"] for item in evidence if item["state"] == "unrecorded"]
        return {"tool": "check_question_capabilities", "ok": True, "requirements": evidence,
                "missing": missing, "unsupported": bool(missing)}

    def solve(self, question: str, periods: list[dict], as_of: str, rulebook: str) -> Optional[StandardResult]:
        """Return None rather than guess whenever a tool's contract is not met."""
        valid = [p for p in periods if p.get("ok")]
        q = fold(question)
        # Lot expiry lookups are anchored to a stock snapshot, not to the
        # temporal parser's inferred sales period. Run this before period gates.
        if re.search(r"\blo\b|lo hang", q) and re.search(r"gan het han|han dung gan nhat|han su dung", q):
            result = self.closest_expiring_lot(q, as_of, as_of)
            if result is not None:
                return result
        if (re.search(r"ton kho|ton cuoi", q) and re.search(r"\bchan\b", q) and re.search(r"\ble\b", q)
                and re.search(r"hom nay|cuoi ngay", q)):
            result = self.stock_unit_split(q, as_of, as_of)
            if result is not None:
                return result
        if len(valid) == 1 and re.search(r"\b(?:kg|g|mg|ml|lit|l|m3|m³|lon|chai|goi|vien|cai)\b", q) and re.search(r"ban ra|ban duoc|ban tong cong", q):
            result = self.base_unit_quantity(q, re.search(r"\b(kg|g|mg|ml|lit|l|m3|m³|lon|chai|goi|vien|cai)\b", q).group(1),
                                             valid[0]["start"], valid[0]["end"])
            if result is not None:
                return result
        if len(valid) == 2 and re.search(r"%|phan tram", q) and re.search(r"so .*?(vien|goi|chai|lon|kg|ml|m3|dia)", q):
            result = self.quantity_change(q, valid[0], valid[1])
            if result is not None:
                return result
        if len(valid) > 1 and re.search(r"doanh thu|dthu", q) and re.search(r"lan luot|thu tu|theo thu tu", q):
            result = self.revenue_list_for_periods(valid)
            if result is not None:
                return result
        if len(valid) == 2 and re.search(r"doanh thu|dthu", q) and re.search(r"%|phan tram|hon hay kem|tang|giam", q):
            result = self.period_revenue_change(valid[0], valid[1])
            if result is not None:
                return result
        if len(valid) == 3 and re.search(r"doanh thu|dthu", q) and re.search(r"tang lien tuc|tang lien tiep|co tang lien tuc", q):
            result = self.revenue_increases_continuously(valid)
            if result is not None:
                return result
        if len(valid) == 1 and re.search(r"doanh thu|dthu", q) and re.search(
            r"tang lien tuc|tang lien tiep|co tang lien tuc|3 thang lien nhau|ba thang lien nhau", q
        ):
            periods3 = self.three_calendar_month_periods(valid[0]["start"], valid[0]["end"])
            if periods3:
                result = self.revenue_increases_continuously(periods3)
                if result is not None:
                    return result
        if not valid and re.search(r"\blo\b|lo hang", q) and re.search(r"han dung|gan het han|het han", q):
            result = self.closest_expiring_lot(q, as_of, as_of)
            if result is not None:
                return result
        if len(valid) == 1 and re.search(r"doanh thu|dthu", q) and re.search(r"\b(?:3|ba) thang lien nhau\b|moi thang", q):
            result = self.monthly_revenue_list(start=valid[0]["start"], end=valid[0]["end"])
            if result is not None:
                return result
        if len(valid) != 1:
            return None
        start, end = valid[0]["start"], valid[0]["end"]
        try:
            if re.search(r"khach", q) and re.search(r"%|phan tram|ti le|ty le", q):
                result = self.customer_order_frequency(q, start, end)
                if result is not None:
                    return result
            if re.search(r"hoat chat", q) and re.search(r"doanh thu|dthu|ban duoc.*tien|tong cong.*tien", q):
                result = self.active_ingredient_revenue(question, start, end)
                if result is not None:
                    return result
            if re.search(r"loi nhat|lai nhat|loi nhuan cao nhat", q):
                result = self.best_gross_profit_product(start, end)
                if result is not None:
                    return result
            if re.search(r"nhan vien.*(?:ban gioi nhat|ban gioi|nhieu nhat)|nhan vien.*nhat", q):
                result = self.best_employee_by_revenue(start, end)
                if result is not None:
                    return result
            if re.search(r"loi gop|lai gop", q):
                result = self.gross_profit_total(start, end)
                if result is not None:
                    return result
            if re.search(r"lai rong|loi nhuan rong|tru het chi phi", q):
                result = self.net_profit_total(start, end)
                if result is not None:
                    return result
            if re.search(r"ngay nao", q) and re.search(r"doanh thu|ban dat nhat|ban nhieu tien nhat", q):
                result = self.peak_revenue_day(start, end)
                if result is not None:
                    return result
            if re.search(r"thuoc ke don", q) and re.search(r"%|phan tram|phan cua|ti trong", q):
                result = self.prescription_revenue_share(start, end)
                if result is not None:
                    return result
            if re.search(r"khong ke don|hong ke don|hok ke don|khong can don(?: bac si)?", q) and re.search(r"doanh thu|dthu|tien ban|ban hang", q):
                result = self.nonprescription_revenue(start, end)
                if result is not None:
                    return result
            if re.search(r"ca chieu.*ca sang|ca sang.*ca chieu", q) and re.search(r"doanh thu|dthu|%|phan tram", q):
                result = self.shift_revenue_change(q, start, end)
                if result is not None:
                    return result
            if re.search(r"ca sang", q) and re.search(r"doanh thu|dthu|tien ban|tien hang|\btien\b", q):
                result = self.shift_revenue_total(q, start, end)
                if result is not None:
                    return result
            if re.search(r"gia nhap.*binh quan|binh quan.*gia nhap", q):
                result = self.purchase_average_price(q, start, end)
                if result is not None:
                    return result
            if re.search(r"nhap.*(?:nha cung cap|ncc)|nha cung cap.*nhap", q) and re.search(r"nhieu nhat|nao", q):
                result = self.top_purchase_supplier(start, end)
                if result is not None:
                    return result
            if re.search(r"het han|han dung", q) and re.search(r"con ton|ton kho|ton", q):
                result = self.expiring_stock_items(start, end, as_of)
                if result is not None:
                    return result
            if re.search(r"nhom khach|khach nhom|nhom than thiet", q) and re.search(r"doanh thu|dthu|tien hang|mua total|dong gop|chiem|%|phan tram|ti le|ty le", q):
                result = self.customer_group_revenue_or_share(q, start, end)
                if result is not None:
                    return result
            if re.search(r"nhom\s", q) and re.search(r"doanh thu|dthu|thu duoc|tong.*tien|ti trong|phan tram|%", q):
                result = self.product_group_revenue_or_share(q, start, end)
                if result is not None:
                    return result
            if re.search(r"mat hang|san pham", q) and re.search(r"it[s]? nhat\s+\d+\s+don|\d+\s+don khac nhau tro len", q):
                result = self.products_in_min_orders(q, start, end)
                if result is not None:
                    return result
            if re.search(r"chenh lech.*nhap.*tru.*ban|nhap.*tru.*ban.*chenh lech|so nhap tru so ban", q):
                result = self.purchase_minus_sales(q, start, end)
                if result is not None:
                    return result
            if re.search(r"ton kho|ton cuoi|con may (?:xe|hop|thung)|chẵn|chan.*le", q) and re.search(r"\bchan\b|\ble\b", q):
                result = self.stock_unit_split(q, end, as_of)
                if result is not None:
                    return result
            unit_sale_question = bool(re.search(r"\b(?:kg|g|mg|ml|lit|l|m3|lon|chai|goi|vien|cai)\b", q)
                                      and re.search(r"\b(?:ban|ban ra|ban duoc)\b", q))
            unsold_question = (re.search(r"hang e\b|mat hang e\b|\be\s+han\b|khong (?:ai )?(?:ban|mua) duoc|khong ban ra duoc|khong phat sinh (?:don )?ban|chua ban duoc", q)
                               or (re.search(r"\be+s?\b", q) and re.search(r"mat hang|san pham", q)))
            if unsold_question and not unit_sale_question:
                result = self.unsold_items(q, start, end)
                if result is not None:
                    return result
            if re.search(r"\bno\b|\bcon thieu\b", q):
                result = self.debt(q, start, end, rulebook)
                if result is not None:
                    return result
            if re.search(r"lo\b|han dung|hsd", q) and re.search(r"von|ton|con ton|tien", q):
                result = self.lot_inventory_cost(start, end, as_of)
                if result is not None:
                    return result
            if re.search(r"lo\b|han dung|hsd", q) and re.search(r"gan het han|han dung gan nhat|han su dung", q):
                result = self.closest_expiring_lot(q, end, as_of)
                if result is not None:
                    return result
            if re.search(r"doanh thu|dthu|tien ban|tien hang", q) and re.search(
                r"cod|tien mat|\btm\b|cash|chuyen khoan|vi dien tu|ewallet", q
            ):
                result = self.payment_method_revenue(q, start, end)
                if result is not None:
                    return result
            if re.search(r"doanh thu|dthu|tien ban|tien hang", q) and re.search(r"dien thoai|d+ie+n+j?\s*thoai|zalo|tai quay|kenh ban", q):
                result = self.sales_channel_revenue(q, start, end)
                if result is not None:
                    return result
            if re.search(r"doanh thu|dthu", q) and not re.search(
                r"nhom|hang nao|mat hang|san pham|thuoc|ke don|cod|tien mat|\btm\b|chuyen khoan|vi dien tu|"
                r"dien thoai|d+ie+n+j?\s*thoai|zalo|tai quay|kenh ban|lan luot|moi loai",
                q,
            ):
                result = self.daily_revenue(start, end)
                if result is not None:
                    return result
            unit_match = re.search(r"\b(kg|g|mg|ml|lit|l|m3|lon|chai|goi|vien|cai)\b", q)
            if unit_match and re.search(r"\b(?:ban|ban ra|bán)\b", q):
                unit = next((g for g in unit_match.groups() if g), "")
                result = self.base_unit_quantity(q, unit, start, end)
                if result is not None:
                    return result
            if re.search(r"gia von", q) and re.search(r"ton|trong kho", q):
                result = self.stock_value(q, end, as_of)
                if result is not None:
                    return result
            count = self.order_count(q, start, end)
            if count is not None:
                return count
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        return None

    def monthly_revenue_list(self, start: str, end: str) -> Optional[StandardResult]:
        """Sum valid sales by calendar month and return the ordered monthly values."""
        details = [(t, m) for t, m in self.candidates("order", "amount")
                   if not self.column(t, "placed") and not self.column(t, "status")
                   and (self.column(t, "product") or self.column(t, "product_name"))]
        headers = [(t, m) for t, m in self.candidates("order", "placed", "status")
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        if not details or not headers or {t for t, _ in details} & {t for t, _ in headers}:
            return None
        totals: dict[str, Decimal] = defaultdict(Decimal)
        try:
            valid_orders: dict[str, str] = {}
            for ht, hm in headers:
                for row in self.rows(ht, hm):
                    if row["order"] is None or re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                        continue
                    when = day(row["placed"])
                    if start <= when <= end:
                        valid_orders[str(row["order"])] = when[:7]
            for dt, dm in details:
                for row in self.rows(dt, dm):
                    month = valid_orders.get(str(row["order"]))
                    if month:
                        totals[month] += decimal(row["amount"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        first = date.fromisoformat(start[:7] + "-01")
        last = date.fromisoformat(end[:7] + "-01")
        months = []
        cursor = first
        while cursor <= last:
            months.append(cursor.strftime("%Y-%m"))
            cursor = date(cursor.year + (cursor.month == 12), 1 if cursor.month == 12 else cursor.month + 1, 1)
        return StandardResult({"type": "list", "answer": [currency(totals[m]) for m in months]},
                              {"tool": "monthly_revenue_list", "details": [t for t, _ in details], "orders": [t for t, _ in headers],
                               "months": months, "period": [start, end]})

    @staticmethod
    def three_calendar_month_periods(start: str, end: str) -> Optional[list[dict]]:
        """Build three inclusive month windows only when the input covers exactly those months."""
        try:
            first, last = date.fromisoformat(start), date.fromisoformat(end)
        except ValueError:
            return None
        month_index = lambda d: d.year * 12 + d.month
        if month_index(last) - month_index(first) != 2 or first.day != 1:
            return None
        next_month = date(last.year + (last.month == 12), 1 if last.month == 12 else last.month + 1, 1)
        if (next_month - timedelta(days=1)) != last:
            return None
        periods = []
        cursor = date(first.year, first.month, 1)
        for _ in range(3):
            following = date(cursor.year + (cursor.month == 12), 1 if cursor.month == 12 else cursor.month + 1, 1)
            periods.append({"ok": True, "start": cursor.isoformat(), "end": (following - timedelta(days=1)).isoformat()})
            cursor = following
        return periods

    def revenue_list_for_periods(self, periods: list[dict]) -> Optional[StandardResult]:
        """Return revenue for each explicitly requested period in the same order."""
        if not periods:
            return None
        headers = self.candidates("order", "placed", "status", "revenue_total")
        if len(headers) == 1:
            table, mapping = headers[0]
            totals = [Decimal(0) for _ in periods]
            try:
                for row in self.rows(table, mapping):
                    if row["order"] is None or re.search(
                        r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                    ):
                        continue
                    when = day(row["placed"])
                    amount = decimal(row["revenue_total"])
                    for i, period in enumerate(periods):
                        if period["start"] <= when <= period["end"]:
                            totals[i] += amount
            except (ValueError, ArithmeticError, TypeError, KeyError):
                return None
            return StandardResult({"type": "list", "answer": [currency(v) for v in totals]},
                                  {"tool": "revenue_list_for_periods", "table": table,
                                   "periods": [[p["start"], p["end"]] for p in periods]})
        flat = self.candidates("placed", "status", "amount")
        if flat:
            totals = [Decimal(0) for _ in periods]
            try:
                for table, mapping in flat:
                    for row in self.rows(table, mapping):
                        if re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                            continue
                        when = day(row["placed"])
                        for i, period in enumerate(periods):
                            if period["start"] <= when <= period["end"]:
                                totals[i] += decimal(row["amount"])
            except (ValueError, ArithmeticError, TypeError, KeyError):
                return None
            return StandardResult({"type": "list", "answer": [currency(v) for v in totals]},
                                  {"tool": "revenue_list_for_periods", "details": [t for t, _ in flat],
                                   "periods": [[p["start"], p["end"]] for p in periods],
                                   "schema": "flat order lines"})
        # Joined-detail exports keep date/status on the order header and amount on lines.
        first, last = min(p["start"] for p in periods), max(p["end"] for p in periods)
        monthly = self.monthly_revenue_list(first, last)
        if monthly is None:
            return None
        cursor = date.fromisoformat(first[:7] + "-01")
        by_month = {}
        for amount in monthly.answer["answer"]:
            by_month[cursor.strftime("%Y-%m")] = amount
            cursor = date(cursor.year + (cursor.month == 12), 1 if cursor.month == 12 else cursor.month + 1, 1)
        values = []
        for period in periods:
            if period["start"][:7] != period["end"][:7] or period["start"][:7] not in by_month:
                return None
            values.append(by_month[period["start"][:7]])
        return StandardResult({"type": "list", "answer": values},
                              {"tool": "revenue_list_for_periods", "source": monthly.evidence,
                               "periods": [[p["start"], p["end"]] for p in periods]})

    def best_employee_by_revenue(self, start: str, end: str) -> Optional[StandardResult]:
        """Rank seller IDs using invoice revenue or summed order detail revenue."""
        direct_headers = [(t, m) for t, m in self.candidates(
            "order", "placed", "status", "employee", "revenue_total"
        ) if not self.column(t, "product") and not self.column(t, "product_name")]
        headers = direct_headers or [
            (t, m) for t, m in self.candidates("order", "placed", "status", "employee")
            if not self.column(t, "product") and not self.column(t, "product_name")
        ]
        if len(headers) != 1:
            return None
        table, mapping = headers[0]
        totals: dict[str, Decimal] = defaultdict(Decimal)
        order_owner: dict[str, str] = {}
        try:
            for row in self.rows(table, mapping):
                employee = str(row["employee"] or "").strip()
                if not employee or row["order"] is None or re.search(
                    r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                ):
                    continue
                if start <= day(row["placed"]) <= end:
                    order_id = str(row["order"])
                    if order_id in order_owner and order_owner[order_id] != employee:
                        return None
                    order_owner[order_id] = employee
                    if "revenue_total" in row:
                        totals[employee] += decimal(row["revenue_total"])
            if "revenue_total" not in mapping:
                details = [(t, m) for t, m in self.candidates("order", "amount")
                           if t != table and not self.column(t, "placed") and not self.column(t, "status")]
                if len(details) != 1:
                    return None
                detail_table, detail_map = details[0]
                for row in self.rows(detail_table, detail_map):
                    employee = order_owner.get(str(row["order"]))
                    if employee:
                        totals[employee] += decimal(row["amount"])
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        if not totals:
            return None
        winner = min(totals, key=lambda employee: (-totals[employee], employee))
        return StandardResult({"type": "string", "answer": winner},
                              {"tool": "best_employee_by_revenue", "table": table,
                               "period": [start, end], "totals": {k: str(v) for k, v in totals.items()}})

    def active_ingredient_revenue(self, question: str, start: str, end: str) -> Optional[StandardResult]:
        """Match the complete ingredient combination in the medicine catalog, then sum its sales."""
        q = fold(question)
        mention = re.search(r"hoat chat\s+(.+?)(?=\s+(?:thang|trong|nam)\b|[?.!]|$)", q)
        if not mention:
            return None
        requested = {ingredient_key(part) for part in re.split(r"[+,;]", mention.group(1)) if key(part)}
        if not requested:
            return None
        catalogs = self.candidates("product", "ingredient")
        headers = self.candidates("order", "placed", "status")
        non_detail_headers = [(t, m) for t, m in headers
                              if not self.column(t, "product") and not self.column(t, "product_name")]
        if non_detail_headers:
            headers = non_detail_headers
        detail_candidates = [(t, m) for t, m in self.candidates("order", "product", "amount")
                             if not self.column(t, "placed") and not self.column(t, "status")]
        # Some exports contain only a display name in sales details. In that case
        # bridge the medicine SKU through the product catalog to the exact name.
        name_details = [(t, m) for t, m in self.candidates("order", "product_name", "amount")
                        if not self.column(t, "placed") and not self.column(t, "status")]
        flat_details = self.candidates("placed", "status", "product_name", "amount")
        bridges = self.candidates("product", "product_name")
        joined_by_table = {}
        for table, mapping in name_details + detail_candidates:
            # Prefer a SKU on the same table over matching through a display name.
            if table not in joined_by_table or "product" in mapping:
                joined_by_table[table] = mapping
        joined_details = list(joined_by_table.items())
        if len(catalogs) != 1 or (not flat_details and len(joined_details) != 1):
            return None
        mt, mm = catalogs[0]
        flat = bool(flat_details)
        if flat:
            dt, dm = flat_details[0]
            ht = None
        else:
            if not headers:
                return None
            dt, dm = joined_details[0]
        if mt == dt or (not flat and dt in {t for t, _ in headers}):
            return None
        product_ids = set()
        try:
            for row in self.rows(mt, mm):
                parts = {ingredient_key(p) for p in re.split(r"[+,;]", str(row["ingredient"] or "")) if key(p)}
                if parts == requested:
                    product_ids.add(str(row["product"]))
            if not product_ids:
                return None
            product_names = set()
            if "product_name" in dm:
                if len(bridges) != 1:
                    return None
                bt, bm = bridges[0]
                product_names = {str(r["product_name"]) for r in self.rows(bt, bm)
                                 if str(r["product"]) in product_ids}
                if not product_names:
                    return None
            valid_orders = set()
            if not flat:
                for ht, hm in headers:
                    for row in self.rows(ht, hm):
                        if row["order"] is not None and start <= day(row["placed"]) <= end and not re.search(
                            r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                        ):
                            valid_orders.add(str(row["order"]))
            total = Decimal(0)
            for row in self.rows(dt, dm):
                id_match = str(row.get("product")) in product_ids if "product" in dm else False
                name_match = key(row.get("product_name")) in {key(n) for n in product_names} if "product_name" in dm else False
                if flat:
                    valid = start <= day(row["placed"]) <= end and not re.search(
                        r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                    )
                else:
                    valid = str(row["order"]) in valid_orders
                if valid and (id_match or name_match):
                    total += decimal(row["amount"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "active_ingredient_revenue", "catalog": mt, "details": dt,
                               "orders": [t for t, _ in headers] if not flat else None,
                               "product_ids": sorted(product_ids), "period": [start, end]})

    def prescription_revenue_share(self, start: str, end: str) -> Optional[StandardResult]:
        """Share of valid line revenue from prescription medicines in all valid revenue."""
        details = [(t, m) for t, m in self.candidates("order", "product", "amount")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        flat_details = self.candidates("placed", "status", "product_name", "amount")
        headers = self.candidates("order", "placed", "status")
        medicines = self.candidates("product", "prescription")
        if len(details) + len(flat_details) != 1 or len(medicines) != 1:
            return None
        flat = bool(flat_details)
        dt, dm = (flat_details if flat else details)[0]
        if not flat and len(headers) != 1:
            return None
        ht, hm = (None, None) if flat else headers[0]
        mt, mm = medicines[0]
        bridges = self.candidates("product", "product_name") if flat else []
        if mt == dt or (not flat and len({dt, ht, mt}) != 3) or (flat and len(bridges) != 1):
            return None
        try:
            valid_orders = set()
            if not flat:
                for row in self.rows(ht, hm):
                    if row["order"] is not None and start <= day(row["placed"]) <= end and not re.search(
                        r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                    ):
                        valid_orders.add(str(row["order"]))
            rx = set()
            for row in self.rows(mt, mm):
                value = words(row["prescription"])
                if value in ("1", "true", "yes", "co", "ke don"):
                    rx.add(str(row["product"]))
                elif value not in ("", "0", "false", "no", "khong", "khong ke don"):
                    return None
            product_names = set()
            if flat:
                bt, bm = bridges[0]
                product_names = {str(r["product_name"]) for r in self.rows(bt, bm)
                                 if str(r["product"]) in rx}
            total = Decimal(0); rx_total = Decimal(0)
            for row in self.rows(dt, dm):
                if flat:
                    valid = start <= day(row["placed"]) <= end and not re.search(
                        r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                    )
                else:
                    valid = str(row["order"]) in valid_orders
                if valid:
                    amount = decimal(row["amount"]); total += amount
                    if ((str(row.get("product")) in rx if "product" in dm else False) or
                        (key(row.get("product_name")) in {key(n) for n in product_names} if "product_name" in dm else False)):
                        rx_total += amount
            if total == 0:
                return None
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "percent", "answer": round(float(rx_total * 100 / total), 2)},
                              {"tool": "prescription_revenue_share", "details": dt, "orders": ht,
                               "catalog": mt, "revenue": str(total), "prescription_revenue": str(rx_total),
                               "period": [start, end]})

    def best_gross_profit_product(self, start: str, end: str) -> Optional[StandardResult]:
        """Rank products by line revenue minus unit cost times sold base quantity."""
        # ``cost`` in sales data conventionally prices one unit in the sales unit.
        # Prefer sales quantity; multiplying it by a converted base quantity can
        # overstate COGS by a pack/unit conversion factor.
        details = [(t, m) for t, m in self.candidates("order", "product", "amount", "sales_quantity", "cost")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if not details:
            details = [(t, m) for t, m in self.candidates("order", "product", "amount", "base_quantity", "cost")
                       if not self.column(t, "placed") and not self.column(t, "status")]
        if not details:
            details = [(t, m) for t, m in self.candidates("order", "product", "amount", "base_quantity")
                       if not self.column(t, "placed") and not self.column(t, "status")]
            if not details:
                details = [(t, m) for t, m in self.candidates("order", "product", "amount", "sales_quantity")
                           if not self.column(t, "placed") and not self.column(t, "status")]
        headers = [(t, m) for t, m in self.candidates("order", "placed", "status")
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        catalogs = self.candidates("product", "product_name")
        costs = [(t, m) for t, m in self.candidates("product", "cost")
                 if not self.column(t, "order") and not self.column(t, "stock")]
        if not details or not headers or len(catalogs) != 1 or any("cost" not in m for _, m in details) and len(costs) != 1:
            return None
        ct, cm = catalogs[0]
        if any(t == ct for t, _ in details) or any(t == ct for t, _ in headers):
            return None
        try:
            valid_orders = set()
            for ht, hm in headers:
                for row in self.rows(ht, hm):
                    if row["order"] is not None and start <= day(row["placed"]) <= end and not re.search(
                        r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                    ):
                        valid_orders.add(str(row["order"]))
            names = {}
            for row in self.rows(ct, cm):
                pid = str(row["product"])
                name = str(row["product_name"])
                if pid in names and key(names[pid]) != key(name):
                    return None
                names[pid] = name
            catalog_cost = {}
            if any("cost" not in mapping for _, mapping in details):
                for cost_table, cost_mapping in costs:
                    for row in self.rows(cost_table, cost_mapping):
                        pid = str(row["product"])
                        amount = decimal(row["cost"])
                        if pid in catalog_cost and catalog_cost[pid] != amount:
                            return None
                        catalog_cost[pid] = amount
            profit = defaultdict(Decimal)
            for dt, dm in details:
                quantity_role = "sales_quantity" if "sales_quantity" in dm else "base_quantity"
                for row in self.rows(dt, dm):
                    pid = str(row["product"])
                    if str(row["order"]) not in valid_orders or pid not in names:
                        continue
                    unit_cost = decimal(row["cost"]) if "cost" in dm else catalog_cost.get(pid)
                    if unit_cost is None:
                        return None
                    profit[pid] += decimal(row["amount"]) - unit_cost * decimal(row[quantity_role])
            if not profit:
                return None
        except (ValueError, ArithmeticError, TypeError):
            return None
        winner = min(profit, key=lambda pid: (-profit[pid], pid))
        return StandardResult({"type": "string", "answer": names[winner]},
                              {"tool": "best_gross_profit_product", "details": [t for t, _ in details], "orders": [t for t, _ in headers],
                               "catalog": ct, "gross_profit": str(profit[winner]),
                               "period": [start, end]})

    def gross_profit_total(self, start: str, end: str) -> Optional[StandardResult]:
        # Price and quantity must use the same unit. In this schema, unit cost
        # is normally recorded per sales unit, so use sold sales-unit quantity.
        details = [(t, m) for t, m in self.candidates("order", "amount", "sales_quantity", "cost")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if not details:
            details = [(t, m) for t, m in self.candidates("order", "amount", "base_quantity", "cost")
                       if not self.column(t, "placed") and not self.column(t, "status")]
        if not details:
            details = [(t, m) for t, m in self.candidates("order", "product", "amount", "base_quantity")
                       if not self.column(t, "placed") and not self.column(t, "status")]
            if not details:
                details = [(t, m) for t, m in self.candidates("order", "product", "amount", "sales_quantity")
                           if not self.column(t, "placed") and not self.column(t, "status")]
        headers = [(t, m) for t, m in self.candidates("order", "placed", "status")
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        costs = [(t, m) for t, m in self.candidates("product", "cost")
                 if not self.column(t, "order") and not self.column(t, "stock")]
        if not details or not headers or any("cost" not in m for _, m in details) and len(costs) != 1:
            return None
        if any(t in {h for h, _ in headers} for t, _ in details):
            return None
        try:
            valid_orders = set()
            for ht, hm in headers:
                for row in self.rows(ht, hm):
                    status = fold(row.get("status"))
                    if row["order"] is not None and start <= day(row["placed"]) <= end and not re.search(
                        r"huy|cancel|tra hang|return|refund|hoan hang", status
                    ):
                        valid_orders.add(str(row["order"]))
            catalog_cost = {}
            if any("cost" not in mapping for _, mapping in details):
                for cost_table, cost_mapping in costs:
                    for row in self.rows(cost_table, cost_mapping):
                        pid = str(row["product"])
                        amount = decimal(row["cost"])
                        if pid in catalog_cost and catalog_cost[pid] != amount:
                            return None
                        catalog_cost[pid] = amount
            total = Decimal(0)
            for dt, dm in details:
                quantity_role = "sales_quantity" if "sales_quantity" in dm else "base_quantity"
                for row in self.rows(dt, dm):
                    if str(row["order"]) not in valid_orders:
                        continue
                    unit_cost = decimal(row["cost"]) if "cost" in dm else catalog_cost.get(str(row.get("product")))
                    if unit_cost is None:
                        return None
                    total += decimal(row["amount"]) - unit_cost * decimal(row[quantity_role])
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "gross_profit_total", "details": [t for t, _ in details], "orders": [t for t, _ in headers],
                               "gross_profit": str(total), "period": [start, end]})

    def net_profit_total(self, start: str, end: str) -> Optional[StandardResult]:
        gross = self.gross_profit_total(start, end)
        if gross is None:
            return None
        month = start[:7]
        tables = []
        for table, meta in self.db.tables.items():
            if not re.search(r"chi.?phi|expense", fold(table)):
                continue
            amount_col = next((c for c in meta.column_types
                               if key(c) in ("sotien", "sotienchi", "chiphi", "amount", "giatri")), None)
            period_col = next((c for c in meta.column_types
                               if key(c) in ("thang", "thangnam", "ky", "ngay", "ngaychi", "period", "month")), None)
            if amount_col and period_col:
                tables.append((table, {"expense_amount": amount_col, "expense_period": period_col}))
        if len(tables) != 1:
            return None
        table, mapping = tables[0]
        expenses = Decimal(0)
        try:
            for row in self.rows(table, mapping):
                raw = str(row["expense_period"] or "").strip()
                match = re.search(r"^(\d{4})[-/](\d{1,2})$", raw)
                if match:
                    row_month = f"{int(match[1]):04d}-{int(match[2]):02d}"
                else:
                    match = re.search(r"(?:thang\s*)?(\d{1,2})[-/](\d{4})", fold(raw))
                    if match:
                        row_month = f"{int(match[2]):04d}-{int(match[1]):02d}"
                    else:
                        row_month = day(raw)[:7]
                if row_month == month:
                    expenses += decimal(row["expense_amount"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        gross_value = decimal(gross.answer["answer"])
        net = gross_value - expenses
        return StandardResult({"type": "number", "answer": currency(net)},
                              {"tool": "net_profit_total", "gross_profit": str(gross_value),
                               "expense_table": table, "expenses": str(expenses), "period": [start, end]})

    def peak_revenue_day(self, start: str, end: str) -> Optional[StandardResult]:
        # Some exports put net revenue on each order header and have no separate
        # detail table in the daily ledger. Rank those order totals directly.
        direct = [(t, m) for t, m in self.candidates("order", "placed", "status", "revenue_total")
                  if not self.column(t, "product") and not self.column(t, "product_name")]
        if direct:
            totals = defaultdict(Decimal)
            try:
                for table, mapping in direct:
                    for row in self.rows(table, mapping):
                        when = day(row["placed"])
                        if row["order"] is not None and start <= when <= end and not re.search(
                            r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                        ):
                            totals[when] += decimal(row["revenue_total"])
            except (ValueError, ArithmeticError, TypeError, KeyError):
                return None
            if totals:
                best = min(totals, key=lambda when: (-totals[when], when))
                return StandardResult({"type": "date", "answer": best},
                                      {"tool": "peak_revenue_day", "tables": [t for t, _ in direct],
                                       "peak_revenue": str(totals[best]), "period": [start, end],
                                       "schema": "order-header revenue"})
        headers = [(t, m) for t, m in self.candidates("order", "placed", "status")
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        details = [(t, m) for t, m in self.candidates("order", "amount")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if len(headers) != 1 or len(details) != 1 or headers[0][0] == details[0][0]:
            return None
        ht, hm = headers[0]; dt, dm = details[0]
        dates = {}
        try:
            for row in self.rows(ht, hm):
                if row["order"] is None:
                    continue
                when = day(row["placed"])
                if start <= when <= end and not re.search(
                    r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                ):
                    dates[str(row["order"])] = when
            totals = defaultdict(Decimal)
            for row in self.rows(dt, dm):
                when = dates.get(str(row["order"]))
                if when:
                    totals[when] += decimal(row["amount"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        if not totals:
            return None
        best = min(totals, key=lambda when: (-totals[when], when))
        return StandardResult({"type": "date", "answer": best},
                              {"tool": "peak_revenue_day", "table": dt, "orders": ht,
                               "peak_revenue": str(totals[best]), "period": [start, end]})

    def product_group_revenue_or_share(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Return revenue or shop revenue share for an exactly named catalog group."""
        match = re.search(r"\bnhom\s+(.+?)(?=\s+(?:chiem|dong gop|trong|thu duoc|doanh thu|dthu|bnhiu|bao nhieu|ban duoc|tong|total)|$)", q)
        if not match:
            return None
        requested = key(match.group(1))
        catalogs = self.candidates("product_name", "product_group")
        flat = self.candidates("placed", "status", "product_name", "amount")
        joined_details = [(t, m) for t, m in self.candidates("order", "product", "amount")
                          if not self.column(t, "placed") and not self.column(t, "status")]
        headers = [(t, m) for t, m in self.candidates("order", "placed", "status")
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        if len(catalogs) != 1 or (not flat and (not joined_details or not headers)):
            return None
        ct, cm = catalogs[0]
        try:
            group_products = {str(row["product"]): str(row["product_name"]) for row in self.rows(ct, cm)
                              if requested and requested in key(row["product_group"])}
            if not group_products:
                return None
            total, shop_total = Decimal(0), Decimal(0)
            if flat:
                for dt, dm in flat:
                    if dt == ct:
                        continue
                    for row in self.rows(dt, dm):
                        when = day(row["placed"])
                        if start <= when <= end and not re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                            amount = decimal(row["amount"])
                            shop_total += amount
                            if key(row["product_name"]) in {key(name) for name in group_products.values()}:
                                total += amount
            else:
                valid_orders = set()
                for ht, hm in headers:
                    for row in self.rows(ht, hm):
                        if row["order"] is not None and start <= day(row["placed"]) <= end and not re.search(
                            r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                        ):
                            valid_orders.add(str(row["order"]))
                for dt, dm in joined_details:
                    for row in self.rows(dt, dm):
                        if str(row["order"]) in valid_orders:
                            amount = decimal(row["amount"])
                            shop_total += amount
                            if str(row["product"]) in group_products:
                                total += amount
        except (ValueError, ArithmeticError, TypeError):
            return None
        if re.search(r"%|phan tram|ti trong|ty trong|chiem", q):
            if shop_total <= 0:
                return None
            answer = float((total * Decimal(100) / shop_total).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            output = {"type": "percent", "answer": answer}
        else:
            output = {"type": "number", "answer": currency(total)}
        return StandardResult(output, {"tool": "product_group_revenue_or_share", "catalog": ct,
                                       "details": [t for t, _ in (flat or joined_details)],
                                       "group": match.group(1), "group_revenue": str(total),
                                       "shop_revenue": str(shop_total), "period": [start, end]})

    def daily_revenue(self, start: str, end: str) -> Optional[StandardResult]:
        headers = [(t, m) for t, m in self.candidates("order", "placed", "status", "revenue_total")
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        if len(headers) != 1:
            return None
        table, mapping = headers[0]
        total = Decimal(0)
        for row in self.rows(table, mapping):
            try:
                when = day(row["placed"])
                if start <= when <= end and not re.search(
                    r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                ):
                    total += decimal(row["revenue_total"])
            except (ValueError, ArithmeticError, TypeError):
                continue
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "daily_revenue", "table": table, "period": [start, end],
                               "metric": mapping["revenue_total"]})

    def nonprescription_revenue(self, start: str, end: str) -> Optional[StandardResult]:
        # Some exports repeat order date/status on every detail row. In that schema,
        # the detail table is already the joined order ledger and must be summed directly.
        named_flat = self.candidates("order", "placed", "status", "product_name", "amount")
        product_catalogues = self.candidates("product", "product_name")
        medicine_catalogues = self.candidates("product", "prescription")
        if len(named_flat) == 1 and len(product_catalogues) == 1 and len(medicine_catalogues) == 1:
            dt, dm = named_flat[0]
            pt, pm = product_catalogues[0]
            mt, mm = medicine_catalogues[0]
            if len({dt, pt, mt}) == 3:
                try:
                    product_ids_by_name = defaultdict(set)
                    for row in self.rows(pt, pm):
                        product_ids_by_name[key(row["product_name"])].add(str(row["product"]))
                    rx = {}
                    for row in self.rows(mt, mm):
                        val = words(row["prescription"])
                        if val in ("1", "true", "yes", "co", "ke don"):
                            rx[str(row["product"])] = True
                        elif val in ("", "0", "false", "no", "khong", "khong ke don"):
                            rx[str(row["product"])] = False
                        else:
                            return None
                    total = Decimal(0)
                    for row in self.rows(dt, dm):
                        if not start <= day(row["placed"]) <= end or re.search(
                            r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                        ):
                            continue
                        ids = product_ids_by_name.get(key(row["product_name"]), set())
                        if len(ids) > 1:
                            return None
                        if not ids or rx.get(next(iter(ids))) is not True:
                            total += decimal(row["amount"])
                except (ValueError, ArithmeticError, TypeError, KeyError):
                    return None
                return StandardResult({"type": "number", "answer": currency(total)},
                                      {"tool": "nonprescription_revenue", "details": dt,
                                       "product_catalog": pt, "medicine_catalog": mt,
                                       "period": [start, end], "schema": "named flat order lines"})
        flat = self.candidates("order", "placed", "status", "product", "amount")
        medicines = self.candidates("product", "prescription")
        flat = [(t, m) for t, m in flat if not self.column(t, "method")]
        if len(flat) == 1 and len(medicines) == 1 and flat[0][0] != medicines[0][0]:
            dt, dm = flat[0]
            mt, mm = medicines[0]
            try:
                valid_rx = {}
                for row in self.rows(mt, mm):
                    pid = str(row["product"])
                    value = words(row["prescription"])
                    if value in ("1", "true", "yes", "co", "ke don"):
                        flag = True
                    elif value in ("", "0", "false", "no", "khong", "khong ke don"):
                        flag = False
                    else:
                        return None
                    if pid in valid_rx and valid_rx[pid] != flag:
                        return None
                    valid_rx[pid] = flag
                total = sum((decimal(row["amount"]) for row in self.rows(dt, dm)
                             if start <= day(row["placed"]) <= end
                             and not re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"]))
                             and valid_rx.get(str(row["product"])) is not True), Decimal(0))
            except (ValueError, ArithmeticError, TypeError, KeyError):
                return None
            return StandardResult({"type": "number", "answer": currency(total)},
                                  {"tool": "nonprescription_revenue", "details": dt,
                                   "medicine_catalog": mt, "period": [start, end],
                                   "schema": "flat order detail rows"})
        details = self.candidates("order", "product", "amount")
        details = [(t, m) for t, m in details if not self.column(t, "placed") and not self.column(t, "status")]
        headers = self.candidates("order", "placed", "status")
        non_detail_headers = [(t, m) for t, m in headers
                              if not self.column(t, "product") and not self.column(t, "product_name")]
        if non_detail_headers:
            headers = non_detail_headers
        medicines = self.candidates("product", "prescription")
        if len(details) != 1 or not headers or len(medicines) != 1:
            return None
        dt, dm = details[0]
        mt, mm = medicines[0]
        if mt == dt or dt in {t for t, _ in headers}:
            return None
        valid_orders = set()
        try:
            for ht, hm in headers:
                for row in self.rows(ht, hm):
                    if row["order"] is not None and start <= day(row["placed"]) <= end and not re.search(
                        r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                    ):
                        valid_orders.add(str(row["order"]))
            prescription = {}
            for row in self.rows(mt, mm):
                pid = str(row["product"])
                val = words(row["prescription"])
                if val in ("1", "1 0", "true", "yes", "co", "ke don"):
                    flag = True
                elif val in ("", "0", "0 0", "false", "no", "khong", "khong ke don"):
                    flag = False
                else:
                    return None
                if pid in prescription and prescription[pid] != flag:
                    return None
                prescription[pid] = flag
            total = Decimal(0)
            for row in self.rows(dt, dm):
                # The medicine table is a subset catalog: products absent from it
                # are not prescription medicines and remain in the OTC total.
                if str(row["order"]) in valid_orders and prescription.get(str(row["product"])) is not True:
                    total += decimal(row["amount"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "nonprescription_revenue", "details": dt, "orders": [t for t, _ in headers],
                               "medicine_catalog": mt, "period": [start, end]})

    def quantity_change(self, q: str, after: dict, before: dict) -> Optional[StandardResult]:
        target = re.search(r"\b(vien|goi|chai|lon|kg|ml|m3|dia)\b", q)
        if not target:
            return None
        target_unit = target.group(1)
        details = self.candidates("placed", "status", "product_name", "sales_quantity", "sales_unit")
        conversions = self.candidates("product_name", "large_unit", "base_unit", "conversion_factor")
        if not details:
            return None
        if len(conversions) > 1:
            return None
        ct, cm = conversions[0] if conversions else (None, None)
        named = self._named_products(q)
        names = set(named.values())
        if not names:
            for table, mapping in details:
                for row in self.rows(table, mapping):
                    product_name = str(row.get("product_name") or "").strip()
                    if len(key(product_name)) >= 5 and key(product_name) in key(q):
                        names.add(product_name)
        if len({key(name) for name in names}) != 1:
            return None
        # Prefer the source's already-normalized base quantity when its catalog
        # explicitly says that this is the unit asked for (e.g. đĩa). Raw quantity
        # plus an inferred pack conversion can otherwise over/under-count.
        normalized_details = self.candidates("placed", "status", "product_name", "base_quantity")
        normalized_catalogues = [(t, m) for t, m in self.candidates("product_name", "base_unit")
                                 if not self.column(t, "placed") and not self.column(t, "status")]
        if normalized_details and len(normalized_catalogues) == 1:
            ct, cm = normalized_catalogues[0]
            units = {key(row["product_name"]): key(row["base_unit"])
                     for row in self.rows(ct, cm) if row.get("product_name") is not None}
            if len({units.get(key(name)) for name in names}) == 1 and next(iter(units.get(key(n)) for n in names)) == key(target_unit):
                normalized_total = [Decimal(0), Decimal(0)]
                try:
                    for dt, dm in normalized_details:
                        for row in self.rows(dt, dm):
                            if key(row.get("product_name")) not in {key(n) for n in names}:
                                continue
                            if re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                                continue
                            when = day(row["placed"])
                            idx = 0 if after["start"] <= when <= after["end"] else 1 if before["start"] <= when <= before["end"] else None
                            if idx is not None:
                                normalized_total[idx] += decimal(row["base_quantity"])
                    if normalized_total[1] != 0:
                        change = (normalized_total[0] - normalized_total[1]) * Decimal(100) / normalized_total[1]
                        return StandardResult({"type": "percent", "answer": round(float(change), 2)},
                                              {"tool": "quantity_change", "details": [t for t, _ in normalized_details],
                                               "catalog": ct, "product": sorted(names), "unit": target_unit,
                                               "quantities": [str(v) for v in normalized_total],
                                               "periods": [[after["start"], after["end"]], [before["start"], before["end"]]],
                                               "schema": "normalized base quantities"})
                except (ValueError, ArithmeticError, TypeError, KeyError):
                    return None
        conversion_graphs: dict[str, dict[str, dict[str, Decimal]]] = defaultdict(lambda: defaultdict(dict))
        try:
            if ct is not None:
                for row in self.rows(ct, cm):
                    pname = str(row["product_name"])
                    if key(pname) in {key(name) for name in names}:
                        large, base = key(row["large_unit"]), key(row["base_unit"])
                        factor = decimal(row["conversion_factor"])
                        if large and base and factor > 0:
                            conversion_graphs[key(pname)][large][base] = factor
                            conversion_graphs[key(pname)][base][large] = Decimal(1) / factor

            def unit_factor(product_name: str, source_unit: str, target: str) -> Optional[Decimal]:
                source, wanted = key(source_unit), key(target)
                if source == wanted:
                    return Decimal(1)
                graph = conversion_graphs.get(key(product_name), {})
                # Some exports describe a unit as e.g. "hộp 5 vỉ x 10 viên" while
                # the conversion table uses the short label "hộp". Resolve only
                # a unique catalog unit token, then traverse chained conversions.
                units = set(graph)
                def match_unit(label: str) -> Optional[str]:
                    if label in units:
                        return label
                    prefixes = [u for u in units if label.startswith(u)]
                    if prefixes:
                        longest = max(map(len, prefixes))
                        winners = {u for u in prefixes if len(u) == longest}
                        return next(iter(winners)) if len(winners) == 1 else None
                    embedded = [u for u in units if u and u in label]
                    if embedded:
                        longest = max(map(len, embedded))
                        winners = {u for u in embedded if len(u) == longest}
                        return next(iter(winners)) if len(winners) == 1 else None
                    suffix = [u for u in units if u.startswith(label)]
                    if suffix:
                        shortest = min(map(len, suffix))
                        winners = {u for u in suffix if len(u) == shortest}
                        return next(iter(winners)) if len(winners) == 1 else None
                    return None
                start_unit, target_unit = match_unit(source), match_unit(wanted)
                if start_unit is None or target_unit is None:
                    return None
                queue = [(start_unit, Decimal(1))]
                visited = {start_unit}
                while queue:
                    unit, multiplier = queue.pop(0)
                    if unit == target_unit:
                        return multiplier
                    for neighbor, edge in graph.get(unit, {}).items():
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append((neighbor, multiplier * edge))
                return None

            totals = [Decimal(0), Decimal(0)]
            detail_tables = [self.rows(dt, dm) for dt, dm in details]
            for detail_rows in detail_tables:
                for row in detail_rows:
                    pname = str(row["product_name"] or "")
                    if key(pname) not in {key(n) for n in names}:
                        continue
                    status = fold(row["status"])
                    if re.search(r"huy|cancel|tra hang|return|refund|hoan hang", status):
                        continue
                    when = day(row["placed"])
                    period_i = 0 if after["start"] <= when <= after["end"] else 1 if before["start"] <= when <= before["end"] else None
                    if period_i is None:
                        continue
                    source_unit = key(row["sales_unit"])
                    if source_unit == key(target_unit):
                        factor = Decimal(1)
                    else:
                        factor = unit_factor(pname, source_unit, target_unit)
                        if factor is None:
                            return None
                    totals[period_i] += decimal(row["sales_quantity"]) * factor
            if totals[1] == 0:
                return None
            change = (totals[0] - totals[1]) * Decimal(100) / totals[1]
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "percent", "answer": round(float(change), 2)},
                              {"tool": "quantity_change", "details": [t for t, _ in details], "conversion_table": ct,
                               "product": sorted(names), "unit": target_unit,
                               "quantities": [str(v) for v in totals],
                               "periods": [[after["start"], after["end"]], [before["start"], before["end"]]]})

    def period_revenue_change(self, first: dict, second: dict) -> Optional[StandardResult]:
        headers = self.candidates("order", "placed", "status", "revenue_total")
        if len(headers) != 1:
            return None
        table, mapping = headers[0]
        totals = [Decimal(0), Decimal(0)]
        try:
            for row in self.rows(table, mapping):
                if re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                    continue
                when, amount = day(row["placed"]), decimal(row["revenue_total"])
                for i, period in enumerate((first, second)):
                    if period["start"] <= when <= period["end"]:
                        totals[i] += amount
            if totals[1] == 0:
                return None
            answer = float((totals[0] - totals[1]) * Decimal(100) / totals[1])
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "percent", "answer": round(answer, 2)},
                              {"tool": "period_revenue_change", "table": table,
                               "periods": [[first["start"], first["end"]], [second["start"], second["end"]]],
                               "revenue": [str(v) for v in totals]})

    def revenue_increases_continuously(self, periods: list[dict]) -> Optional[StandardResult]:
        headers = self.candidates("order", "placed", "status", "revenue_total")
        totals = None
        table_names = [t for t, _ in headers]
        if headers:
            sums = [Decimal(0) for _ in periods]
            try:
                for table, mapping in headers:
                    for row in self.rows(table, mapping):
                        if re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                            continue
                        when = day(row["placed"])
                        for i, period in enumerate(periods):
                            if period["start"] <= when <= period["end"]:
                                sums[i] += decimal(row["revenue_total"])
                totals = sums
            except (ValueError, ArithmeticError, TypeError, KeyError):
                totals = None
        if totals is None:
            result = self.revenue_list_for_periods(periods)
            if result is None or len(result.answer.get("answer", [])) != len(periods):
                return None
            totals = [decimal(v) for v in result.answer["answer"]]
            table_names = ["joined order/detail revenue"]
        answer = all(totals[i] > totals[i - 1] for i in range(1, len(totals)))
        return StandardResult({"type": "boolean", "answer": answer},
                              {"tool": "revenue_increases_continuously", "tables": table_names,
                               "periods": [[p["start"], p["end"]] for p in periods],
                               "revenue": [str(v) for v in totals]})

    def shift_revenue_total(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        headers = self.candidates("order", "placed", "status", "created_at")
        details = [(t, m) for t, m in self.candidates("order", "amount", "product")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if len(headers) != 1 or len(details) != 1 or headers[0][0] == details[0][0]:
            return None
        ht, hm = headers[0]; dt, dm = details[0]
        hour_by_order = {}
        for row in self.rows(ht, hm):
            try:
                when = day(row["placed"])
                stamp = str(row["created_at"] or row["placed"])
                match = re.search(r"(?:T|\s)(\d{1,2}):\d{2}", stamp)
                if (row["order"] is not None and match and start <= when <= end and
                    not re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"]))):
                    hour_by_order[str(row["order"])] = int(match.group(1))
            except (TypeError, ValueError):
                continue
        total = Decimal(0)
        try:
            for row in self.rows(dt, dm):
                hour = hour_by_order.get(str(row["order"]))
                if hour is not None and 6 <= hour <= 13:
                    total += decimal(row["amount"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "shift_revenue_total", "headers": ht, "details": dt,
                               "shift": "morning", "period": [start, end], "revenue": str(total)})

    def shift_revenue_change(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        headers = self.candidates("order", "placed", "status", "created_at")
        details = [(t, m) for t, m in self.candidates("order", "amount", "product")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if len(headers) != 1 or len(details) != 1 or headers[0][0] == details[0][0]:
            return None
        ht, hm = headers[0]
        dt, dm = details[0]
        hour_by_order = {}
        for row in self.rows(ht, hm):
            if row["order"] is None:
                continue
            try:
                stamp, when = str(row["created_at"] or row["placed"]), day(row["placed"])
                match = re.search(r"(?:T|\s)(\d{1,2}):\d{2}", stamp)
                if match and start <= when <= end and not re.search(r"huy|cancel|tra hang|return|refund", fold(row["status"])):
                    hour_by_order[str(row["order"])] = int(match.group(1))
            except (TypeError, ValueError):
                continue
        morning, afternoon = Decimal(0), Decimal(0)
        try:
            for row in self.rows(dt, dm):
                hour = hour_by_order.get(str(row["order"]))
                if hour is not None:
                    if 6 <= hour <= 13:
                        morning += decimal(row["amount"])
                    elif 14 <= hour <= 21:
                        afternoon += decimal(row["amount"])
            if morning == 0:
                return None
            answer = float((afternoon - morning) * Decimal(100) / morning)
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "percent", "answer": round(answer, 2)},
                              {"tool": "shift_revenue_change", "headers": ht, "details": dt,
                               "morning": str(morning), "afternoon": str(afternoon), "period": [start, end]})

    def sales_channel_revenue(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        requested = []
        for pattern, label in ((r"(?:dien thoai|d+ie+n+j?\s*thoai)", "phone"),
                               (r"zalo\s*oa", "zalo oa"),
                               (r"tai quay|quay tai cua hang|offline|counter", "store")):
            match = re.search(pattern, q)
            if match:
                requested.append((match.start(), label))
        requested.sort()
        channels = list(dict.fromkeys(label for _, label in requested))
        headers = self.candidates("order", "placed", "status", "sales_channel")
        details = [(t, m) for t, m in self.candidates("order", "amount", "product")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if not channels or len(headers) != 1 or len(details) != 1 or headers[0][0] == details[0][0]:
            return None
        ht, hm = headers[0]; dt, dm = details[0]
        by_order, available = {}, set()
        def channel_name(value: Any) -> Optional[str]:
            raw = fold(value)
            if "dien thoai" in raw or "phone" in raw or "telephone" in raw:
                return "phone"
            if "zalo" in raw and "oa" in raw:
                return "zalo oa"
            if ("quay" in raw or "offline" in raw or "counter" in raw or "tai cua hang" in raw
                    or "truc tiep" in raw or "walkin" in raw or "in store" in raw or raw == "store"):
                return "store"
            return None
        for row in self.rows(ht, hm):
            if row["order"] is None:
                continue
            canonical = channel_name(row["sales_channel"])
            if canonical:
                available.add(canonical)
            oid = str(row["order"])
            if oid in by_order and by_order[oid] != row:
                return None
            by_order[oid] = row
        if any(channel not in available for channel in channels):
            return None
        order_channel = {}
        for oid, row in by_order.items():
            try:
                when = day(row["placed"])
            except (TypeError, ValueError):
                continue
            if start <= when <= end and not re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                order_channel[oid] = channel_name(row["sales_channel"])
        totals = defaultdict(Decimal)
        shop_total = Decimal(0)
        try:
            for row in self.rows(dt, dm):
                channel = order_channel.get(str(row["order"]))
                if str(row["order"]) not in order_channel:
                    continue
                amount = decimal(row["amount"])
                shop_total += amount
                if channel in channels:
                    totals[channel] += amount
        except (ValueError, ArithmeticError, TypeError):
            return None
        if re.search(r"%|phan tram|ti trong|ty trong|chiem|bao nhieu phan tram", q):
            if shop_total <= 0:
                return None
            values = [round(float(totals[channel] * 100 / shop_total), 2) for channel in channels]
            answer = {"type": "list", "answer": values} if len(values) > 1 else {"type": "percent", "answer": values[0]}
        else:
            values = [currency(totals[channel]) for channel in channels]
            answer = {"type": "list", "answer": values} if len(values) > 1 else {"type": "number", "answer": values[0]}
        return StandardResult(answer, {"tool": "sales_channel_revenue", "headers": ht, "details": dt,
                                       "channels": channels, "period": [start, end],
                                       "channel_revenue": {channel: str(totals[channel]) for channel in channels},
                                       "shop_revenue": str(shop_total)})

    def payment_method_revenue(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Revenue by payment method, using order headers to select orders and detail rows to sum sales."""
        requested = []
        patterns = [
            (r"\bcod\b", "cod"), (r"tien mat|\btm\b|\bcash\b", "cash"),
            (r"chuyen khoan|\btransfer\b", "transfer"), (r"vi dien tu|\bewallet\b", "ewallet"),
        ]
        for pattern, canonical in patterns:
            for match in re.finditer(pattern, q):
                requested.append((match.start(), canonical))
        requested = sorted(requested)
        # A mention in a negation or an unrelated description is not a payment filter.
        methods = list(dict.fromkeys(canonical for _, canonical in requested))
        if not methods or not re.search(r"tra bang|don.*(?:cod|tien mat|\btm\b|cash|chuyen khoan|vi dien tu)", q):
            return None
        orders = self.candidates("order", "placed", "status", "method")
        details = [pair for pair in self.candidates("order", "amount", "product")
                   if not self.column(pair[0], "placed") and not self.column(pair[0], "status")]
        if len(orders) != 1 or len(details) != 1 or orders[0][0] == details[0][0]:
            return None
        order_table, om = orders[0]
        detail_table, dm = details[0]
        method_values = {"cod": "cod", "cash": "cash", "tienmat": "cash",
                         "transfer": "transfer", "chuyenkhoan": "transfer",
                         "ewallet": "ewallet", "vidientu": "ewallet"}
        by_order = {}
        available_methods = set()
        for row in self.rows(order_table, om):
            if row["order"] is None:
                continue
            observed = method_values.get(key(row["method"]))
            if observed:
                available_methods.add(observed)
            oid = str(row["order"])
            if oid in by_order and by_order[oid] != row:
                return None
            by_order[oid] = row
        order_method = {}
        for oid, row in by_order.items():
            try:
                placed = day(row["placed"])
            except (TypeError, ValueError):
                continue
            if not (start <= placed <= end) or re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                continue
            value = key(row["method"])
            canonical = method_values.get(value)
            if canonical:
                order_method[oid] = canonical
        if any(method not in available_methods for method in methods):
            return None
        amounts = defaultdict(Decimal)
        try:
            for row in self.rows(detail_table, dm):
                oid = str(row["order"])
                canonical = order_method.get(oid)
                if canonical in methods:
                    amounts[canonical] += decimal(row["amount"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        values = [currency(amounts[m]) for m in methods]
        if len(values) == 1:
            answer = {"type": "number", "answer": values[0]}
        else:
            answer = {"type": "list", "answer": values}
        return StandardResult(answer, {"tool": "payment_method_revenue", "orders": order_table,
                                       "details": detail_table, "methods": methods,
                                       "period": [start, end]})

    def base_unit_quantity(self, q: str, unit: str, start: str, end: str) -> Optional[StandardResult]:
        """Sum normalized quantities for products whose catalog base unit matches the requested unit."""
        unit = key(unit)
        direct_tables = self.candidates("placed", "status", "product_name", "sales_quantity", "sales_unit")
        direct_names = set()
        for table, mapping in direct_tables:
            for row in self.rows(table, mapping):
                name = str(row.get("product_name") or "").strip()
                normalized = key(name)
                if len(normalized) >= 5 and normalized in key(q):
                    direct_names.add(normalized)
        if len(direct_names) == 1:
            product_name = next(iter(direct_names))
            direct_total, direct_seen, incompatible = Decimal(0), False, False
            try:
                for table, mapping in direct_tables:
                    for row in self.rows(table, mapping):
                        if key(row.get("product_name")) != product_name:
                            continue
                        when = day(row["placed"])
                        if not start <= when <= end or re.search(
                            r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                        ):
                            continue
                        direct_seen = True
                        if key(row.get("sales_unit")) != unit:
                            incompatible = True
                            continue
                        direct_total += decimal(row["sales_quantity"])
            except (ValueError, ArithmeticError, TypeError, KeyError):
                return None
            if direct_seen and not incompatible:
                return StandardResult({"type": "number", "answer": currency(direct_total)},
                                      {"tool": "base_unit_quantity", "details": [t for t, _ in direct_tables],
                                       "product": product_name, "unit": unit, "period": [start, end],
                                       "schema": "direct source unit confirmed by matching sale lines"})
        named_catalogues = [(t, m) for t, m in self.candidates("product", "product_name", "base_unit")
                            if not self.column(t, "order") and not self.column(t, "stock")]
        flat_named = self.candidates("placed", "status", "product_name", "base_quantity")
        if len(named_catalogues) == 1 and flat_named:
            ct, cm = named_catalogues[0]
            unit_by_name = {}
            for row in self.rows(ct, cm):
                product_name = key(row["product_name"])
                product_unit = key(row["base_unit"])
                if product_name in unit_by_name and unit_by_name[product_name] != product_unit:
                    return None
                unit_by_name[product_name] = product_unit
            total = Decimal(0)
            try:
                for dt, dm in flat_named:
                    for row in self.rows(dt, dm):
                        if (start <= day(row["placed"]) <= end
                                and unit_by_name.get(key(row["product_name"])) == unit
                                and not re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"]))):
                            total += decimal(row["base_quantity"])
            except (ValueError, ArithmeticError, TypeError, KeyError):
                return None
            return StandardResult({"type": "number", "answer": currency(total)},
                                  {"tool": "base_unit_quantity", "catalog": ct,
                                   "details": [t for t, _ in flat_named], "unit": unit,
                                   "period": [start, end], "schema": "flat named monthly sales"})
        catalog = [(t, m) for t, m in self.candidates("product", "base_unit")
                   if not self.column(t, "order") and not self.column(t, "stock")]
        details = [(t, m) for t, m in self.candidates("order", "product", "base_quantity")
                   if not self.column(t, "status")]
        orders = self.candidates("order", "placed", "status")
        if len(catalog) != 1 or len(details) != 1 or len(orders) != 1:
            return None
        ct, cm = catalog[0]
        dt, dm = details[0]
        ot, om = orders[0]
        if len({ct, dt, ot}) != 3:
            return None
        unit_by_product = {}
        for row in self.rows(ct, cm):
            pid = str(row["product"])
            value = key(row["base_unit"])
            if pid in unit_by_product and unit_by_product[pid] != value:
                return None
            unit_by_product[pid] = value
        named_products = self._named_products(q)
        valid_orders = set()
        for row in self.rows(ot, om):
            if row["order"] is None:
                continue
            try:
                placed = day(row["placed"])
            except (TypeError, ValueError):
                continue
            if start <= placed <= end and not re.search(
                r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
            ):
                valid_orders.add(str(row["order"]))
        total = Decimal(0)
        try:
            for row in self.rows(dt, dm):
                pid = str(row["product"])
                if (str(row["order"]) in valid_orders and unit_by_product.get(pid) == unit
                        and (not named_products or pid in named_products)):
                    total += decimal(row["base_quantity"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "base_unit_quantity", "catalog": ct, "details": dt,
                               "orders": ot, "unit": unit, "period": [start, end]})

    def _named_products(self, q: str) -> dict[str, str]:
        """Map an exact product mention in the question to its catalog code and source spelling."""
        matches: dict[str, set[str]] = defaultdict(set)
        for table, mapping in self.candidates("product", "product_name"):
            for row in self.rows(table, mapping):
                code, name = row.get("product"), row.get("product_name")
                if code is None or name is None:
                    continue
                normalized = key(name)
                if len(normalized) >= 4 and normalized in key(q):
                    matches[str(code).strip()].add(str(name).strip())
        # Duplicate catalog rows are harmless only when they agree on the display name.
        return {code: next(iter(names)) for code, names in matches.items() if len(names) == 1}

    def _named_product(self, q: str) -> Optional[tuple[str, str]]:
        matches = self._named_products(q)
        if not matches:
            return None
        best_len = max(len(key(name)) for name in matches.values())
        best = [(code, name) for code, name in matches.items() if len(key(name)) == best_len]
        if len(best) != 1:
            return None
        return best[0]

    def purchase_average_price(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Quantity weighted average import price for an item and its explicitly requested purchase unit."""
        item = self._named_product(q)
        if item is None:
            return None
        code, name = item
        details = self.candidates("purchase_order", "product", "purchase_quantity", "purchase_price", "purchase_unit")
        headers = self.candidates("purchase_order", "purchase_date")
        if len(details) != 1 or len(headers) != 1:
            return None
        detail_table, dm = details[0]
        header_table, hm = headers[0]
        if detail_table == header_table:
            return None
        requested_unit = None
        for row in self.rows(detail_table, dm):
            unit = row.get("purchase_unit")
            if unit is None:
                continue
            unit_key = key(unit)
            if re.search(r"\b(?:mot|1)\s+" + re.escape(unit_key) + r"\b", words(q)):
                requested_unit = str(unit)
                break
        if requested_unit is None:
            units = {str(row["purchase_unit"]).strip() for row in self.rows(detail_table, dm)
                     if row.get("purchase_unit") is not None
                     and key(row["product"]) in (key(code), key(name))}
            if len(units) == 1:
                requested_unit = next(iter(units))
        if requested_unit is None:
            return None

        valid_receipts = {}
        status_col = self.column(header_table, "status")
        header_map = dict(hm)
        if status_col:
            header_map["status"] = status_col
        for row in self.rows(header_table, header_map):
            if row.get("purchase_order") is None:
                continue
            try:
                receipt_date = day(row["purchase_date"])
            except (TypeError, ValueError):
                continue
            if not (start <= receipt_date <= end):
                continue
            if row.get("status") is not None and re.search(r"huy|cancel|void", fold(row["status"])):
                continue
            valid_receipts[str(row["purchase_order"]).strip()] = True
        quantity, value = Decimal(0), Decimal(0)
        try:
            for row in self.rows(detail_table, dm):
                if (str(row.get("purchase_order") or "").strip() not in valid_receipts
                        or key(row.get("product")) not in (key(code), key(name))
                        or key(row.get("purchase_unit")) != key(requested_unit)):
                    continue
                qty = decimal(row["purchase_quantity"])
                quantity += qty
                value += qty * decimal(row["purchase_price"])
        except (ValueError, ArithmeticError, TypeError):
            return None
        if quantity <= 0:
            return None
        answer = currency(value / quantity)
        return StandardResult({"type": "number", "answer": answer},
                              {"tool": "purchase_average_price", "product": name, "unit": requested_unit,
                               "details": detail_table, "headers": header_table, "period": [start, end],
                               "quantity": str(quantity)})

    def top_purchase_supplier(self, start: str, end: str) -> Optional[StandardResult]:
        """Return the named supplier with the largest total value of purchase receipts."""
        receipts = self.candidates("purchase_date", "supplier", "purchase_total")
        catalogues = self.candidates("supplier", "supplier_name")
        if len(receipts) != 1 or len(catalogues) != 1 or receipts[0][0] == catalogues[0][0]:
            return None
        rt, rm = receipts[0]
        st, sm = catalogues[0]
        try:
            names = {}
            for row in self.rows(st, sm):
                sid, name = str(row["supplier"]), str(row["supplier_name"]).strip()
                if sid in names and names[sid] != name:
                    return None
                names[sid] = name
            totals = defaultdict(Decimal)
            for row in self.rows(rt, rm):
                if start <= day(row["purchase_date"]) <= end:
                    sid = str(row["supplier"])
                    if sid in names:
                        totals[sid] += decimal(row["purchase_total"])
            if not totals:
                return None
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        winner = min(totals, key=lambda sid: (-totals[sid], sid))
        return StandardResult({"type": "string", "answer": names[winner]},
                              {"tool": "top_purchase_supplier", "receipts": rt,
                               "supplier_catalog": st, "supplier_id": winner,
                               "purchase_total": str(totals[winner]), "period": [start, end]})

    def customer_group_revenue_or_share(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Revenue or share contributed by customers in one catalog group.

        Orders without a customer remain in the denominator; only the numerator is
        restricted to the requested group.
        """
        catalogs = [(t, m) for t, m in self.candidates("customer", "customer_group")
                    if not self.column(t, "order") and not self.column(t, "placed")]
        headers = [(t, m) for t, m in self.candidates("order", "placed", "status", "customer")
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        details = [(t, m) for t, m in self.candidates("order", "amount", "product")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if len(catalogs) != 1 or len(headers) != 1 or len(details) != 1:
            return None
        ct, cm = catalogs[0]
        ht, hm = headers[0]
        dt, dm = details[0]
        if len({ct, ht, dt}) != 3:
            return None
        group_rows = self.rows(ct, cm)
        mentions = [(str(row["customer_group"]).strip(), key(row["customer_group"]))
                    for row in group_rows if row.get("customer_group") is not None
                    and key(row["customer_group"]) and key(row["customer_group"]) in key(q)]
        groups = {g for g, _ in mentions}
        if len(groups) != 1:
            return None
        target = next(iter(groups))
        group_by_customer: dict[str, set[str]] = defaultdict(set)
        for row in group_rows:
            if row.get("customer") is not None and row.get("customer_group") is not None:
                group_by_customer[str(row["customer"]).strip()].add(str(row["customer_group"]).strip())
        if any(len(values) != 1 for values in group_by_customer.values()):
            return None
        sales_orders = {}
        for row in self.rows(ht, hm):
            if row.get("order") is None:
                continue
            oid = str(row["order"]).strip()
            if oid in sales_orders and sales_orders[oid] != row:
                return None
            try:
                placed = day(row["placed"])
            except (TypeError, ValueError):
                continue
            if start <= placed <= end and not re.search(
                r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
            ):
                customer = str(row.get("customer") or "").strip()
                sales_orders[oid] = group_by_customer.get(customer, set()) == {target}
        denominator, numerator = Decimal(0), Decimal(0)
        try:
            for row in self.rows(dt, dm):
                is_group = sales_orders.get(str(row["order"]).strip())
                if is_group is None and str(row["order"]).strip() not in sales_orders:
                    continue
                amount = decimal(row["amount"])
                denominator += amount
                if is_group:
                    numerator += amount
        except (ValueError, ArithmeticError, TypeError):
            return None
        if denominator <= 0:
            return None
        if re.search(r"%|phan tram|ti le|ty le|dong gop|chiem", q):
            percent = (numerator * Decimal(100) / denominator).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            answer = {"type": "percent", "answer": float(percent)}
        else:
            answer = {"type": "number", "answer": currency(numerator)}
        return StandardResult(answer, {"tool": "customer_group_revenue_or_share", "group": target, "orders": ht,
                                       "details": dt, "customer_catalog": ct, "period": [start, end],
                                       "numerator": str(numerator), "denominator": str(denominator)})

    def _conversion_factor(self, product: str, unit: str) -> Optional[Decimal]:
        candidates = self.candidates("product", "large_unit", "conversion_factor")
        found = set()
        for table, mapping in candidates:
            product_col = mapping["product"]
            for row in self.rows(table, mapping):
                if key(row["product"]) == key(product) and key(row["large_unit"]) == key(unit):
                    try:
                        found.add(decimal(row["conversion_factor"]))
                    except (ValueError, ArithmeticError, TypeError):
                        return None
        return next(iter(found)) if len(found) == 1 else None

    def _base_unit_for_product(self, product: str) -> Optional[str]:
        candidates = self.candidates("product", "base_unit")
        catalogues = [(table, mapping) for table, mapping in candidates
                      if self.column(table, "product_name")]
        if catalogues:
            candidates = catalogues
        found = {str(row["base_unit"]).strip() for table, mapping in candidates
                 for row in self.rows(table, mapping)
                 if row.get("product") is not None and key(row["product"]) == key(product)
                 and row.get("base_unit") is not None}
        return next(iter(found)) if len(found) == 1 else None

    def purchase_minus_sales(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Compare imported and sold quantities in one requested base unit, applying product-specific factors."""
        item = self._named_product(q)
        if item is None:
            return None
        code, name = item
        unit_match = re.search(r"(?:bao nhieu|bnhiu|tong)\s+([a-z0-9]+)\b", q)
        if not unit_match:
            return None
        target_unit = unit_match.group(1)
        base_unit = self._base_unit_for_product(code)
        if not base_unit:
            return None
        target_factor = Decimal(1) if key(base_unit) == key(target_unit) else self._conversion_factor(code, target_unit)
        if target_factor is None or target_factor <= 0:
            return None
        purchases = self.candidates("product_name", "purchase_date", "purchase_quantity", "purchase_unit")
        sales = self.candidates("order", "product", "base_quantity")
        headers = self.candidates("order", "placed", "status")
        if len(sales) != 1 or len(headers) != 1:
            return None
        st, sm = sales[0]
        ht, hm = headers[0]
        purchase_rows: list[tuple[str, Any, str, str]] = []
        purchase_source_tables: set[str] = set()
        if len(purchases) == 1:
            pt, pm = purchases[0]
            purchase_source_tables.add(pt)
            purchase_rows = [(str(row["product_name"]), row["purchase_quantity"],
                              str(row["purchase_unit"]), day(row["purchase_date"]))
                             for row in self.rows(pt, pm)]
        elif not purchases:
            # POS exports commonly store the purchase date on the receipt header,
            # while line rows contain only SKU, quantity, and unit.
            purchase_details = self.candidates("purchase_order", "product", "purchase_quantity", "purchase_unit")
            purchase_headers = self.candidates("purchase_order", "purchase_date")
            product_catalogues = self.candidates("product", "product_name")
            if len(purchase_details) != 1 or len(purchase_headers) != 1 or len(product_catalogues) != 1:
                return None
            pt, pm = purchase_details[0]
            pht, phm = purchase_headers[0]
            pct, pcm = product_catalogues[0]
            purchase_source_tables.update((pt, pht, pct))
            if len(purchase_source_tables | {st, ht}) != 5:
                return None
            receipt_dates = {str(row["purchase_order"]): day(row["purchase_date"])
                             for row in self.rows(pht, phm) if row.get("purchase_order") is not None}
            names_by_code = {str(row["product"]): str(row["product_name"])
                             for row in self.rows(pct, pcm) if row.get("product") is not None}
            purchase_rows = [(names_by_code.get(str(row["product"]), ""), row["purchase_quantity"],
                              str(row["purchase_unit"]), receipt_dates.get(str(row["purchase_order"]), ""))
                             for row in self.rows(pt, pm)]
        else:
            return None
        if purchase_source_tables & {st, ht}:
            return None
        purchased = Decimal(0)
        try:
            for product_name, quantity, purchase_unit, imported_on in purchase_rows:
                if key(product_name) != key(name):
                    continue
                if not imported_on:
                    continue
                if not (start <= imported_on <= end):
                    continue
                source_unit = purchase_unit.strip()
                factor = Decimal(1) if key(source_unit) == key(base_unit) else self._conversion_factor(code, source_unit)
                if factor is None:
                    return None
                purchased += decimal(quantity) * factor
            valid_orders = set()
            for row in self.rows(ht, hm):
                if row.get("order") is None:
                    continue
                try:
                    sold_on = day(row["placed"])
                except (TypeError, ValueError):
                    continue
                if start <= sold_on <= end and not re.search(
                    r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                ):
                    valid_orders.add(str(row["order"]).strip())
            sold = sum((decimal(row["base_quantity"]) for row in self.rows(st, sm)
                        if str(row["order"]).strip() in valid_orders
                        and key(row["product"]) in (key(code), key(name))), Decimal(0))
        except (ValueError, ArithmeticError, TypeError):
            return None
        return StandardResult({"type": "number", "answer": currency((purchased - sold) / target_factor)},
                              {"tool": "purchase_minus_sales", "product": name, "unit": target_unit,
                               "purchased_base_units": str(purchased), "sold_base_units": str(sold),
                               "base_unit": base_unit, "target_unit_factor": str(target_factor),
                               "period": [start, end]})

    def stock_unit_split(self, q: str, end: str, as_of: str) -> Optional[StandardResult]:
        """Split a current base-unit stock snapshot into full large units and remainder."""
        if end != as_of:
            return None  # current stock snapshots cannot answer a historical day
        # Product names may be stored only as a label, without a SKU in the conversion catalog.
        product_names = set()
        for table, mapping in self.candidates("product_name"):
            for row in self.rows(table, mapping):
                value = row.get("product_name")
                if value is not None and len(key(value)) >= 4 and key(value) in key(q):
                    product_names.add(str(value).strip())
        if not product_names:
            return None
        longest = max(len(key(value)) for value in product_names)
        product_names = {value for value in product_names if len(key(value)) == longest}
        if len(product_names) != 1:
            return None
        product_name = next(iter(product_names))
        stock_candidates = self.candidates("product_name", "stock")
        base_units = set()
        if len(stock_candidates) == 1:
            stock_table, stock_mapping = stock_candidates[0]
            stock_unit_col = self.column(stock_table, "base_unit")
            if stock_unit_col:
                stock_mapping = {**stock_mapping, "base_unit": stock_unit_col}
            stock_rows = [row for row in self.rows(stock_table, stock_mapping)
                          if row.get("product_name") is not None and key(row["product_name"]) == key(product_name)]
            stock_values = {decimal(row["stock"]) for row in stock_rows}
            base_units = {key(row.get("base_unit")) for row in stock_rows if row.get("base_unit") is not None}
        elif not stock_candidates:
            stock_values = self._lot_stock_values(product_name, as_of)
            if stock_values is None:
                return StandardResult({"type": "unanswerable"},
                                      {"tool": "stock_unit_split", "product": product_name,
                                       "reason": "no stock snapshot or lot inventory ledger exists"})
        else:
            return None
        conversion_candidates = self.candidates("product_name", "large_unit", "base_unit", "conversion_factor")
        conversion_by_code = False
        if not conversion_candidates:
            conversion_candidates = self.candidates("product", "large_unit", "conversion_factor")
            conversion_by_code = True
        if len(conversion_candidates) != 1:
            return None
        conversion_table, conversion_mapping = conversion_candidates[0]
        code = None
        if conversion_by_code:
            catalogues = self.candidates("product", "product_name")
            matches = {str(row["product"]) for table, mapping in catalogues for row in self.rows(table, mapping)
                       if key(row["product_name"]) == key(product_name)}
            if len(matches) != 1:
                return None
            code = next(iter(matches))
        conversion_rows = [row for row in self.rows(conversion_table, conversion_mapping)
                           if (key(row.get("product_name")) == key(product_name) if "product_name" in row
                               else str(row.get("product")) == code)]
        factors = []
        for row in conversion_rows:
            source_unit = str(row["large_unit"]).strip()
            base_unit = str(row.get("base_unit") or next(iter(base_units), "")).strip()
            if base_unit:
                factors.append((source_unit, base_unit, decimal(row["conversion_factor"])))
        if len(stock_values) != 1 or not factors:
            return None
        question_key = key(q)
        large_request = re.search(r"\b(?:may|bao nhieu)\s+([a-z0-9]+)\s+chan\b", q)
        remainder_request = re.search(r"\b(?:may|bao nhieu)\s+([a-z0-9]+)\s+le\b", q)
        if large_request and remainder_request:
            wanted_large, wanted_base = key(large_request.group(1)), key(remainder_request.group(1))
            def unit_label_matches(source: str, wanted: str) -> bool:
                source = key(source)
                return source == wanted or source.startswith(wanted) or wanted.startswith(source)
            factors = [item for item in factors if unit_label_matches(item[0], wanted_large)
                       and unit_label_matches(item[1], wanted_base)]
        else:
            factors = [item for item in factors if key(item[0]) in question_key and key(item[1]) in question_key]
        if len(factors) != 1:
            return None
        large_unit, base_unit, factor = factors[0]
        if factor <= 0:
            return None
        stock = next(iter(stock_values))
        full = int(stock // factor)
        remainder = currency(stock % factor)
        return StandardResult({"type": "list", "answer": [full, remainder]},
                              {"tool": "stock_unit_split", "product": product_name,
                               "stock_base_units": str(stock), "large_unit": large_unit,
                               "base_unit": base_unit, "factor": str(factor), "snapshot_date": end})

    def _lot_stock_values(self, product_name: str, cutoff: str) -> Optional[set[Decimal]]:
        lots = [(t, m) for t, m in self.candidates("lot_id", "product", "lot_stock_quantity")
                if "lo" in key(t)]
        movements = [(t, m) for t, m in self.candidates("order", "lot_id", "sold_from_lot", "returned_from_lot")
                     if "lo" in key(t) and not self.column(t, "placed")]
        headers = self.candidates("order", "placed", "status")
        catalogues = self.candidates("product", "product_name")
        if len(lots) != 1 or len(movements) != 1 or len(headers) != 1 or len(catalogues) != 1:
            return None
        lt, lm = lots[0]; mt, mm = movements[0]; ht, hm = headers[0]; ct, cm = catalogues[0]
        if len({lt, mt, ht, ct}) != 4:
            return None
        try:
            ids = {str(row["product"]) for row in self.rows(ct, cm)
                   if key(row["product_name"]) == key(product_name)}
            if len(ids) != 1:
                return None
            on_lot = {str(row["lot_id"]): decimal(row["lot_stock_quantity"])
                      for row in self.rows(lt, lm) if str(row["product"]) in ids}
            valid = {str(row["order"]) for row in self.rows(ht, hm)
                     if row["order"] is not None and day(row["placed"]) <= cutoff
                     and not re.search(r"huy|cancel", fold(row["status"]))}
            sold, returned = defaultdict(Decimal), defaultdict(Decimal)
            for row in self.rows(mt, mm):
                lid = str(row["lot_id"])
                if str(row["order"]) in valid and lid in on_lot:
                    sold[lid] += decimal(row["sold_from_lot"])
                    returned[lid] += decimal(row["returned_from_lot"])
            remaining = sum((qty - sold[lid] + returned[lid] for lid, qty in on_lot.items()), Decimal(0))
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        return {remaining}

    def unsold_items(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Count/list previously sold products with no valid sale in the requested interval.

        Monthly exports may place each month in a separate table; treat those sheets as
        one sales ledger while preserving the requested date window.
        """
        candidates = self.candidates("placed", "product_name", "status")
        if not candidates:
            return None
        mappings = []
        for table, mapping in candidates:
            created_at = self.column(table, "created_at")
            if created_at:
                mapping = {**mapping, "created_at": created_at}
            qty_col = self.column(table, "base_quantity")
            if qty_col:
                mapping = {**mapping, "base_quantity": qty_col}
            mappings.append((table, mapping))
        rows = [row for table, mapping in mappings for row in self.rows(table, mapping)]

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
        return StandardResult(answer, {"tool": "unsold_items", "tables": [table for table, _ in mappings],
                                       "columns": [mapping for _, mapping in mappings], "start": start, "end": end,
                                       "previous_skus": len(previous), "sold_in_period": len(in_period),
                                       "unsold_skus": len(unsold)})

    def products_in_min_orders(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        """Count distinct products appearing in at least N distinct valid orders."""
        match = re.search(r"it[s]? nhat\s+(\d+)\s+don|(?:^|\s)(\d+)\s+don khac nhau tro len", q)
        if not match:
            return None
        minimum = int(match[1] or match[2])
        flat = (self.candidates("order", "placed", "status", "product")
                or self.candidates("order", "placed", "status", "product_name"))
        details = [(t, m) for t, m in self.candidates("order", "product")
                   if not self.column(t, "placed") and not self.column(t, "status")]
        if not flat and len(details) != 1:
            return None
        headers = self.candidates("order", "placed", "status")
        headers = [(t, m) for t, m in headers
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        if not flat and not headers:
            return None
        counts: dict[str, set[str]] = defaultdict(set)
        service_ids = set()
        for table, mapping in self.candidates("product", "product_name"):
            service_ids.update(str(row["product"]) for row in self.rows(table, mapping)
                               if re.search(r"phi phuc vu", fold(row["product_name"])))
        try:
            if flat:
                for table, mapping in flat:
                    product_col = self.column(table, "product")
                    if product_col:
                        mapping = {**mapping, "product": product_col}
                    for row in self.rows(table, mapping):
                        if row["order"] is None or not start <= day(row["placed"]) <= end:
                            continue
                        if re.search(r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])):
                            continue
                        if re.search(r"phi phuc vu", fold(row.get("product_name"))):
                            continue
                        identity = str(row.get("product") or key(row.get("product_name")))
                        if identity and identity not in service_ids:
                            counts[identity].add(str(row["order"]))
            else:
                dt, dm = details[0]
                valid_orders = set()
                for table, mapping in headers:
                    for row in self.rows(table, mapping):
                        if row["order"] is not None and start <= day(row["placed"]) <= end and not re.search(
                            r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
                        ):
                            valid_orders.add(str(row["order"]))
                for row in self.rows(dt, dm):
                    oid = str(row["order"])
                    if oid in valid_orders and row.get("product") is not None and str(row["product"]) not in service_ids:
                        counts[str(row["product"])].add(oid)
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        count = sum(1 for orders in counts.values() if len(orders) >= minimum)
        return StandardResult({"type": "number", "answer": count},
                              {"tool": "products_in_min_orders", "minimum_distinct_orders": minimum,
                               "products_meeting_threshold": count, "period": [start, end],
                               "tables": [t for t, _ in flat] if flat else [details[0][0]]})

    def customer_order_frequency(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        match = re.search(r"(?:tu|it nhat)\s+(\d+)\s+don", q)
        if not match:
            return None
        candidates = (self.candidates("order", "placed", "status", "customer")
                      or self.candidates("order", "placed", "status", "customer_name"))
        headers = [(t, m) for t, m in candidates
                   if not self.column(t, "product") and not self.column(t, "product_name")]
        candidates = headers or candidates
        if len(candidates) != 1:
            return None
        table, mapping = candidates[0]
        role = "customer" if "customer" in mapping else "customer_name"
        orders = defaultdict(set)
        for row in self.rows(table, mapping):
            if row["order"] is None or _walkin(row[role]):
                continue
            if start <= day(row["placed"]) <= end and not re.search(
                r"huy|cancel|tra hang|return|refund|hoan hang", fold(row["status"])
            ):
                identity = str(row[role]).strip() if role == "customer" else words(row[role])
                orders[identity].add(str(row["order"]))
        if not orders:
            return None
        count = sum(len(ids) >= int(match[1]) for ids in orders.values())
        return StandardResult({"type": "percent", "answer": round(count * 100 / len(orders), 2)},
                              {"tool": "customer_order_frequency", "table": table, "minimum": int(match[1]),
                               "customers": len(orders), "qualifying_customers": count, "period": [start, end]})

    def order_count(self, q: str, start: str, end: str) -> Optional[StandardResult]:
        # Only an unqualified count; named products, customers, ranges and channels use the planner.
        tail = re.sub(r"\b(?:quy\s*[1-4]|thang\s*\d{1,2})(?:\s*(?:nam|/|-)\s*\d{4})?", " ", q)
        tail = re.sub(r"\b(?:nam\s*\d{4}|hom nay|hom qua|bua qua|thang nay|thang truoc|quy nay|quy truoc)\b", " ", tail)
        tail = re.sub(r"\b(?:cua hang|shop|ban duoc|ban ra|phat sinh|e|a|cho hoi|giup|toi|minh)\b", " ", tail)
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
        order_headers = [(t, m) for t, m in headers
                         if not self.column(t, "product") and not self.column(t, "product_name")]
        if order_headers:
            headers = order_headers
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
            if start <= when <= end and when > bought and amount > 0 and re.search(
                r"ghi no|cong no|ban no|ban chiu|mua chiu|credit|tra sau|debt|chua thanh toan",
                fold(eligible[oid]["method"])
            ):
                repayment += amount
        base_evidence = {"tool": "debt_ledger", "orders": table, "payments": pay_table,
                         "order_columns": mapping, "payment_columns": pay_mapping, "start": start, "end": end}
        if customer_catalog:
            base_evidence["customer_catalog"] = customer_catalog
        flow = bool(re.search(r"no them|tra (?:bot )?no|thu no|mua chiu", q))
        if flow:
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
            answer = ({"type": "number", "answer": values[0]} if len(values) == 1
                      else {"type": "list", "answer": values})
            return StandardResult(answer, {**base_evidence, "definition": "positive balance per order, age from purchase date"})
        ranking = re.search(r"\b(?:top\s*)?(\d+)\s+khach(?:\s+hang)?\b", q)
        if ranking and "nhat" in q and re.search(r"so tien|so no|bao nhieu|moi nguoi|tung nguoi|kem|\bbang\b", q):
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

    def lot_inventory_cost(self, expiry_start: str, expiry_end: str, as_of: str) -> Optional[StandardResult]:
        """Value remaining inventory by lot, after net sales and returns allocated to each lot."""
        lots = [(t, m) for t, m in self.candidates("lot_id", "product", "expiry", "lot_stock_quantity", "lot_purchase_cost")
                if "lo" in key(t)]
        sales = [(t, m) for t, m in self.candidates("order", "lot_id", "sold_from_lot", "returned_from_lot")
                 if "lo" in key(t) and not self.column(t, "placed")]
        headers = self.candidates("order", "placed", "status")
        if len(lots) != 1 or len(sales) != 1 or len(headers) != 1:
            return None
        lt, lm = lots[0]
        st, sm = sales[0]
        ht, hm = headers[0]
        if len({lt, st, ht}) != 3:
            return None
        cutoff = as_of
        if not cutoff:
            span = re.search(r"du lieu co den het\s+(\d{1,2})/(\d{1,2})/(\d{4})", fold(self.db.readme_text))
            if span:
                cutoff = f"{int(span[3]):04d}-{int(span[2]):02d}-{int(span[1]):02d}"
        if not cutoff:
            return None
        try:
            valid_order_dates = {}
            for row in self.rows(ht, hm):
                if row["order"] is None:
                    continue
                when = day(row["placed"])
                if when <= cutoff and not re.search(r"huy|cancel", fold(row["status"])):
                    valid_order_dates[str(row["order"])] = when
            sold, returned = defaultdict(Decimal), defaultdict(Decimal)
            for row in self.rows(st, sm):
                oid, lid = str(row["order"]), str(row["lot_id"])
                if oid in valid_order_dates:
                    sold[lid] += decimal(row["sold_from_lot"])
                    returned[lid] += decimal(row["returned_from_lot"])
            total = Decimal(0)
            included = 0
            for row in self.rows(lt, lm):
                exp = day(row["expiry"])
                if not expiry_start <= exp <= expiry_end:
                    continue
                lid = str(row["lot_id"])
                remain = decimal(row["lot_stock_quantity"]) - sold[lid] + returned[lid]
                if remain > 0:
                    total += remain * decimal(row["lot_purchase_cost"])
                    included += 1
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        return StandardResult({"type": "number", "answer": currency(total)},
                              {"tool": "lot_inventory_cost", "lot_table": lt, "sales_by_lot": st,
                               "orders": ht, "cutoff": cutoff, "expiry_range": [expiry_start, expiry_end],
                               "lots_with_remaining_stock": included})

    def expiring_stock_items(self, expiry_start: str, expiry_end: str, as_of: str) -> Optional[StandardResult]:
        """List distinct products with positive lot stock and expiry inside an inclusive window."""
        lots = [(t, m) for t, m in self.candidates("lot_id", "product", "expiry", "lot_stock_quantity")
                if "lo" in key(t)]
        sales = [(t, m) for t, m in self.candidates("order", "lot_id", "sold_from_lot", "returned_from_lot")
                 if "lo" in key(t) and not self.column(t, "placed")]
        orders = [(t, m) for t, m in self.candidates("order", "placed", "status")
                  if not self.column(t, "product") and not self.column(t, "product_name")]
        purchases = self.candidates("purchase_order", "purchase_date")
        products = self.candidates("product", "product_name")
        if len(lots) != 1 or len(sales) != 1 or len(orders) != 1 or len(purchases) != 1 or len(products) != 1:
            return None
        lt, lm = lots[0]; st, sm = sales[0]; ot, om = orders[0]; pt, pm = purchases[0]; ct, cm = products[0]
        lot_purchase_col = self.column(lt, "purchase_order")
        if lot_purchase_col:
            lm = {**lm, "purchase_order": lot_purchase_col}
        if len({lt, st, ot, pt, ct}) != 5 or "purchase_order" not in lm:
            return None
        purchase_status = self.column(pt, "status")
        if purchase_status:
            pm = {**pm, "status": purchase_status}
        try:
            received = {}
            for row in self.rows(pt, pm):
                if row.get("purchase_order") is None:
                    continue
                if row.get("status") is not None and re.search(r"huy|cancel|void", fold(row["status"])):
                    continue
                received[str(row["purchase_order"])] = day(row["purchase_date"])
            product_names = {}
            for row in self.rows(ct, cm):
                pid, name = str(row["product"]), str(row["product_name"]).strip()
                if pid in product_names and product_names[pid] != name:
                    return None
                product_names[pid] = name
            lot_rows = {}
            for row in self.rows(lt, lm):
                receipt = received.get(str(row["purchase_order"]))
                if receipt is None or receipt > as_of:
                    continue
                expiry = day(row["expiry"])
                pid, lid = str(row["product"]), str(row["lot_id"])
                if expiry_start <= expiry <= expiry_end and pid in product_names:
                    lot_rows[lid] = (pid, expiry, decimal(row["lot_stock_quantity"]))
            valid_orders = set()
            for row in self.rows(ot, om):
                if row["order"] is not None and day(row["placed"]) <= as_of and not re.search(
                    r"huy|cancel|void", fold(row["status"])
                ):
                    valid_orders.add(str(row["order"]))
            sold, returned = defaultdict(Decimal), defaultdict(Decimal)
            for row in self.rows(st, sm):
                lid = str(row["lot_id"])
                if str(row["order"]) in valid_orders and lid in lot_rows:
                    sold[lid] += decimal(row["sold_from_lot"])
                    returned[lid] += decimal(row["returned_from_lot"])
            product_expiry = {}
            for lid, (pid, expiry, quantity) in lot_rows.items():
                if quantity - sold[lid] + returned[lid] > 0:
                    product_expiry[pid] = min(expiry, product_expiry.get(pid, expiry))
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        names = []
        seen_names = set()
        for pid in sorted(product_expiry, key=lambda item: (product_expiry[item], key(product_names[item]))):
            name_key = key(product_names[pid])
            if name_key not in seen_names:
                seen_names.add(name_key)
                names.append(product_names[pid])
        return StandardResult({"type": "list", "answer": names},
                              {"tool": "expiring_stock_items", "lot_table": lt,
                               "sales_by_lot": st, "orders": ot, "receipts": pt,
                               "expiry_range": [expiry_start, expiry_end], "as_of": as_of,
                               "products_with_stock": len(names)})

    def closest_expiring_lot(self, q: str, snapshot: str, as_of: str) -> Optional[StandardResult]:
        lots = [(t, m) for t, m in self.candidates("lot_id", "product", "expiry", "lot_stock_quantity")
                if "lo" in key(t)]
        sales = [(t, m) for t, m in self.candidates("order", "lot_id", "sold_from_lot", "returned_from_lot")
                 if "lo" in key(t) and not self.column(t, "placed")]
        headers = self.candidates("order", "placed", "status")
        if len(lots) != 1 or len(sales) != 1 or len(headers) != 1:
            return None
        lt, lm = lots[0]
        st, sm = sales[0]
        ht, hm = headers[0]
        names = self._named_products(q)
        if not names or len({lt, st, ht}) != 3:
            return None
        cutoff = snapshot or as_of
        if not cutoff:
            return None
        product_ids = set(names)
        lot_rows = {}
        try:
            for row in self.rows(lt, lm):
                pid, lid = str(row["product"]), str(row["lot_id"])
                exp = day(row["expiry"])
                if pid in product_ids and exp >= cutoff:
                    lot_rows[lid] = (pid, exp, decimal(row["lot_stock_quantity"]))
            order_dates = {}
            for row in self.rows(ht, hm):
                if row["order"] is not None:
                    when = day(row["placed"])
                    if when <= cutoff and not re.search(r"huy|cancel", fold(row["status"])):
                        order_dates[str(row["order"])] = when
            sold, returned = defaultdict(Decimal), defaultdict(Decimal)
            for row in self.rows(st, sm):
                lid, oid = str(row["lot_id"]), str(row["order"])
                if lid in lot_rows and oid in order_dates:
                    sold[lid] += decimal(row["sold_from_lot"])
                    returned[lid] += decimal(row["returned_from_lot"])
            candidates = [(exp, lid) for lid, (_, exp, qty) in lot_rows.items()
                          if qty - sold[lid] + returned[lid] > 0]
        except (ValueError, ArithmeticError, TypeError, KeyError):
            return None
        if not candidates:
            return None
        expiry, lot_id = min(candidates)
        return StandardResult({"type": "date", "answer": expiry},
                              {"tool": "closest_expiring_lot", "lot_table": lt,
                               "sales_by_lot": st, "orders": ht, "product_ids": sorted(product_ids),
                               "cutoff": cutoff, "lot_id": lot_id, "expiry": expiry})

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
