"""Executable without GPU, DuckDB or pytest: tests the actual standard-tool logic.

sqlite supplies the same minimal SELECT/fetchall interface used by these tools.
"""
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import unittest

from src.standard_tools import StandardTools, standard_debt_rules, day, decimal


RULEBOOK = Path(__file__).resolve().parent / "fixtures/standard_rulebook.md"


class StandardToolsTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.db = SimpleNamespace(conn=self.conn, tables={}, readme_text="Dữ liệu có đến hết 30/11/2025.")
        self.rules = RULEBOOK.read_text(encoding="utf-8")
        self.tools = StandardTools(self.db)
        self.table("orders", ["ma_hoa_don", "ngay_lap", "trang_thai", "tong_sau_giam_gia", "phuong_thuc_tt", "ma_kh", "khach_hang"], [
            ("D1", "2025-10-05", "Hoàn thành", 10000000, "Ghi nợ", "K1", "Hà Anh Tâm"),
            ("D2", "2025-10-06", "Hoàn thành", 1000000, "Tiền mặt", "K2", "Bình"),
            ("D3", "2025-11-01", "Đã trả hàng", 2000000, "Ghi nợ", "K3", "Cường"),
            ("D4", "2025-11-02", "Đã huỷ", 9000000, "Ghi nợ", "K1", "Hà Anh Tâm"),
            ("D5", "2025-11-03", "Hoàn thành", 8000000, "Thu hộ (COD)", "K1", "Hà Anh Tâm"),
        ])
        self.table("payments", ["ma_hoa_don", "ngay_gio_thu", "so_tien_thu"], [
            ("D1", "2025-10-05", 1000000), ("D1", "2025-11-05", 3000000),
            ("D1", "2025-12-01", 2000000), ("D2", "2025-10-06", 1500000),
        ])

    def tearDown(self):
        self.conn.close()

    def table(self, name, cols, rows):
        self.conn.execute(f'CREATE TABLE "{name}" ({", ".join(chr(34)+c+chr(34) for c in cols)})')
        self.conn.executemany(f'INSERT INTO "{name}" VALUES ({",".join("?" for _ in cols)})', rows)
        self.db.tables[name] = SimpleNamespace(column_types={c: "VARCHAR" for c in cols}, column_mapping={c: c for c in cols})

    def solve(self, question, start="2000-01-01", end="2025-11-30"):
        return self.tools.solve(question, [{"ok": True, "start": start, "end": end}], end, self.rules)

    def test_rulebook_contract_matches_published_rules(self):
        self.assertTrue(standard_debt_rules(self.rules))
        self.assertFalse(standard_debt_rules(self.rules.replace("**gồm phí giao**", "**không gồm phí giao**")))

    def test_dates_are_normalized_without_guessing_a_year(self):
        self.assertEqual(day("1 thg 1 2025"), "2025-01-01")
        self.assertEqual(day("1/1/2025 09:01:00"), "2025-01-01")
        self.assertEqual(day("45658"), "2025-01-01")
        self.assertEqual(decimal("45658"), 45658)
        with self.assertRaises(ValueError):
            day("1 thg 1")

    def test_debt_uses_per_order_positive_balances(self):
        result = self.solve("khách còn nợ cửa hàng tổng cộng bao nhiêu tính đến hết ngày 30/11/2025")
        self.assertEqual(result.answer, {"type": "number", "answer": 8000000})

    def test_missing_payment_zero_does_not_drop_the_order(self):
        self.conn.execute("DELETE FROM payments")
        self.assertEqual(self.solve("số tiền khách còn thiếu là bao nhiêu").answer["answer"], 13000000)

    def test_zero_debt_is_valid_answer(self):
        self.conn.execute("UPDATE orders SET tong_sau_giam_gia=0")
        self.assertEqual(self.solve("khách còn nợ tổng cộng bao nhiêu").answer, {"type": "number", "answer": 0})

    def test_repayment_uses_payment_date_excludes_same_day_purchase(self):
        result = self.solve("trong tháng 11/2025 tiền khách trả bớt nợ các đơn mua chịu được bao nhiêu", "2025-11-01")
        self.assertEqual(result.answer, {"type": "number", "answer": 3000000})

    def test_two_flows_are_separate_and_exact_customer_is_filtered(self):
        result = self.solve("khách Ha Anh Tam tháng 11/2025 nợ thêm bao nhiêu trả được bao nhiêu", "2025-11-01")
        self.assertEqual(result.answer, {"type": "list", "answer": [0, 3000000]})

    def test_age_buckets_use_purchase_day_and_include_boundaries(self):
        result = self.solve("khách còn nợ bao nhiêu ở nhóm tuổi nợ 0–7 ngày, 8–15 ngày và trên 15 ngày")
        self.assertEqual(result.answer, {"type": "list", "answer": [0, 0, 8000000]})

    def test_counts_indebted_customers_not_their_balances(self):
        self.assertEqual(self.solve("số khách còn công nợ là bao nhiêu").answer, {"type": "number", "answer": 2})

    def test_ambiguous_or_unsupported_queries_fall_back(self):
        for q in ("5 khách nào còn nợ nhiều nhất", "nợ nhóm khách sỉ tổng cộng bao nhiêu", "còn nợ tăng bao nhiêu so với tháng trước", "khách Nguyễn Không Có còn nợ bao nhiêu"):
            with self.subTest(question=q):
                self.assertIsNone(self.solve(q))

    def test_inconsistent_repeated_order_header_falls_back(self):
        self.conn.execute("INSERT INTO orders SELECT ma_hoa_don,ngay_lap,trang_thai,3,phuong_thuc_tt,ma_kh,khach_hang FROM orders WHERE ma_hoa_don='D1'")
        self.assertIsNone(self.solve("khách còn nợ tổng cộng bao nhiêu"))

    def test_quarter_is_full_resolved_period_not_four_days_or_months(self):
        result = self.solve("e so don hang quy 4/2025 la bao nhieu vay", "2025-10-01", "2025-12-31")
        self.assertEqual(result.answer, {"type": "number", "answer": 3})
        self.assertEqual(result.evidence["start"], "2025-10-01")
        self.assertEqual(result.evidence["end"], "2025-12-31")

    def test_named_order_count_uses_normal_planner(self):
        self.assertIsNone(self.solve("số đơn hàng qua Zalo OA quý 4/2025 là bao nhiêu", "2025-10-01", "2025-12-31"))

    def test_missing_attributes_are_checked_before_answering(self):
        self.assertTrue(self.tools.capability("nhân viên nào lành nghề nhất", self.rules)["unsupported"])
        self.assertTrue(self.tools.capability("doanh thu tại quầy và qua Zalo OA", self.rules)["unsupported"])
        self.assertFalse(self.tools.capability("thanh toán bằng gì", self.rules)["unsupported"])
        self.table("source", ["Kênh bán hàng"], [("Zalo OA",)])
        self.assertFalse(self.tools.capability("doanh thu qua Zalo OA", self.rules)["unsupported"])

    def test_generic_rulebook_does_not_invent_missing_channel(self):
        rulebook = "| Thuốc | loại khác không tính trong từng hoạt chất bán |\n| Doanh thu | theo kênh bán hàng |"
        self.assertTrue(self.tools.capability("doanh thu tại quầy và qua Zalo OA", rulebook)["unsupported"])

    def test_order_total_is_not_a_payment_method(self):
        del self.db.tables["orders"].column_types["phuong_thuc_tt"]
        self.assertTrue(self.tools.capability("thanh toán bằng gì", self.rules)["unsupported"])
        self.db.readme_text += "\n- Phương thức thanh toán: phương thức khách trả tiền."
        self.assertTrue(self.tools.capability("thanh toán bằng gì", self.rules)["unsupported"])

    def test_supplier_address_does_not_establish_customer_address(self):
        self.table("suppliers", ["ma_ncc", "dia_chi"], [("N1", "Trần Não")])
        self.assertTrue(self.tools.capability("khách ở đường Trần Não có bao nhiêu", self.rules)["unsupported"])
        self.table("khach_hang", ["ma_khach_hang", "dia_chi"], [("K1", "Trần Não")])
        self.assertFalse(self.tools.capability("khách ở đường Trần Não có bao nhiêu", self.rules)["unsupported"])

    def test_unknown_export_labels_do_not_prove_missing_attribute(self):
        self.table("unknown", ["col_1"], [("Zalo OA",)])
        self.assertFalse(self.tools.capability("doanh thu qua Zalo OA")["unsupported"])

    def test_stock_value_is_sum_of_per_product_base_cost(self):
        self.table("products", ["ma_hang", "ten_hang", "gia_von"], [("A", "Sản phẩm A", 100), ("B", "Sản phẩm B", 200)])
        self.table("stock", ["ma_hang", "ton_cuoi_ky"], [("A", 3), ("B", 5)])
        result = self.solve("tính theo giá vốn tiền hàng nằm trong kho cuối ngày hôm nay là bao nhiêu")
        self.assertEqual(result.answer, {"type": "number", "answer": 1300})
        self.assertIsNone(self.solve("giá vốn hàng trong kho ngày 01/11/2025", end="2025-11-01"))

    def test_catalog_cost_is_not_confused_with_sales_line_cost(self):
        self.table("products", ["ma_hang", "ten_hang", "gia_von"], [("A", "Sản phẩm A", 100)])
        self.table("stock", ["ma_hang", "ton_cuoi_ky"], [("A", 3)])
        self.table("sales", ["ma_hoa_don", "ma_hang", "ten_hang", "gia_von"], [("D1", "A", "Sản phẩm A", 99999999)])
        self.assertEqual(self.solve("giá vốn tiền hàng trong kho là bao nhiêu").answer["answer"], 300)

    def test_top_customers_returns_table_with_amounts(self):
        answer = self.solve("cho bảng 5 khách còn nợ nhiều nhất kèm số tiền còn nợ").answer
        self.assertEqual(answer["type"], "table")
        self.assertEqual(answer["answer"]["rows"], [["Hà Anh Tâm", 6000000], ["Cường", 2000000]])

    def test_same_name_different_customer_codes_is_not_merged(self):
        self.conn.execute("INSERT INTO orders VALUES ('D6','2025-11-01','Hoàn thành',300,'Ghi nợ','K6','Hà Anh Tâm')")
        self.assertIsNone(self.solve("khách Ha Anh Tam còn nợ bao nhiêu"))

    def test_customer_name_must_match_complete_words(self):
        self.assertIsNone(self.solve("khách Ha Anh Tammy còn nợ bao nhiêu"))

    def test_shared_customer_catalog_supplies_names_for_top_table(self):
        del self.db.tables["orders"].column_types["khach_hang"]
        self.table("customers", ["ma_khach_hang", "TenGoi"], [("K1", "Hà Anh Tâm"), ("K2", "Bình"), ("K3", "Cường")])
        answer = self.solve("5 khách nào đang nợ nhiều nhất mỗi người còn nợ bao nhiêu").answer
        self.assertEqual(answer["answer"]["rows"], [["Hà Anh Tâm", 6000000], ["Cường", 2000000]])


if __name__ == "__main__":
    unittest.main()
