from __future__ import annotations

from pathlib import Path

from scripts.agent_review import align_rows, parse_calls, parse_review
from src.scorer import count_matches, match_pairs

REVIEW = """1. TÓM TẮT
[train_0001] điểm 0.00 trong tóm tắt không phải mục mẫu
==========
2. DEV, TRANSCRIPT CHUẨN: các mẫu
==========
--- cùng tool, sai tham số (1 mẫu)
[train_0464] điểm 0.00
   nói  : Kiểm tra giúp anh xem thiết bị ngoài phòng khách nhé.
   gold : smart_home.get_status{"room": "phòng khách"}
   model: smart_home.get_status{}
==========
4. ASR LÀM MẤT ĐIỂM: 1 mẫu
==========
--- thiếu lời gọi (1 mẫu)
[train_0486] điểm 1.00 -> 0.00
   nói   : Ừ, thế cho nó chạy giặt nhanh luôn đi bạn.
   nghe  : Ừ, thế cho nó chạy gạch ngang luôn đi bạn.
   chuẩn : appliances.start_cycle{"appliance_id": "appl_06", "cycle": "quick"}
   ASR   : (không gọi gì)
==========
5. PUBLIC (634 mẫu)
==========
--- 5a. CÓ VẺ SAI: yêu cầu rõ (1 mẫu)
[public_0194] Này, đặt cho tôi sữa tươi ít đường với nhé.
   base: grocery.search{"query": "sữa tươi"} ; grocery.add_to_cart{"product_id": "gro_06", "quantity": 1}  |  tool mới đã cài: grocery.search
"""


def test_parse_calls_splits_on_semicolons_outside_json() -> None:
    calls, complete = parse_calls('sms.send{"content": "a ; b"} ; alarm.create{"time": "2026-11-05T05:30:00+07:00"}')
    assert complete and [c["name"] for c in calls] == ["sms.send", "alarm.create"] and calls[0]["arguments"] == {"content": "a ; b"}
    assert parse_calls("(không gọi gì)") == ([], True)
    calls, complete = parse_calls('contacts.search{} ; email.send{"to": ["x@example.test"], "body": "Hi Gavin, I confirm: I will pick up do...')
    assert not complete and calls == [{"name": "contacts.search", "arguments": {}}]


def test_parse_review_keeps_sample_blocks_with_section_and_kind(tmp_path: Path) -> None:
    path = tmp_path / "review.txt"
    path.write_text(REVIEW, encoding="utf-8")
    entries = parse_review(path)
    assert [(e["id"], e["section"], e["kind"]) for e in entries] == [
        ("train_0464", "dev", "cùng tool, sai tham số"),
        ("train_0486", "asr", "thiếu lời gọi"),
        ("public_0194", "public", "5a. CÓ VẺ SAI: yêu cầu rõ"),
    ]
    assert entries[0]["fields"]["model"] == "smart_home.get_status{}"
    assert entries[1]["header"] == "điểm 1.00 -> 0.00" and entries[1]["fields"]["ASR"] == "(không gọi gì)"
    assert entries[2]["header"].startswith("Này, đặt") and "tool mới đã cài" in entries[2]["fields"]["base"]


def test_match_pairs_is_a_one_to_one_matching_consistent_with_count() -> None:
    gold = [{"name": "a.x", "arguments": {"k": 1}}, {"name": "a.x", "arguments": {"k": 2}}]
    pred = [{"name": "a.x", "arguments": {"k": 2}}, {"name": "a.x", "arguments": {"k": 2}}, {"name": "a.x", "arguments": {"k": 1}}]
    pairs = match_pairs(pred, gold, {})
    assert pairs == {0: 1, 2: 0} and count_matches(pred, gold, {}) == 2


def test_align_rows_puts_each_call_next_to_its_gold_step_and_extras_after_the_previous_call() -> None:
    clean = {"steps": [{"match": 0}, {"match": None}, {"match": None, "nearest": 1}]}
    asr = {"steps": [{"match": 1}]}
    rows = align_rows(2, [clean, asr])
    assert [(r["gold"], r["cells"]) for r in rows] == [(0, [[0], []]), (None, [[1], []]), (1, [[2], [0]])]
