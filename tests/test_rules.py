from __future__ import annotations

from collections import Counter

from lifemate.agent.prompts import EMPTY_HINT
from lifemate.agent.rules import apply_rules, empty_hint, has_explicit_date, mail_request, offset_hint, vn_int


def test_vn_int_reads_durations() -> None:
    assert [vn_int(w.split()) for w in ("mười lăm", "bốn mươi lăm", "hai mươi mốt", "chín", "năm mươi", "một trăm hai mươi", "45")] == [15, 45, 21, 9, 50, 120, 45]
    assert vn_int("tám giờ".split()) is None


def test_offset_hint_gives_signed_durations() -> None:
    hint = offset_hint("Đón sớm bốn mươi lăm phút, nhắc em mang laptop trước lúc xe tới mười lăm phút.")
    assert '"sớm bốn mươi lăm phút" = 45 minutes EARLIER' in hint and '"trước lúc xe tới mười lăm phút" = 15 minutes EARLIER' in hint
    assert '= 90 minutes LATER' in offset_hint("Dời muộn một tiếng rưỡi nhé")
    assert '= 30 minutes EARLIER' in offset_hint("báo thức sớm nửa tiếng")
    assert '= 10 minutes LATER' in offset_hint("hẹn muộn 10 phút")


def test_offset_hint_ignores_clock_times_and_plain_dates() -> None:
    assert offset_hint("Đặt báo thức trước chín giờ sáng mai") == ""
    assert offset_hint("Họp thứ ba tuần sau, gọi cho mẹ") == ""


def test_mail_request_needs_a_draft_not_an_address_change() -> None:
    assert mail_request("Em soạn nháp giúp anh cái thư gửi Thảo")
    assert not mail_request("Mai Anh mới đổi email rồi em, sửa trong danh bạ giúp chị")
    assert not mail_request("Gọi cho Lan giúp anh")


def test_contacts_search_rules() -> None:
    call = {"name": "contacts.search", "arguments": {"query": "Thảo"}}
    assert apply_rules(call, True, False, Counter()) and call["arguments"] == {}
    call = {"name": "contacts.search", "arguments": {"query": "Minh đồng nghiệp"}}
    assert apply_rules(call, False, False, Counter()) and call["arguments"] == {"query": "Minh"}
    call = {"name": "contacts.search", "arguments": {"query": "Sếp Dũng"}}
    assert not apply_rules(call, False, False, Counter()) and call["arguments"] == {"query": "Sếp Dũng"}
    call = {"name": "contacts.search", "arguments": {"query": "Bác Mai"}}
    assert apply_rules(call, False, False, Counter({"contacts.search": 1})) and call["arguments"] == {}


def test_list_events_keeps_its_date_range_only_when_the_request_names_a_date() -> None:
    call = {"name": "calendar.list_events", "arguments": {"date_from": "2026-11-18", "date_to": "2026-11-18"}}
    assert apply_rules(dict(call, arguments=dict(call["arguments"])), False, True, Counter()) is False
    assert apply_rules(call, False, False, Counter()) and call["arguments"] == {}
    assert has_explicit_date("hôm 28/9") and has_explicit_date("thứ sáu tuần sau") and not has_explicit_date("chiều nay")


def test_empty_hint_depends_on_the_tool() -> None:
    assert "NO query" in empty_hint("contacts.search") and "get_portfolio" in empty_hint("stocks.get_quote")
    assert "keyword" in empty_hint("grocery.search") and "place name" in empty_hint("public_transit.next_departures")
    assert empty_hint("alarm.list") == EMPTY_HINT
