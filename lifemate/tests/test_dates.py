from __future__ import annotations

from datetime import date, datetime

import pytest

from lifemate.agent.dates import date_hint, date_table, resolve_dates, vn_number

MONDAY = datetime.fromisoformat("2026-10-05T09:00:00+07:00")
THURSDAY = datetime.fromisoformat("2026-10-01T09:00:00+07:00")


def test_date_table_runs_from_yesterday_to_21_days_ahead_and_labels_the_weeks() -> None:
    rows = date_table(MONDAY).split("; ")
    assert len(rows) == 23
    assert rows[0] == "Sunday 2026-10-04 (yesterday, last week)"
    assert rows[1] == "Monday 2026-10-05 (today, this week)"
    assert "Friday 2026-10-16 (next week)" in rows and "Wednesday 2026-10-21 (week after next)" in rows
    assert rows[-1].startswith("Monday 2026-10-26")  # +21 days, beyond the labelled weeks


@pytest.mark.parametrize("words,expected", [("21", 21), ("hai mốt", 21), ("hai mươi lăm", 25), ("mười ba", 13), ("mười", 10), ("ba mươi", 30), ("tám giờ", None), ("", None)])
def test_vn_number(words: str, expected) -> None:
    assert vn_number(words) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("lịch 9 giờ sáng thứ sáu tuần sau", [("thứ sáu tuần sau", date(2026, 10, 16))]),
        ("chủ nhật tuần sau đi chơi", [("chủ nhật tuần sau", date(2026, 10, 18))]),
        ("nhắc tôi thứ năm", [("thứ năm", date(2026, 10, 8))]),
        ("tám giờ sáng hai mốt tháng mười", [("21 tháng 10", date(2026, 10, 21))]),
        ("ngày 5 tháng 11 họp", [("5 tháng 11", date(2026, 11, 5))]),
        ("mai đi họp", []),
    ],
)
def test_resolve_dates(text: str, expected) -> None:
    assert resolve_dates(text, MONDAY) == expected


def test_a_bare_weekday_means_the_next_one_after_today() -> None:
    assert resolve_dates("thứ năm", THURSDAY) == [("thứ năm", date(2026, 10, 8))]  # not today
    assert resolve_dates("thứ hai tuần sau", THURSDAY) == [("thứ hai tuần sau", date(2026, 10, 5))]


def test_date_hint_format() -> None:
    assert date_hint("mai đi họp", MONDAY) == ""
    assert date_hint("thứ sáu tuần sau", MONDAY) == '\n\n[Date hints from the words of the request: "thứ sáu tuần sau" = Friday 2026-10-16]'
