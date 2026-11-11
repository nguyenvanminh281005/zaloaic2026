from __future__ import annotations

from datetime import datetime

from src.timeguard import TimeGuard, expectation

NOW = datetime.fromisoformat("2026-11-05T13:10:00+07:00")
TOMORROW = datetime.fromisoformat("2026-11-06T00:00:00+07:00").date()


def test_one_clock_time_with_a_period_word_is_read() -> None:
    assert expectation("Đặt lời nhắc mười giờ tối cô mở lại nha.", NOW) == {"clock": (22, 0)}
    assert expectation("Nhắc tôi lúc 8 giờ kém 15 tối mai nhé.", NOW) == {"clock": (19, 45), "date": TOMORROW}
    assert expectation("Đặt báo thức tám giờ năm phút sáng mai.", NOW) == {"clock": (8, 5), "date": TOMORROW}


def test_relative_times_are_added_to_now() -> None:
    assert expectation("45 phút nữa nhắc chị gọi lại cho khách nhé.", NOW) == {"after": datetime.fromisoformat("2026-11-05T13:55:00+07:00")}
    assert expectation("Một tiếng rưỡi nữa nhắc tôi uống thuốc.", NOW) == {"after": datetime.fromisoformat("2026-11-05T14:40:00+07:00")}


def test_ambiguous_requests_are_left_alone() -> None:
    assert expectation("Đặt báo thức 5 giờ nhé, à không, 5 rưỡi sáng mai đó.", NOW) == {"date": TOMORROW}  # two clock times: only the date
    assert expectation("Dời lịch muộn hơn một tiếng rưỡi.", NOW) is None  # a duration, not a time
    assert expectation("Nhắc tôi tám giờ đem trả xe nha.", NOW) is None  # no period word
    assert expectation("Nhắc anh ra khỏi nhà sao cho tới sớm mười lăm phút, chín giờ sáng mai.", NOW) == {"date": TOMORROW}  # 9:00 is a reference


def test_apply_rewrites_the_time_and_moves_the_end_of_an_event() -> None:
    guard = TimeGuard("2026-10-12T19:55:00+07:00")
    reminder = {"name": "reminders.create", "arguments": {"content": "x", "time": "2026-10-12T20:00:00+07:00"}}
    assert guard.apply(reminder, "đặt lời nhắc mười giờ tối cô mở lại nha") == ["reminders.create.time: 2026-10-12T20:00:00+07:00 -> 2026-10-12T22:00:00+07:00"]
    event = {"name": "calendar.create_event", "arguments": {"title": "x", "start": "2026-10-12T20:00:00+07:00", "end": "2026-10-12T21:00:00+07:00"}}
    guard.apply(event, "đặt lịch mười giờ tối")
    assert event["arguments"]["start"] == "2026-10-12T22:00:00+07:00" and event["arguments"]["end"] == "2026-10-12T23:00:00+07:00"


def test_other_tools_and_non_dict_arguments_are_untouched() -> None:
    guard = TimeGuard("2026-10-12T19:55:00+07:00")
    log = {"name": "medication.log_taken", "arguments": {"time": "2026-10-12T20:00:00+07:00"}}  # a log of a past time is left out on purpose
    assert guard.apply(log, "mười giờ tối") == [] and log["arguments"]["time"] == "2026-10-12T20:00:00+07:00"
    assert guard.apply({"name": "alarm.create", "arguments": "x"}, "mười giờ tối") == []
