import pytest

from src.time_resolver import dates_outside_periods, question_periods


def _spans(q, as_of):
    return [(p["start"], p["end"]) for p in question_periods(q, as_of) if p.get("ok")]


@pytest.mark.parametrize(
    "q, as_of, want",
    [
        # bare / shorthand months must not fall back to the month of as_of_date
        ("doanh thu tháng 4/2026 và 3/2026 là bao nhiêu", "2026-08-15", [("2026-04-01", "2026-04-30"), ("2026-03-01", "2026-03-31")]),
        ("Top 3 dòng máy bán nhiều nhất th1/2026", "2026-09-30", [("2026-01-01", "2026-01-31")]),
        ("T1/2026 khách mua từ 2 đơn trở lên là mấy người z?", "2026-06-10", [("2026-01-01", "2026-01-31")]),
        ("2-2026 tong doanh thu duoc bao nheiu?", "2026-08-21", [("2026-02-01", "2026-02-28")]),
        ("8/26 tiền bán ca chiều là bnhiu?", "2026-09-01", [("2026-08-01", "2026-08-31")]),
        ("Doanh thu th 12/25, th 1/26 mỗi tháng bao nhiêu", "2026-05-01", [("2025-12-01", "2025-12-31"), ("2026-01-01", "2026-01-31")]),
        ("Th2, th3, th4/2026 tháng nào bán nhiều nhất", "2026-07-08",
         [("2026-02-01", "2026-02-28"), ("2026-03-01", "2026-03-31"), ("2026-04-01", "2026-04-30")]),
        ("Dthu tháng 5, 6, 7/2025 lần lượt bnhiu?", "2026-06-30",
         [("2025-05-01", "2025-05-31"), ("2025-06-01", "2025-06-30"), ("2025-07-01", "2025-07-31")]),
        ("Trong 3 tháng từ th4/2026 đến th6/2026, tháng nào cao nhất", "2026-07-22", [("2026-04-01", "2026-06-30")]),
        ("dthu 3 tháng liền nhau kết thúc ở tháng 6/2025", "2026-01-01", [("2025-04-01", "2025-06-30")]),
        ("Thuốc kê đơn th này bán được bnhiu tiền", "2026-07-09", [("2026-07-01", "2026-07-09")]),
        ("Tháng ba quán có bao nhiêu đơn bị huỷ", "2026-07-09", [("2026-03-01", "2026-03-31")]),
        ("tuần nayf dthu đươc bao nhiêu", "2026-07-09", [("2026-07-06", "2026-07-09")]),
        # comparisons are anchored on the main period
        ("Doanh thu quý 4 là bao nhiêu", "2026-08-15", [("2025-10-01", "2025-12-31")]),
        ("Doanh thu quý 4 là bao nhiêu", "2026-12-15", [("2026-10-01", "2026-12-31")]),
        ("Doanh thu quý 4 năm 2025 là bao nhiêu", "2026-08-15", [("2025-10-01", "2025-12-31")]),
        ("Doanh thu quý này là bao nhiêu", "2026-11-15", [("2026-10-01", "2026-11-15")]),
        ("Doanh thu quý trước là bao nhiêu", "2026-01-15", [("2025-10-01", "2025-12-31")]),
        ("so vs th truoc do, dthu thang 3/2025 tang hay giam", "2026-06-16", [("2025-03-01", "2025-03-31"), ("2025-02-01", "2025-02-28")]),
        ("so cùng kỳ năm trước, doanh thu thangs 5/2026 tăng mấy %", "2026-07-01", [("2026-05-01", "2026-05-31"), ("2025-05-01", "2025-05-31")]),
        ("Tháng này tới giờ dthu so với tháng trước tăng mấy %", "2025-05-13", [("2025-05-01", "2025-05-13"), ("2025-04-01", "2025-04-13")]),
        ("Từ đầu tháng này đến hết bữa nay, dthu hơn hay kém cùng kỳ tháng trước", "2025-08-20",
         [("2025-08-01", "2025-08-20"), ("2025-07-01", "2025-07-20")]),
        # balances, forward windows, price-change windows
        ("Cuối ngày hôm nay Bánh croissant còn mấy hộp", "2026-09-14", [("2000-01-01", "2026-09-14")]),
        ("Hàng hết hạn trong 120 ngày tới, từ 28/06/2026 đến hết 26/10/2026", "2026-06-28", [("2026-06-28", "2026-10-26")]),
        ("tang gia tu 28/5/2025, so chai ban 30 ngay ke tu do so voi 30 ngay truoc do", "2026-07-08",
         [("2025-05-28", "2025-05-28"), ("2025-05-28", "2025-06-26"), ("2025-04-28", "2025-05-27")]),
        # not time: product names, districts
        ("doanh thu đèn tuýp led T8 1.2m trong tháng 4 năm 2025", "2026-01-01", [("2025-04-01", "2025-04-30")]),
    ],
)
def test_question_periods(q, as_of, want):
    assert _spans(q, as_of) == want


def test_dates_outside_periods():
    ps = question_periods("Top 3 dòng máy bán nhiều nhất th1/2026", "2026-09-30")
    assert dates_outside_periods(['["2026-09-01", "2026-09-30"]'], ps) == ["2026-09-01", "2026-09-30"]
    assert dates_outside_periods(['["2026-01-01", "2026-01-31", "2026-02-01"]'], ps) == []  # exclusive bound ok
    assert dates_outside_periods(['["2026-02-29"]'], question_periods("doanh thu 02/2026", "2026-09-30")) == ["2026-02-29"]
    assert dates_outside_periods(['["2000-01-01", "2026-09-30"]'], question_periods("còn nợ đến hết hôm nay", "2026-09-30")) == []


def test_price_change_question_resolves_both_seven_day_windows():
    question = (
        "check giùm so số chai nước tương maggi 700ml bán ra trong 7 ngày kể từ ngày "
        "17/02/2026, ngày tăng giá lên 31.500đ, vs 7 ngày ngay trước ngày đó: "
        "tăng hay giảm bao nhiêu % đó"
    )
    assert _spans(question, "2026-07-09") == [
        ("2026-02-17", "2026-02-23"),
        ("2026-02-10", "2026-02-16"),
    ]
