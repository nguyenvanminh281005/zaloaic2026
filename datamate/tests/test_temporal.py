from __future__ import annotations

import datetime
from pathlib import Path

from src.temporal import (
    SolarLunarCalendar,
    compute_temporal_windows,
    resolve_unqualified_month,
    resolve_unqualified_quarter,
)


TRAIN_CAL_PATH = Path("../data/datamate/train/calendar.csv")


def test_relative_date_windows() -> None:
    cal = SolarLunarCalendar(TRAIN_CAL_PATH) if TRAIN_CAL_PATH.exists() else None
    w = compute_temporal_windows("2026-03-04", cal)
    assert w["hom_nay"] == ("2026-03-04", "2026-03-04")
    assert w["hom_qua"] == ("2026-03-03", "2026-03-03")
    # 2026-03-04 is Wednesday -> Monday is 2026-03-02
    assert w["tuan_nay"] == ("2026-03-02", "2026-03-04")
    assert w["tuan_truoc"] == ("2026-02-23", "2026-03-01")
    assert w["thang_nay"] == ("2026-03-01", "2026-03-04")
    assert w["thang_truoc_cung_so_ngay"] == ("2026-02-01", "2026-02-04")
    assert w["thang_truoc_ca_thang"] == ("2026-02-01", "2026-02-28")
    assert w["30_ngay_gan_nhat"] == ("2026-02-03", "2026-03-04")


def test_tet_window_from_calendar() -> None:
    if not TRAIN_CAL_PATH.exists():
        return
    cal = SolarLunarCalendar(TRAIN_CAL_PATH)
    # In 2024: 23/12/2023 lunar is 2024-02-02, 10/1/2024 lunar is 2024-02-19 (18 days)
    tet_2024 = cal.get_tet_window(2024)
    assert tet_2024 == (datetime.date(2024, 2, 2), datetime.date(2024, 2, 19))
    pre_tet_2024 = cal.get_pre_tet_window(2024)
    assert pre_tet_2024 == (datetime.date(2024, 1, 15), datetime.date(2024, 2, 1))


def test_unqualified_month_and_quarter() -> None:
    as_of = datetime.date(2026, 5, 20)
    assert resolve_unqualified_month(as_of, 5) == 2026
    assert resolve_unqualified_month(as_of, 6) == 2025
    assert resolve_unqualified_quarter(as_of, 2) == 2026
    assert resolve_unqualified_quarter(as_of, 3) == 2025
