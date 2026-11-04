from __future__ import annotations

import calendar
import csv
import datetime
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union


@dataclass
class LunarDayInfo:
    solar_date: datetime.date
    weekday: int
    lunar_day: int
    lunar_month: int
    lunar_year: int
    lunar_leap: bool
    holiday: str


class SolarLunarCalendar:
    """Loads calendar.csv and provides deterministic solar/lunar lookups and Tet windows."""

    def __init__(self, calendar_csv_path: Union[str, Path]) -> None:
        self.by_solar: Dict[datetime.date, LunarDayInfo] = {}
        self.by_lunar: Dict[Tuple[int, int, int, bool], datetime.date] = {}
        self._load(Path(calendar_csv_path))

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        with path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                s_date = datetime.date.fromisoformat(row["date"].strip())
                wday = int(row["weekday"])
                l_day = int(row["lunar_day"])
                l_month = int(row["lunar_month"])
                l_year = int(row["lunar_year"])
                l_leap = row.get("lunar_leap", "false").strip().lower() == "true"
                holiday = (row.get("holiday") or "").strip()
                info = LunarDayInfo(
                    solar_date=s_date,
                    weekday=wday,
                    lunar_day=l_day,
                    lunar_month=l_month,
                    lunar_year=l_year,
                    lunar_leap=l_leap,
                    holiday=holiday,
                )
                self.by_solar[s_date] = info
                self.by_lunar[(l_year, l_month, l_day, l_leap)] = s_date

    def get_lunar_date(
        self, lunar_year: int, lunar_month: int, lunar_day: int, leap: bool = False
    ) -> Optional[datetime.date]:
        return self.by_lunar.get((lunar_year, lunar_month, lunar_day, leap))

    def get_tet_window(self, lunar_year: int) -> Optional[Tuple[datetime.date, datetime.date]]:
        """Per rulebook §2:
        'Tết năm Y, dịp Tết, mùa Tết: từ ngày dương của 23 tháng Chạp (năm âm Y - 1)
        đến hết ngày dương của mùng 10 tháng Giêng (năm âm Y).'
        """
        start = self.get_lunar_date(lunar_year - 1, 12, 23, leap=False)
        # In case month 12 was a leap month in some rare calendar year, check leap=True if needed
        if start is None:
            start = self.get_lunar_date(lunar_year - 1, 12, 23, leap=True)
        end = self.get_lunar_date(lunar_year, 1, 10, leap=False)
        if start and end:
            return (start, end)
        return None

    def get_pre_tet_window(self, lunar_year: int) -> Optional[Tuple[datetime.date, datetime.date]]:
        """Per rulebook §2:
        'So với trước Tết = cùng số ngày ngay trước 23 tháng Chạp.'
        """
        tet = self.get_tet_window(lunar_year)
        if not tet:
            return None
        tet_start, tet_end = tet
        num_days = (tet_end - tet_start).days + 1
        pre_end = tet_start - datetime.timedelta(days=1)
        pre_start = pre_end - datetime.timedelta(days=num_days - 1)
        return (pre_start, pre_end)


def get_month_bounds(year: int, month: int) -> Tuple[datetime.date, datetime.date]:
    _, last_day = calendar.monthrange(year, month)
    return (datetime.date(year, month, 1), datetime.date(year, month, last_day))


QUARTER_DEFINITIONS = (
    "- Quý dương lịch: quý 1 = 01/01–31/03; quý 2 = 01/04–30/06; "
    "quý 3 = 01/07–30/09; quý 4 = 01/10–31/12. Quý 4 KHÔNG phải tháng 4.\n"
    "- Quý có ghi năm: lấy quý của năm đó. Quý Q không ghi năm: dùng năm của `as_of_date` "
    "nếu Q không sau quý hiện tại; nếu sau thì dùng năm trước (rulebook §2). "
    "Quý này: từ đầu quý đến hết `as_of_date`; quý trước: toàn bộ quý liền trước. "
    "Đây là quy ước tham khảo; tự áp dụng theo câu hỏi và rulebook, không bắt buộc theo heuristic resolve sẵn."
)


def get_quarter_bounds(year: int, quarter: int) -> Tuple[datetime.date, datetime.date]:
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 2
    _, last_day = calendar.monthrange(year, end_month)
    return (datetime.date(year, start_month, 1), datetime.date(year, end_month, last_day))


def resolve_unqualified_month(as_of: datetime.date, month: int) -> int:
    """Per rulebook §2:
    'Tháng M, quý Q không ghi năm: của năm nay nếu không sau hôm nay; sau hôm nay thì của năm trước.'
    """
    return as_of.year if month <= as_of.month else as_of.year - 1


def resolve_unqualified_quarter(as_of: datetime.date, quarter: int) -> int:
    current_quarter = (as_of.month - 1) // 3 + 1
    return as_of.year if quarter <= current_quarter else as_of.year - 1


def compute_temporal_windows(
    as_of_date_str: str,
    cal: Optional[SolarLunarCalendar] = None,
) -> Dict[str, Tuple[str, str]]:
    """Compute all standard relative date windows defined in rulebook §2 for a given as_of_date."""
    as_of = datetime.date.fromisoformat(as_of_date_str.strip())
    yesterday = as_of - datetime.timedelta(days=1)

    # Week runs Monday (weekday() == 0) to Sunday (weekday() == 6)
    this_week_start = as_of - datetime.timedelta(days=as_of.weekday())
    this_week_end = as_of

    last_week_end = this_week_start - datetime.timedelta(days=1)
    last_week_start = last_week_end - datetime.timedelta(days=6)

    # Month
    this_month_start = datetime.date(as_of.year, as_of.month, 1)
    this_month_end = as_of

    if as_of.month == 1:
        prev_m_year, prev_m_month = as_of.year - 1, 12
    else:
        prev_m_year, prev_m_month = as_of.year, as_of.month - 1
    prev_month_start, prev_month_end = get_month_bounds(prev_m_year, prev_m_month)

    # "Tháng này so với tháng trước": cùng số ngày của tháng trước (từ ngày 1 đến min(as_of.day, last_day_prev_month))
    _, prev_m_last_day = calendar.monthrange(prev_m_year, prev_m_month)
    same_span_prev_month_end = datetime.date(
        prev_m_year, prev_m_month, min(as_of.day, prev_m_last_day)
    )

    # Year
    this_year_start = datetime.date(as_of.year, 1, 1)
    this_year_end = as_of
    last_year_start = datetime.date(as_of.year - 1, 1, 1)
    last_year_end = datetime.date(as_of.year - 1, 12, 31)

    # Quarter
    curr_q = (as_of.month - 1) // 3 + 1
    this_q_start, _ = get_quarter_bounds(as_of.year, curr_q)
    this_q_end = as_of
    if curr_q == 1:
        prev_q_start, prev_q_end = get_quarter_bounds(as_of.year - 1, 4)
    else:
        prev_q_start, prev_q_end = get_quarter_bounds(as_of.year, curr_q - 1)

    windows: Dict[str, Tuple[str, str]] = {
        "hom_nay": (as_of.isoformat(), as_of.isoformat()),
        "hom_qua": (yesterday.isoformat(), yesterday.isoformat()),
        "tuan_nay": (this_week_start.isoformat(), this_week_end.isoformat()),
        "tuan_truoc": (last_week_start.isoformat(), last_week_end.isoformat()),
        "thang_nay": (this_month_start.isoformat(), this_month_end.isoformat()),
        "thang_truoc_cung_so_ngay": (prev_month_start.isoformat(), same_span_prev_month_end.isoformat()),
        "thang_truoc_ca_thang": (prev_month_start.isoformat(), prev_month_end.isoformat()),
        "quy_nay": (this_q_start.isoformat(), this_q_end.isoformat()),
        "quy_truoc": (prev_q_start.isoformat(), prev_q_end.isoformat()),
        "tu_dau_nam": (this_year_start.isoformat(), this_year_end.isoformat()),
        "nam_ngoai": (last_year_start.isoformat(), last_year_end.isoformat()),
        "7_ngay_gan_nhat": ((as_of - datetime.timedelta(days=6)).isoformat(), as_of.isoformat()),
        "14_ngay_gan_nhat": ((as_of - datetime.timedelta(days=13)).isoformat(), as_of.isoformat()),
        "30_ngay_gan_nhat": ((as_of - datetime.timedelta(days=29)).isoformat(), as_of.isoformat()),
    }

    if cal is not None:
        for y in (as_of.year - 1, as_of.year, as_of.year + 1):
            tet = cal.get_tet_window(y)
            if tet:
                windows[f"tet_{y}"] = (tet[0].isoformat(), tet[1].isoformat())
            pre_tet = cal.get_pre_tet_window(y)
            if pre_tet:
                windows[f"truoc_tet_{y}"] = (pre_tet[0].isoformat(), pre_tet[1].isoformat())

    return windows


def build_temporal_cheat_sheet(
    question: str,
    as_of_date_str: str,
    cal: Optional[SolarLunarCalendar] = None,
) -> str:
    """Build a concise, deterministic Vietnamese-to-ISO date cheat sheet for the LLM prompt."""
    as_of = datetime.date.fromisoformat(as_of_date_str.strip())
    w = compute_temporal_windows(as_of_date_str, cal)

    lines: List[str] = [
        f"- Hôm nay / bữa nay (`as_of_date`): `{as_of.isoformat()}` (Mọi dữ liệu phát sinh sau `{as_of.isoformat()}` không tính, trừ trạng thái huỷ/trả của đơn).",
        f"- Hôm qua / bữa qua / ngày hôm qua: `{w['hom_qua'][0]}` (Chỉ lấy đúng 1 ngày `{w['hom_qua'][0]}`, KHÔNG lấy từ đầu tháng!).",
        f"- Hôm kia: `{(as_of - datetime.timedelta(days=2)).isoformat()}`",
        f"- Tuần này (Thứ Hai đến hôm nay): `{w['tuan_nay'][0]}` đến `{w['tuan_nay'][1]}`",
        f"- Tuần trước / tuần rồi (Thứ Hai đến Chủ Nhật tuần liền trước): `{w['tuan_truoc'][0]}` đến `{w['tuan_truoc'][1]}`",
        f"- Tháng này (từ đầu tháng đến hôm nay): `{w['thang_nay'][0]}` đến `{w['thang_nay'][1]}`",
        f"- So sánh 'tháng này với tháng trước' (cùng số ngày): tháng này (`{w['thang_nay'][0]}` .. `{w['thang_nay'][1]}`) so với (`{w['thang_truoc_cung_so_ngay'][0]}` .. `{w['thang_truoc_cung_so_ngay'][1]}`)",
        f"- Cả tháng trước (tháng {w['thang_truoc_ca_thang'][0][:7]}): `{w['thang_truoc_ca_thang'][0]}` đến `{w['thang_truoc_ca_thang'][1]}`",
        f"- Quý này (từ đầu quý đến hôm nay): `{w['quy_nay'][0]}` đến `{w['quy_nay'][1]}`",
        f"- Quý trước / quý rồi (cả quý liền trước): `{w['quy_truoc'][0]}` đến `{w['quy_truoc'][1]}`",
        f"- Từ đầu năm / năm nay: `{w['tu_dau_nam'][0]}` đến `{w['tu_dau_nam'][1]}`",
        f"- 7 ngày gần nhất: `{w['7_ngay_gan_nhat'][0]}` đến `{w['7_ngay_gan_nhat'][1]}`; 30 ngày gần nhất: `{w['30_ngay_gan_nhat'][0]}` đến `{w['30_ngay_gan_nhat'][1]}`",
    ]

    # Check if question mentions "N ngày gần nhất" for custom N
    for m in re.finditer(r"(\d+)\s*ngày\s*(?:gần\s*nhất|qua|vừa\s*qua)", question.lower()):
        n_days = int(m.group(1))
        if 1 <= n_days <= 1000:
            s_d = (as_of - datetime.timedelta(days=n_days - 1)).isoformat()
            lines.append(f"- {n_days} ngày gần nhất (kể cả hôm nay): `{s_d}` đến `{as_of.isoformat()}`")

    # Check if question mentions "N ngày tới / sắp tới" (e.g. hàng hết hạn trong N ngày tới)
    for m in re.finditer(r"(\d+)\s*ngày\s*(?:tới|sắp\s*tới|tiếp\s*theo)", question.lower()):
        n_days = int(m.group(1))
        if 1 <= n_days <= 1000:
            e_d = (as_of + datetime.timedelta(days=n_days)).isoformat()
            lines.append(
                f"- Trong {n_days} ngày tới (từ hôm nay D đến D + {n_days}): `{as_of.isoformat()}` đến `{e_d}`"
            )

    # Check if question mentions Tet or lunar dates
    q_low = question.lower()
    if cal is not None and ("tết" in q_low or "tet" in q_low or "âm" in q_low or "tháng chạp" in q_low or "tháng giêng" in q_low):
        for y in (as_of.year - 1, as_of.year):
            if f"tet_{y}" in w:
                t_s, t_e = w[f"tet_{y}"]
                pt_s, pt_e = w[f"truoc_tet_{y}"]
                lines.append(
                    f"- Dịp Tết / Mùa Tết năm {y} (23 tháng Chạp đến mùng 10 Tết): `{t_s}` đến `{t_e}` (Kỳ 'trước Tết {y}' cùng số ngày: `{pt_s}` đến `{pt_e}`)"
                )

    return "\n".join(lines)
