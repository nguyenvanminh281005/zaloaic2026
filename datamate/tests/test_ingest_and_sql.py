from __future__ import annotations

from pathlib import Path

from src.ingest import ingest_business, parse_clean_number, parse_vietnamese_date
from src.schema import build_schema_profile, match_question_entities
from src.sql_guard import validate_readonly_sql


def test_parse_vietnamese_date_and_number() -> None:
    assert parse_vietnamese_date("1 thg 6 2025") == "2025-06-01"
    assert parse_vietnamese_date("14/07/2025") == "2025-07-14"
    assert parse_vietnamese_date("15/08", fallback_year=2026) == "2026-08-15"
    assert parse_clean_number("560,000") == 560000
    assert parse_clean_number("1.250.000 đ") == 1250000


def test_sql_guard() -> None:
    ok, sql = validate_readonly_sql("```sql\nSELECT SUM(thanh_tien) FROM ban_hang;\n```")
    assert ok
    assert sql == "SELECT SUM(thanh_tien) FROM ban_hang"

    ok_bad, _ = validate_readonly_sql("DROP TABLE ban_hang")
    assert not ok_bad

    ok_copy, _ = validate_readonly_sql("COPY ban_hang TO '/tmp/x.csv'")
    assert not ok_copy


def test_ingest_and_entity_linking_biz_101() -> None:
    biz_dir = Path("../data/datamate/train/data/biz_101")
    if not biz_dir.exists():
        return
    db = ingest_business(biz_dir)
    try:
        assert "ban_hang" in db.tables
        profile = build_schema_profile(db)
        matched = match_question_entities("Tuần rồi bán được bao nhiêu lốc Sting dâu 330ml?", profile)
        assert "Sting dâu 330ml" in matched
    finally:
        db.close()
