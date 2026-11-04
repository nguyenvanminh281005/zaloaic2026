import duckdb

from src.ingest import BusinessDatabase
from src.planner import build_business_system_prompt, render_observations
from src.schema import build_schema_profile
from src.tools import ToolBox


def test_business_context_toc_and_selected_section_tool():
    readme = """# Cửa hàng

Tổng quan nội bộ.

## Quy ước doanh thu
Doanh thu tính theo tiền thực nhận.

### Đơn hợp lệ
Loại đơn đã hủy.

## Ca làm
Ca sáng bắt đầu lúc 8 giờ.
"""
    db = BusinessDatabase(
        business_id="fixture",
        conn=duckdb.connect(":memory:"),
        readme_text=readme,
    )
    try:
        profile = build_schema_profile(db)
        prompt = build_business_system_prompt("", profile)
        assert profile.business_context_toc == [
            "Cửa hàng",
            "Cửa hàng > Quy ước doanh thu",
            "Cửa hàng > Quy ước doanh thu > Đơn hợp lệ",
            "Cửa hàng > Ca làm",
        ]
        assert "Cửa hàng > Quy ước doanh thu" in prompt
        assert "Doanh thu tính theo tiền thực nhận" not in prompt
        assert "với đúng tên mục để đọc nội dung" in prompt

        toolbox = ToolBox(db, profile)
        result = toolbox.call("read_business_context", "Cửa hàng > Quy ước doanh thu")
        assert result == {
            "ok": True,
            "business_id": "fixture",
            "section": "Cửa hàng > Quy ước doanh thu",
            "content": "Doanh thu tính theo tiền thực nhận.\n\n### Đơn hợp lệ\nLoại đơn đã hủy.",
        }

        child = toolbox.call("read_business_context", "Cửa hàng > Quy ước doanh thu > Đơn hợp lệ")
        assert child["content"] == "Loại đơn đã hủy."
    finally:
        db.close()


def test_business_context_observations_are_not_cut_at_regular_lookup_limit():
    content = "x" * 2000
    rendered = render_observations([
        {
            "tool": "read_business_context",
            "arg": "Cửa hàng > Quy ước",
            "result": {"ok": True, "content": content},
        }
    ])
    assert content in rendered
    assert "cắt bớt" not in rendered
