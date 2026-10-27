from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from src.schema import BusinessSchemaProfile, match_question_entities
from src.temporal import SolarLunarCalendar, build_temporal_cheat_sheet


class QueryPlan(BaseModel):
    reasoning: str = Field(
        description="Phân tích từng bước: (1) Áp dụng luật nào trong rulebook và README của shop; (2) Chọn bảng/cột nào; (3) Lọc đơn hợp lệ (bỏ huỷ/trả) và khoảng ngày ISO ra sao."
    )
    decision: Literal["answer", "unanswerable", "abstain"] = Field(
        description="Chọn 'unanswerable' CHỈ KHI dữ liệu shop hoàn toàn không có thông tin câu hỏi cần hoặc kỳ hỏi nằm hoàn toàn ngoài khoảng ngày có dữ liệu của shop. Chọn 'abstain' nếu mơ hồ."
    )
    unanswerable_reason: Optional[str] = Field(
        default=None,
        description="Lý do ngắn gọn bằng tiếng Việt nếu decision='unanswerable'.",
    )
    answer_type: Literal[
        "number",
        "percent",
        "string",
        "date",
        "boolean",
        "list",
        "table",
        "unanswerable",
        "abstain",
    ] = Field(description="Kiểu dữ liệu trả về đúng theo quy định của cuộc thi.")
    round_money_to_int: bool = Field(
        default=False,
        description="Đặt True nếu kết quả là số tiền VND hoặc trung bình một khoản tiền VND (cần làm tròn về đồng).",
    )
    month_only_date: bool = Field(
        default=False,
        description="Đặt True nếu answer_type='date' và câu hỏi hỏi về một tháng ('YYYY-MM').",
    )
    sql_query: Optional[str] = Field(
        default=None,
        description="Câu lệnh SELECT DuckDB duy nhất để lấy kết quả chính. Với xếp hạng luôn kèm ORDER BY tie-breaker theo mã tăng dần.",
    )
    verification_sql: Optional[str] = Field(
        default=None,
        description="Câu lệnh SELECT DuckDB kiểm tra chéo (tuỳ chọn).",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="high",
        description="Độ tự tin vào câu lệnh SQL và kết quả.",
    )


def build_business_system_prompt(
    rulebook_text: str,
    schema_profile: BusinessSchemaProfile,
) -> str:
    """Build the shared System + Business Schema Prefix prompt.
    Because all questions for the same business_id share this exact prefix,
    vLLM Automatic Prefix Caching (APC) computes KV cache for this block only ONCE per business!
    """
    return f"""Bạn là chuyên gia phân tích dữ liệu và viết truy vấn DuckDB SQL chính xác tuyệt đối cho cuộc thi DataMate (Zalo AI Challenge).
Mục tiêu tối thượng: Tối đa hoá điểm **Penalized Accuracy (PA)**, trong đó Trả lời Đúng = +1, Bỏ trống (`abstain`) = 0, Trả lời Sai = -1.

====================================================================
I. BỘ LUẬT MẶC ĐỊNH CỦA BỘ DỮ LIỆU (`rulebook.md`)
====================================================================
{rulebook_text}

====================================================================
II. THÔNG TIN CỬA HÀNG & SCHEMA DUCKDB (`{schema_profile.business_id}`)
====================================================================
{schema_profile.schema_prompt_block}

====================================================================
III. NGUYÊN TẮC VIẾT DUCKDB SQL BẮT BUỘC
====================================================================
1. **Chỉ dùng bảng và cột có thật** trong Mục II ở trên. Luôn đặt tên bảng/cột trong dấu ngoặc kép `"..."` nếu cần an toàn.
2. **Lọc ngày `as_of_date`:** Mọi bản ghi phát sinh sau `as_of_date` coi như chưa xảy ra (trừ trạng thái huỷ/trả hàng của đơn lấy theo trạng thái ghi trên đơn).
3. **Đơn hợp lệ tính vào Doanh Thu / Số Đơn / Bán Chạy (§1 & §3):**
   - Bỏ các đơn có trạng thái **huỷ** và các đơn có **trả hàng** (kể cả chỉ trả một phần thì bỏ cả đơn). Đơn đang giao vẫn tính.
   - Riêng khi tính **Tỉ lệ đơn huỷ trong kỳ**: mẫu số là **mọi đơn đặt trong kỳ** (mọi trạng thái: hoàn thành, huỷ, trả hàng, đang giao).
4. **Xếp hạng & Tie-breaking (§3 & §9):**
   - Bán chạy / bán nhiều nhất = xếp theo tổng số lượng quy về **đơn vị cơ bản** giảm dần (`DESC`).
   - Khi bằng nhau ở tiêu chí câu hỏi: luôn `ORDER BY <tiêu_chí> DESC, <cột_mã> ASC` (nếu bảng không có cột mã thì theo `<cột_tên> ASC`).
   - Dòng `Phí phục vụ` không phải mặt hàng (không xếp hạng, không đếm mặt hàng), nhưng vẫn tính vào doanh thu.
5. **Định dạng kết quả đầu ra:**
   - `number` / `percent`: Chỉ SELECT 1 dòng, 1 cột chứa giá trị số (phần trăm ở thang 0..100, ví dụ `12.45` cho `12,45%`). Không làm tròn ở bước trung gian; chỉ làm tròn ở kết quả cuối.
   - `string`: Chỉ SELECT 1 dòng, 1 cột chứa đúng tên (hoặc mã) nguyên bản trong DB.
   - `list`: Nếu là danh sách đối tượng (Top K), SELECT 1 cột với `LIMIT K`. Nếu là danh sách nhiều số theo câu hỏi (ví dụ `[số đơn vị lớn, số đơn vị cơ bản lẻ]`), SELECT 1 dòng gồm các cột tương ứng theo đúng thứ tự câu hỏi nêu.
   - `table`: SELECT cột đầu là tên đối tượng, các cột sau là số đo theo đúng thứ tự câu hỏi nêu.
   - `unanswerable`: Chỉ chọn `decision="unanswerable"` khi kỳ hỏi nằm **hoàn toàn** ngoài khoảng ngày có dữ liệu của shop, hoặc shop hoàn toàn không có bảng/cột lưu thông tin câu hỏi cần.
6. **Định dạng trả lời:** Trả về duy nhất 1 JSON object khớp với schema `QueryPlan`."""


def build_question_user_prompt(
    question_record: Dict[str, Any],
    schema_profile: BusinessSchemaProfile,
    cal: Optional[SolarLunarCalendar] = None,
) -> str:
    """Build the per-question user prompt containing resolved dates and fuzzy-matched DB entities."""
    question_text = question_record.get("question", "")
    as_of_date = question_record.get("as_of_date", "")

    temporal_block = build_temporal_cheat_sheet(question_text, as_of_date, cal)
    entity_block = match_question_entities(question_text, schema_profile)

    return f"""### CÂU HỎI CẦN TRẢ LỜI
- **ID câu hỏi:** `{question_record.get("id", "")}`
- **Ngày hỏi (`as_of_date`):** `{as_of_date}`
- **Nội dung câu hỏi:** "{question_text}"

### BẢNG QUY ĐỔI THỜI GIAN TƯƠNG ĐỐI (ĐÃ TÍNH SẴN THEO `as_of_date` = `{as_of_date}`)
{temporal_block}

### CÁC GIÁ TRỊ TRONG DB KHỚP VỚI TỪ KHOÁ TRONG CÂU HỎI (FUZZY ENTITY LINKING)
{entity_block}

Hãy phân tích kỹ câu hỏi theo đúng Rulebook và Schema của `{schema_profile.business_id}`, sau đó trả về JSON `QueryPlan`."""


def build_repair_user_prompt(
    original_plan: QueryPlan,
    sql_error: str,
) -> str:
    """Build a 1-shot repair prompt when DuckDB raises a Binder/Catalog/Parser error."""
    return f"""Câu lệnh SQL bạn vừa sinh bị lỗi khi chạy trên DuckDB:

```sql
{original_plan.sql_query}
```

**Thông báo lỗi từ DuckDB:**
```text
{sql_error}
```

Hãy kiểm tra lại đúng tên bảng, tên cột và kiểu dữ liệu trong Mục II (Schema DuckDB), sửa lại câu lệnh `sql_query` và trả về JSON `QueryPlan` đã sửa. Nếu không thể sửa chính xác, hãy đặt `decision="abstain"`."""


def parse_query_plan_json(raw_text: Optional[str]) -> Optional[QueryPlan]:
    """Robustly parse a QueryPlan JSON response from the LLM."""
    if not raw_text:
        return None
    s = raw_text.strip()
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    else:
        first_brace = s.find("{")
        last_brace = s.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            s = s[first_brace : last_brace + 1]

    try:
        data = json.loads(s)
        return QueryPlan.model_validate(data)
    except Exception:
        return None
