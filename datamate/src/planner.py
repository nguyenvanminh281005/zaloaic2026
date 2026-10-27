from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from src.schema import BusinessSchemaProfile, match_question_entities
from src.temporal import SolarLunarCalendar, build_temporal_cheat_sheet
from src.tools import TOOL_SPECS


TemplateId = Literal[
    "T1_DOANH_THU_SO_DON",
    "T1B_TONG_SO_LUONG_BAN",
    "T2_XEP_HANG_BAN_CHAY_TOP_K",
    "T3_TI_LE_PHAN_TRAM_TANG_TRUONG",
    "T4_CONG_NO_KHACH_HANG",
    "T5_NHAP_HANG_TON_KHO_GIA_VON",
    "T6_GIA_BAN_LICH_SU_GIA",
    "T7_UNANSWERABLE",
    "T8_CUSTOM_SQL",
]

AnswerType = Literal[
    "number",
    "percent",
    "string",
    "date",
    "boolean",
    "list",
    "table",
    "unanswerable",
    "abstain",
]

ToolName = Literal["resolve_entity", "resolve_time", "distinct_values", "join_path", "describe_table"]

MAX_TOOL_CALLS = 8


class ToolCall(BaseModel):
    tool: ToolName
    arg: str = Field(description="Đối số duy nhất của tool (xem mô tả tool trong Mục IV).")


class ToolPlan(BaseModel):
    """Bước 1 (machine plan): chọn mẫu + liệt kê các tool call cần chạy trước khi viết SQL."""

    sql_template_id: TemplateId = Field(default="T8_CUSTOM_SQL")
    answer_type: AnswerType
    tables_needed: List[str] = Field(default_factory=list, description="Tên bảng DuckDB chính xác trong Mục II.")
    tool_calls: List[ToolCall] = Field(
        default_factory=list,
        description="Tối đa 8 tool call: mỗi thực thể -> resolve_entity, mỗi mốc thời gian -> resolve_time, "
        "mỗi cặp bảng cần JOIN -> join_path, cột trạng thái cần lọc -> distinct_values.",
    )


class JoinSpec(BaseModel):
    on: str = Field(description="Điều kiện JOIN dạng 'bang_a.cot = bang_b.cot' lấy từ kết quả join_path.")


class FilterSpec(BaseModel):
    column: str = Field(description="Cột dạng 'bang.cot' (tên bảng đầy đủ, không dùng alias).")
    op: Literal["=", "!=", "IN", "NOT IN", "LIKE", "NOT LIKE", "BETWEEN", ">", ">=", "<", "<="]
    value: str = Field(description="Giá trị chính xác lấy từ observation; BETWEEN viết 'start..end'; IN viết 'a|b|c'.")
    source: Literal["resolve_entity", "resolve_time", "distinct_values", "rulebook", "question"]


class QueryPlan(BaseModel):
    """Bước 2 (machine plan): đặc tả truy vấn có cấu trúc + SQL. Mọi slot được kiểm tra tự động với schema."""
    # Field order = decoding order: plan slots and SQL first, decision/confidence last.
    tables_needed: List[str] = Field(default_factory=list)
    sql_template_id: TemplateId = Field(default="T8_CUSTOM_SQL")
    answer_type: AnswerType = Field(description="Kiểu dữ liệu trả về đúng theo quy định của cuộc thi.")
    joins: List[JoinSpec] = Field(default_factory=list)
    filters: List[FilterSpec] = Field(default_factory=list)
    measure: Optional[str] = Field(
        default=None,
        description="Biểu thức SQL của đại lượng cần tính, vd 'SUM(ct.so_luong * ct.don_gia) / NULLIF(SUM(ct.so_luong), 0)'.",
    )
    group_by: List[str] = Field(default_factory=list, description="Các cột 'bang.cot' để GROUP BY.")
    order_by: List[str] = Field(default_factory=list, description="vd ['SUM(so_luong) DESC', 'bang.ma_hang ASC'].")
    limit: Optional[int] = None
    sql_query: Optional[str] = Field(
        default=None,
        description="Câu lệnh SELECT DuckDB duy nhất hiện thực đúng joins/filters/measure ở trên. Với xếp hạng luôn kèm ORDER BY tie-breaker theo mã tăng dần.",
    )
    verification_sql: Optional[str] = Field(
        default=None,
        description="Câu lệnh SELECT DuckDB kiểm tra chéo (tuỳ chọn).",
    )
    round_money_to_int: bool = Field(
        default=False,
        description="Đặt True nếu kết quả là số tiền VND hoặc trung bình một khoản tiền VND (cần làm tròn về đồng).",
    )
    month_only_date: bool = Field(
        default=False,
        description="Đặt True nếu answer_type='date' và câu hỏi hỏi về một tháng ('YYYY-MM').",
    )
    # Optional with default "answer": a *required* trailing enum makes guided decoding force a value
    # the model never intended to write (observed: it always picked "unanswerable").
    decision: Literal["answer", "unanswerable", "abstain"] = Field(
        default="answer",
        description="Chọn 'unanswerable' CHỈ KHI dữ liệu shop hoàn toàn không có thông tin câu hỏi cần hoặc kỳ hỏi nằm hoàn toàn ngoài khoảng ngày có dữ liệu của shop. Chọn 'abstain' nếu mơ hồ."
    )
    unanswerable_reason: Optional[str] = Field(
        default=None,
        description="Lý do ngắn gọn bằng tiếng Việt nếu decision='unanswerable'.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="high",
        description="Độ tự tin vào câu lệnh SQL và kết quả.",
    )


SQL_COOKBOOK_TEMPLATES = r"""
====================================================================
III. BỘ MẪU CÚ PHÁP DUCKDB SQL CHUẨN (SQL COOKBOOK — BÁM SÁT RULEBOOK)
====================================================================
Khi lập kế hoạch (`QueryPlan`), hãy chọn 1 `sql_template_id` dưới đây và điền đúng tên bảng, tên cột của shop:

1. `[T1_DOANH_THU_SO_DON]` — **Tính Doanh Thu / Số Đơn Hợp Lệ (§1):**
   - **Luật:** Bỏ đơn `huỷ` và đơn `trả hàng` (kể cả trả 1 phần thì bỏ cả đơn!). Đơn `đang giao` vẫn tính. Doanh thu = tổng thành tiền các dòng hàng (đã trừ giảm giá dòng; KHÔNG trừ giảm giá cả đơn/voucher, KHÔNG cộng VAT, KHÔNG gồm phí giao hàng). Không dùng `COALESCE(..., 0)` bọc ngoài `SUM` để phát hiện trường hợp lọc 0 dòng (`NULL`).
   - **Lưu ý đếm số đơn có doanh thu $\ge X$ trên bảng chi tiết nhiều dòng/đơn:** Phải `GROUP BY "<ma_don>" HAVING SUM("<thanh_tien>") >= X` rồi đếm số đơn (không được lọc `WHERE "<thanh_tien>" >= X` trên từng dòng lẻ!).
   - **Mẫu SQL (1 bảng phẳng):**
     ```sql
     SELECT SUM("thanh_tien") AS doanh_thu
     FROM "<bang_ban_hang>"
     WHERE "<cot_ngay>" BETWEEN '<start_date>' AND '<end_date>'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%huỷ%'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%hủy%'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%trả%'
     ```
   - **Mẫu SQL (2 bảng `don_hang` + `chi_tiet_don`):**
     ```sql
     SELECT SUM(ct."thanh_tien") AS doanh_thu
     FROM "<bang_chi_tiet_don>" ct
     JOIN "<bang_don_hang>" d ON ct."<ma_don>" = d."<ma_don>"
      WHERE SUBSTR(CAST(d."<ngay_dat>" AS VARCHAR), 1, 10) BETWEEN '<start_date>' AND '<end_date>'
        AND LOWER(d."<trang_thai>") NOT LIKE '%huỷ%'
        AND LOWER(d."<trang_thai>") NOT LIKE '%hủy%'
        AND LOWER(d."<trang_thai>") NOT LIKE '%trả%'
      ```

1B. `[T1B_TONG_SO_LUONG_BAN]` — **Tính Tổng Số Lượng Bán Của Mặt Hàng (§3):**
   - **CẢNH BÁO QUAN TRỌNG:** Khi câu hỏi hỏi **"bán được mấy ly / mấy đĩa / mấy kg / mấy hộp / mấy viên / bao nhiêu cái / tổng số lượng bán"**, TUYỆT ĐỐI KHÔNG dùng `SUM("thanh_tien")` (đó là doanh thu tiền!). Bắt buộc dùng `SUM("<so_luong>")` (hoặc `SUM("<so_luong_quy_doi>")` nếu bán nhiều đơn vị tính) và **BẮT BUỘC có điều kiện lọc mặt hàng** trong `WHERE` (theo `ma_sp` hoặc `ten_sp` khớp trong mục FUZZY ENTITY LINKING), bỏ đơn huỷ và đơn trả hàng:
     ```sql
     SELECT SUM("<so_luong>") AS tong_so_luong
     FROM "<bang_ban_hang>"
     WHERE SUBSTR(CAST("<cot_ngay>" AS VARCHAR), 1, 10) BETWEEN '<start_date>' AND '<end_date>'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%huỷ%'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%hủy%'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%trả%'
       AND "<ten_sp>" = '<ten_mat_hang_khop_fuzzy>'
     ```

2. `[T2_XEP_HANG_BAN_CHAY_TOP_K]` — **Xếp Hạng Mặt Hàng Bán Chạy Nhất & Mặt Hàng Bị Ế (§3 & §9):**
   - **Luật Bán chạy:** Xếp theo **tổng số lượng quy về đơn vị cơ bản** giảm dần (`DESC`), bỏ đơn huỷ/trả, bỏ dòng `'Phí phục vụ'`. Khi bằng nhau, bắt buộc xếp theo **mã tăng dần (`ASC`)** (không có mã thì theo tên `ASC`).
   - **Mẫu SQL (khi có sẵn cột số lượng quy đổi hoặc bảng quy đổi):**
     ```sql
     SELECT "<ten_sp>"
     FROM "<bang_ban_hang>"
     WHERE SUBSTR(CAST("<cot_ngay>" AS VARCHAR), 1, 10) BETWEEN '<start_date>' AND '<end_date>'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%huỷ%'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%hủy%'
       AND LOWER("<cot_trang_thai>") NOT LIKE '%trả%'
       AND LOWER("<ten_sp>") NOT LIKE '%phí phục vụ%'
     GROUP BY "<ma_sp>", "<ten_sp>"
     ORDER BY SUM("<so_luong_quy_doi>") DESC, "<ma_sp>" ASC
     LIMIT <K>
     ```
   - **Luật Mặt hàng bị ế ("không bán được / bị ế trong kỳ"):** Phải lấy từ bảng danh mục mặt hàng (`san_pham` / `mat_hang` / `dm_hang`, chỉ lấy hàng đang kinh doanh nếu có cột trạng thái và bỏ `'Phí phục vụ'`) trừ đi (`NOT IN`) các mặt hàng có phát sinh bán hợp lệ (không huỷ, không trả) trong kỳ đó!

3. `[T3_TI_LE_PHAN_TRAM_TANG_TRUONG]` — **Tỉ Lệ Đơn Huỷ / Tỉ Trọng / Tăng Trưởng Phần Trăm (§1 & §9):**
   - **Phân biệt rõ SỐ ĐƠN HUỶ vs TỈ LỆ ĐƠN HUỶ:**
     + Nếu câu hỏi hỏi **"có mấy đơn huỷ / bao nhiêu đơn ở trạng thái huỷ"** (KHÔNG có chữ `tỉ lệ` hay `%`): dùng `COUNT(DISTINCT "<ma_don>")` với `WHERE LOWER("<trang_thai>") LIKE '%hủy%' OR LOWER("<trang_thai>") LIKE '%huỷ%'` và đặt `answer_type="number"`.
     + Nếu câu hỏi hỏi **"tỉ lệ đơn huỷ (%)"**: Mẫu số là **MỌI ĐƠN ĐẶT TRONG KỲ** (mọi trạng thái: hoàn thành, huỷ, trả hàng, đang giao). Kết quả ở thang `0..100`, làm tròn 2 chữ số thập phân, `answer_type="percent"`:
     ```sql
     SELECT ROUND(
       COUNT(DISTINCT CASE WHEN LOWER("<trang_thai>") LIKE '%huỷ%' OR LOWER("<trang_thai>") LIKE '%hủy%' THEN "<ma_don>" END) * 100.0
       / NULLIF(COUNT(DISTINCT "<ma_don>"), 0),
       2
     ) AS ti_le_huy
     FROM "<bang_don_hang>"
     WHERE SUBSTR(CAST("<ngay_dat>" AS VARCHAR), 1, 10) BETWEEN '<start_date>' AND '<end_date>'
     ```
   - **Luật Phần trăm tăng trưởng:** `ROUND((ky_nay - ky_truoc) * 100.0 / NULLIF(ky_truoc, 0), 2)`.

4. `[T4_CONG_NO_KHACH_HANG]` — **Công Nợ Tính Đến Hết Ngày X (§4):**
   - **Luật:** Đơn tính vào nợ = đơn **không huỷ** (`đơn trả hàng vẫn tính` nếu còn nợ). Bỏ đơn COD và đơn sàn TMĐT. Tính mọi đơn đặt từ đầu dữ liệu đến hết ngày X, trừ các khoản thanh toán có ngày thu $\le$ ngày X. Chỉ cộng các đơn có `con_no > 0`.
   - **Lưu ý tính số ngày quá hạn trong DuckDB:** TUYỆT ĐỐI KHÔNG dùng hàm `julianday(...)` của SQLite! Trong DuckDB, dùng `DATEDIFF('day', CAST(SUBSTR(CAST("<cot_ngay>" AS VARCHAR), 1, 10) AS DATE), CAST('<as_of_date>' AS DATE))`.

5. `[T5_NHAP_HANG_TON_KHO_GIA_VON]` — **Nhập Hàng, Giá Nhập Bình Quân, Lãi Gộp (§5):**
   - **Giá nhập bình quân tháng:** `SUM(so_luong_nhap * don_gia_nhap) / NULLIF(SUM(so_luong_nhap), 0)` của các phiếu nhập trong tháng (bỏ phiếu huỷ), làm tròn về đồng (`ROUND(..., 0)`).
   - **Lãi gộp:** Doanh thu (§1) trừ `SUM(so_luong_ban * gia_von_ghi_tren_dong_ban)`.

6. `[T6_GIA_BAN_LICH_SU_GIA]` — **Giá Bán Mặt Hàng X Ngày D (§5):**
   - Đơn giá ghi trên dòng bán X của các đơn đặt ngày D cho 1 đơn vị cơ bản (trước chiết khấu dòng, tính cả đơn huỷ/trả), hoặc tra bảng lịch sử giá tại ngày D.
"""


def build_business_system_prompt(
    rulebook_text: str,
    schema_profile: BusinessSchemaProfile,
) -> str:
    """Build the shared System + Business Schema + SQL Cookbook Prefix prompt.
    Cached once per business_id via vLLM Automatic Prefix Caching (APC).
    """
    tool_specs = "\n".join(f"- `{name}(arg)`: {desc}" for name, desc in TOOL_SPECS.items())
    return f"""Bạn là chuyên gia phân tích dữ liệu và lập kế hoạch truy vấn DuckDB SQL (ReAct SQL Planner) cho cuộc thi DataMate (Zalo AI Challenge).
Mục tiêu tối thượng: Tối đa hoá điểm **Penalized Accuracy (PA)**, trong đó Trả lời Đúng = +1, Bỏ trống (`abstain`) = 0, Trả lời Sai = -1.

====================================================================
I. BỘ LUẬT MẶC ĐỊNH CỦA BỘ DỮ LIỆU (`rulebook.md`)
====================================================================
{rulebook_text}

====================================================================
II. THÔNG TIN CỬA HÀNG & SCHEMA DUCKDB (`{schema_profile.business_id}`)
====================================================================
{schema_profile.schema_prompt_block}
{SQL_COOKBOOK_TEMPLATES}
====================================================================
IV. QUY TRÌNH TOOL-CALLING (PLAN -> TOOLS -> SQL -> VALIDATE)
====================================================================
Bạn KHÔNG viết kế hoạch bằng văn xuôi. Kế hoạch là JSON để máy thực thi và kiểm tra.

**Tool có sẵn (chạy tất định trên DuckDB của shop, mỗi tool nhận đúng 1 chuỗi `arg`):**
{tool_specs}

1. **Bước 1 — `ToolPlan`:** chọn `sql_template_id`, `answer_type`, `tables_needed` và liệt kê `tool_calls`:
   - Mỗi thực thể nêu trong câu hỏi (mặt hàng, khách, NCC, nhóm hàng, đơn vị tính...) -> 1 `resolve_entity`.
   - Mỗi mốc/kỳ thời gian -> 1 `resolve_time` (KHÔNG tự tính ngày).
   - Mỗi cặp bảng cần JOIN -> 1 `join_path`; cột trạng thái/kênh cần lọc -> `distinct_values`.
2. **Bước 2 — `QueryPlan`:** sau khi nhận OBSERVATIONS, điền các slot `joins`, `filters`, `measure`, `group_by`, `order_by`, `limit` rồi viết `sql_query` hiện thực ĐÚNG các slot đó:
   - Chỉ dùng tên bảng/cột có trong Mục II và giá trị lọc xuất hiện trong OBSERVATIONS.
   - Nếu bảng cần lọc KHÔNG có cột tên (vd bảng chi tiết chỉ có `ma_hang`), phải lọc bằng `code` trong `keys` của `resolve_entity` (cột có trong `also_in`), KHÔNG so tên với cột mã.
   - Với `number` / `percent` / `string` / `date` / `boolean`: `sql_query` chỉ trả về **1 dòng, 1 cột**.
   - Với `list` (Top K): trả về **1 cột** có `ORDER BY <tiêu_chí> DESC, <mã_hoặc_tên> ASC LIMIT K`.
   - Với `table`: cột đầu là tên đối tượng, các cột sau là số đo theo đúng thứ tự câu hỏi nêu.
   - `decision="unanswerable"` chỉ khi kỳ hỏi nằm hoàn toàn ngoài khoảng ngày dữ liệu của shop hoặc thiếu hoàn toàn cột thông tin.
3. **Bước 3 — Validate:** hệ thống kiểm tra slot + SQL (bảng/cột tồn tại, giá trị lọc có trong DB) và chạy SQL; nếu có lỗi bạn sẽ nhận OBSERVATION để sửa `QueryPlan`.
Mỗi bước chỉ trả về duy nhất 1 JSON object đúng schema được yêu cầu."""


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

Bước 1: trả về JSON `ToolPlan` (sql_template_id, answer_type, tables_needed, tool_calls). Chưa viết SQL."""


def build_observation_user_prompt(observations: Sequence[Dict[str, Any]], max_chars_per_obs: int = 1800) -> str:
    """Render tool results (ReAct Observations) for Step 2."""
    lines: List[str] = []
    for i, ob in enumerate(observations, 1):
        body = json.dumps(ob["result"], ensure_ascii=False)
        if len(body) > max_chars_per_obs:
            body = body[:max_chars_per_obs] + "...(cắt bớt)"
        lines.append(f"[{i}] {ob['tool']}({json.dumps(ob['arg'], ensure_ascii=False)}) -> {body}")
    obs_block = "\n".join(lines) if lines else "(không có tool call nào)"
    return f"""### OBSERVATIONS (kết quả tool, tất định từ DuckDB)
{obs_block}

Bước 2: trả về JSON `QueryPlan`. Điền `joins`/`filters`/`measure`/`group_by`/`order_by`/`limit` từ OBSERVATIONS rồi viết `sql_query` hiện thực đúng các slot đó."""


def build_repair_user_prompt(
    original_plan: QueryPlan,
    sql_error: Optional[str] = None,
    empty_or_null_observation: Optional[str] = None,
    plan_issues: Optional[Sequence[str]] = None,
    extra_observations: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Build a ReAct Observation / Repair prompt when:
    (a) the deterministic plan checker found issues (unknown column, filter value not in DB, ...), OR
    (b) DuckDB raises a SQL execution error, OR
    (c) the executed SQL returned 0 rows / NULL / unexpected shape.
    """
    if plan_issues:
        issue_lines = "\n".join(f"- {it}" for it in plan_issues)
        feedback = f"""**Quan sát (Observation) — Bộ kiểm tra plan phát hiện lỗi (SQL CHƯA được chạy):**
{issue_lines}
Hãy sửa `filters`/`joins` và `sql_query` cho khớp đúng schema và giá trị thực tế, rồi trả về JSON `QueryPlan`."""
    elif sql_error:
        feedback = f"""**Quan sát (Observation) — Lỗi thực thi DuckDB:**
```text
{sql_error}
```
Hãy kiểm tra lại đúng tên bảng, tên cột và kiểu dữ liệu trong Mục II (Schema DuckDB), sửa lại `sql_query` và trả về JSON `QueryPlan`."""
    else:
        feedback = f"""**Quan sát (Observation) — Kết quả chạy SQL trả về Rỗng / NULL / 0 dòng khớp:**
```text
{empty_or_null_observation}
```
Hãy kiểm tra kỹ:
1. Điều kiện lọc tên mặt hàng / hoạt chất / khách hàng / trạng thái trong `WHERE` có khớp với giá trị trong OBSERVATIONS không? Bảng chỉ có cột mã thì phải lọc bằng `code`.
2. Tên bảng và cột ngày có đúng định dạng `YYYY-MM-DD` (nằm trong `Khoảng: min .. max` của bảng) không?
3. Nếu bạn tìm được cách sửa điều kiện `WHERE` / `JOIN`, hãy viết lại `sql_query` (không dùng `COALESCE(..., 0)`). Nếu vẫn không chắc chắn hoặc không tìm thấy dữ liệu khớp, hãy đặt `decision="abstain"`, `answer_type="abstain"` để bảo toàn điểm PA (0 điểm thay vì bị trừ -1 điểm)."""

    extra = ""
    if extra_observations:
        extra = "\n\n" + build_observation_user_prompt(extra_observations).split("\n\nBước 2")[0].replace(
            "### OBSERVATIONS", "### OBSERVATIONS BỔ SUNG"
        )

    return f"""Câu lệnh SQL ở bước trước của bạn:

```sql
{original_plan.sql_query}
```

{feedback}{extra}"""


def parse_tool_plan_json(raw_text: Optional[str]) -> Optional[ToolPlan]:
    data = _extract_json_object(raw_text)
    if data is None:
        return None
    try:
        plan = ToolPlan.model_validate(data)
    except Exception:
        return None
    plan.tool_calls = plan.tool_calls[:MAX_TOOL_CALLS]
    return plan


def _extract_json_object(raw_text: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    s = raw_text.strip()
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
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def parse_query_plan_json(raw_text: Optional[str]) -> Optional[QueryPlan]:
    """Robustly parse a QueryPlan JSON response from the LLM."""
    data = _extract_json_object(raw_text)
    if data is None:
        return None
    try:
        return QueryPlan.model_validate(data)
    except Exception:
        return None
