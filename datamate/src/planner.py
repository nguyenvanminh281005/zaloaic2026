from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from src.schema import BusinessSchemaProfile, match_question_entities
from src.temporal import SolarLunarCalendar, build_temporal_cheat_sheet


class QueryPlan(BaseModel):
    tables_needed: List[str] = Field(
        default_factory=list,
        description="Danh sách các bảng DuckDB cần truy vấn (ví dụ: ['don_hang', 'chi_tiet_don']).",
    )
    sql_template_id: Literal[
        "T1_DOANH_THU_SO_DON",
        "T1B_TONG_SO_LUONG_BAN",
        "T2_XEP_HANG_BAN_CHAY_TOP_K",
        "T3_TI_LE_PHAN_TRAM_TANG_TRUONG",
        "T4_CONG_NO_KHACH_HANG",
        "T5_NHAP_HANG_TON_KHO_GIA_VON",
        "T6_GIA_BAN_LICH_SU_GIA",
        "T7_UNANSWERABLE",
        "T8_CUSTOM_SQL",
    ] = Field(
        default="T8_CUSTOM_SQL",
        description="Chọn mẫu cú pháp SQL chuẩn từ SQL Cookbook phù hợp nhất với câu hỏi.",
    )
    reasoning: str = Field(
        description="Tóm tắt kế hoạch cực ngắn gọn trong 1 câu (dưới 25 từ): chọn bảng, cột, điều kiện lọc ngày và trạng thái."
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
IV. QUY TRÌNH LẬP KẾ HOẠCH & THỰC THI (PLAN-THEN-EXECUTE)
====================================================================
1. **Bước 1 — Lập Plan (`tables_needed`, `sql_template_id`, `reasoning`):**
   - Xác định câu hỏi cần những bảng nào trong Mục II (`tables_needed`).
   - Chọn mẫu cú pháp chuẩn trong Mục III (`sql_template_id`).
   - Kiểm tra xem dữ liệu shop có đủ trả lời không (`decision="unanswerable"` chỉ khi kỳ hỏi nằm hoàn toàn ngoài khoảng ngày dữ liệu của shop hoặc thiếu hoàn toàn cột thông tin).
2. **Bước 2 — Điền Tham Số vào SQL (`sql_query`):**
   - Bám sát thiết kế cú pháp của DuckDB SQL, không tự bịa hàm lạ.
   - Với `number` / `percent` / `string` / `date` / `boolean`: câu lệnh `sql_query` chỉ trả về **1 dòng, 1 cột**.
   - Với `list` (Top K): trả về **1 cột** có `ORDER BY <tiêu_chí> DESC, <mã_hoặc_tên> ASC LIMIT K`.
   - Với `table`: cột đầu là tên đối tượng, các cột sau là số đo theo đúng thứ tự câu hỏi nêu.
3. **Bước 3 — Trả về duy nhất 1 JSON object khớp với schema `QueryPlan`.**"""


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

Hãy lập kế hoạch (`tables_needed`, `sql_template_id`, `reasoning`) và sinh câu lệnh `sql_query` trong JSON `QueryPlan`."""


def build_repair_user_prompt(
    original_plan: QueryPlan,
    sql_error: Optional[str] = None,
    empty_or_null_observation: Optional[str] = None,
) -> str:
    """Build a ReAct Observation / Repair prompt when:
    (a) DuckDB raises a SQL execution error, OR
    (b) The executed SQL returned 0 rows / NULL / unexpected shape.
    """
    if sql_error:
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
1. Điều kiện lọc tên mặt hàng / hoạt chất / khách hàng / trạng thái trong `WHERE` có khớp với các giá trị thực tế trong Mục II và mục FUZZY ENTITY LINKING không?
2. Tên bảng và cột ngày có đúng định dạng `YYYY-MM-DD` (nằm trong `Khoảng: min .. max` của bảng) không?
3. Nếu bạn tìm được cách sửa điều kiện `WHERE` / `JOIN`, hãy viết lại `sql_query` (không dùng `COALESCE(..., 0)`). Nếu vẫn không chắc chắn hoặc không tìm thấy dữ liệu khớp, hãy đặt `decision="abstain"`, `answer_type="abstain"` để bảo toàn điểm PA (0 điểm thay vì bị trừ -1 điểm)."""

    return f"""Câu lệnh SQL ở bước trước của bạn:

```sql
{original_plan.sql_query}
```

{feedback}"""


def parse_query_plan_json(raw_text: Optional[str]) -> Optional[QueryPlan]:
    """Robustly parse a QueryPlan JSON response from the LLM."""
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
        return QueryPlan.model_validate(data)
    except Exception:
        return None
