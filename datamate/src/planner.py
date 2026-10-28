from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from src.query_tool import Step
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
    "T8_CUSTOM",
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

ToolName = Literal["resolve_entity", "resolve_time", "distinct_values", "join_path", "describe_table", "rulebook"]

MAX_LOOKUPS = 8
MAX_STEPS = 8


class ToolCall(BaseModel):
    tool: ToolName
    arg: str = Field(description="Đối số duy nhất của tool tra cứu (xem Mục IV).")


class AgentTurn(BaseModel):
    """Một lượt của agent (machine plan). Field order = decoding order: type -> lookups -> steps -> source.
    The agent never writes SQL: `steps` are tool calls whose arguments are compiled to SQL by the system.
    """

    template_id: TemplateId = Field(default="T8_CUSTOM")
    answer_type: AnswerType
    lookups: List[ToolCall] = Field(
        default_factory=list,
        description="Tool tra cứu cần chạy (thực thể, thời gian, join, giá trị cột). Kết quả trả về ở lượt sau.",
    )
    steps: List[Step] = Field(
        default_factory=list,
        description="Các tool call `query`/`compute` để tính đáp án. Để trống nếu cần chờ kết quả lookups.",
    )
    answer_source: List[str] = Field(
        default_factory=list,
        description="Nguồn đáp án: ['q1'] (cả bảng kết quả), ['q1.cot'] (1 cột), ['c1'] (kết quả compute), "
        "hoặc nhiều tham chiếu vô hướng cho list nhiều số. Trống = step cuối.",
    )
    month_only_date: bool = Field(default=False, description="True nếu answer_type='date' và câu hỏi hỏi về một tháng.")
    unanswerable_reason: Optional[str] = Field(default=None, description="Lý do ngắn nếu answer_type='unanswerable'.")


TOOL_RECIPES = r"""
====================================================================
III. CÔNG THỨC GỌI TOOL `query` / `compute` (BÁM SÁT RULEBOOK)
====================================================================
Bạn KHÔNG viết SQL. Bạn gọi tool bằng tham số JSON, hệ thống tự sinh SQL, kiểm tra và chạy.

**Tool `query`** (mỗi step: `{"id": "q1", "tool": "query", ...}`):
- `source`: bảng gốc (hoặc id step query trước để truy vấn tiếp trên kết quả của nó).
- KHÔNG cần viết `joins`: chỉ cần ghi đúng `bang.cot` của bảng chứa cột đó (vd ngày đặt ở bảng đơn, thành tiền ở bảng chi tiết,
  nhóm hàng ở bảng danh mục), hệ thống tự nối theo khoá đã kiểm chứng (chiều nhiều-1) và chặn phép tính bị nhân dòng.
  Nên đặt `source` = bảng chi tiết nhất chứa cột cần cộng (vd bảng chi tiết đơn khi tính doanh thu).
- `filters`: `{"column": "bang.cot", "op": ..., "value"/"values"/"step": ...}`. op:
  `=` `!=` `>` `>=` `<` `<=` (value) · `between` (values=[start,end], gồm 2 đầu) · `in` `not_in` (values) ·
  `contains_any` `not_contains_any` (values, không phân biệt hoa thường, tự khớp `hủy`/`huỷ`) ·
  `is_null` `not_null` · `in_step` `not_in_step` (step = id step query, so với cột đầu của step đó).
  Cột có thể bọc hàm `date(...)`, `month(...)` (YYYY-MM), `year(...)`, `hour(...)` (0-23), `weekday(...)` (1=Thứ Hai..7=CN).
- `group_by`: danh sách cột (cùng cú pháp). Cột kết quả mang tên cột gốc (vd `ma_hang`, `month_thoi_gian`).
- `metrics`: `{"name": "ten_ket_qua", "agg": ..., "column": "bang.cot", "op": "*", "column2": "bang.cot2", "where": [filters]}`.
  agg: `sum` `count` (không column = đếm dòng) `count_distinct` `avg` `min` `max` · `weighted_avg` (column = giá trị, column2 = trọng số) ·
  `value` (lấy giá trị cột, vd tên hàng theo mã). `op`+`column2` tính `column op column2` trước khi tổng hợp (vd so_luong * don_gia).
  `where` = tổng hợp có điều kiện riêng cho metric đó.
- `having`: filters trên tên metric (vd `{"column": "doanh_thu", "op": ">=", "value": "1000000"}`).
- `order_by`: `[{"key": "ten_metric", "desc": true}]`; hệ thống tự thêm tie-break theo mã tăng dần. `limit`: K.

**Tool `compute`** (`{"id": "c1", "tool": "compute", "op": ..., "a": ..., "b": ...}`), a/b = `"q1.ten_metric"`, `"c1"` hoặc số:
`add` `sub` `mul` `div` · `pct` = a*100/b · `pct_change` = (a-b)*100/b · `floordiv` `mod` (vd quy đổi thùng + lẻ).

**Thời gian:** luôn lấy start/end từ OBSERVATIONS `resolve_time` (không tự tính ngày). Ca sáng/ca chiều: filter
`{"column": "hour(<bang_don>.<cot_gio_tao>)", "op": "between", "values": ["14", "21"]}` (sáng 6-13, chiều 14-21) cùng với filter kỳ.
"Ngày/tháng nào ... nhất": group_by `date(...)`/`month(...)`, order_by metric desc, limit 1, `answer_source: ["q1.date_<cot>"]`.
Chuỗi nhiều tháng "từ cũ đến mới": group_by `month(...)`, order_by `{"key": "month_<cot>", "desc": false}`, answer_type list, `answer_source: ["q1.<metric>"]`.
**Lọc đơn hợp lệ (§1):** `{"column": "<bang_don>.<trang_thai>", "op": "not_contains_any", "values": ["hủy", "trả"]}`
(xem `distinct_values` để chắc giá trị trạng thái). Lọc kỳ: `{"column": "<bang>.<cot_ngay>", "op": "between", "values": [start, end]}` lấy từ `resolve_time`.

0. Giá trị trung bình một đơn: q1 group_by mã đơn + metric doanh thu; q2 `source: "q1"` metric `avg` của doanh thu.
   Tỉ trọng / phần trăm của một phần: q1 phần, q2 toàn bộ, c1 `pct` a=q1.x b=q2.x (answer_type percent).
1. `[T1_DOANH_THU_SO_DON]` Doanh thu / số đơn hợp lệ: metric `{"name": "doanh_thu", "agg": "sum", "column": "<chi_tiet>.thanh_tien"}`
   hoặc `{"name": "so_don", "agg": "count_distinct", "column": "<don>.ma_don"}` + filter đơn hợp lệ + filter kỳ.
   Đếm số đơn có doanh thu ≥ X: q1 group_by mã đơn, metric doanh thu, having ≥ X; q2 `source: "q1"`, metric `count`.
1B. `[T1B_TONG_SO_LUONG_BAN]` "bán được mấy ly/kg/hộp": `sum` cột số lượng (quy đổi nếu có), BẮT BUỘC filter mặt hàng (mã từ resolve_entity), KHÔNG dùng thành tiền.
2. `[T2_XEP_HANG_BAN_CHAY_TOP_K]` Bán chạy: group_by mã hàng, metrics `[{"name": "ten", "agg": "value", "column": "<ct>.ten_hang"}, {"name": "sl", "agg": "sum", "column": "<ct>.so_luong_quy_doi"}]`,
   order_by sl desc, limit K, filter bỏ `Phí phục vụ`; `answer_source: ["q1.ten"]`. Mặt hàng ế: q1 = mã hàng có bán hợp lệ trong kỳ; q2 = mã hàng đã bán trước kỳ với filter `not_in_step` q1.
3. `[T3_TI_LE_PHAN_TRAM_TANG_TRUONG]` Tỉ lệ huỷ: q1 CHỈ filter kỳ (KHÔNG filter trạng thái), metrics `huy` = count_distinct mã đơn với where `contains_any ["hủy"]`,
   `tong` = count_distinct mã đơn; c1 `pct` a=q1.huy b=q1.tong.
   Tăng trưởng: q1 kỳ này, q2 kỳ trước, c1 `pct_change` a=q1.x b=q2.x. Chênh lệch số: `sub`. "Có mấy đơn huỷ" (không hỏi %) = count_distinct, answer_type number.
4. `[T4_CONG_NO_KHACH_HANG]` Công nợ đến hết ngày X: mọi đơn TỪ ĐẦU DỮ LIỆU (filter ngày `<=` X, không lọc từ đầu tháng); chỉ bỏ đơn huỷ
   (đơn trả hàng VẪN tính); bỏ đơn COD và sàn TMĐT (`not_in` giá trị COD); KHÔNG loại đơn ghi nợ. Tổng phải trả trừ các khoản trả có ngày ≤ X;
   chỉ cộng đơn còn nợ > 0 (group_by mã đơn + having, rồi sum trên step đó). Số khách còn nợ: group_by mã khách + having > 0, q2 count.
5. `[T5_NHAP_HANG_TON_KHO_GIA_VON]` Giá nhập bình quân tháng: `weighted_avg` column=đơn giá nhập, column2=số lượng nhập, bỏ phiếu huỷ, filter mã hàng.
   Lãi gộp: doanh thu − sum(so_luong op `*` gia_von trên dòng bán).
5B. Số ĐỢT giao trong kỳ: q1 source bảng giao hàng, filter ngày giao, group_by [mã đơn, cột lần/lượt giao]; q2 `source: "q1"` metric `count`.
6. `[T6_GIA_BAN_LICH_SU_GIA]` Giá bán X ngày D: đơn giá trên dòng bán X của đơn đặt ngày D (tính cả đơn huỷ/trả) — metric `max`/`value` cột đơn giá.
"""


def build_business_system_prompt(
    rulebook_text: str,
    schema_profile: BusinessSchemaProfile,
) -> str:
    """Build the shared System + Business Schema + Tool recipes prefix prompt.
    Cached once per business_id via vLLM Automatic Prefix Caching (APC).
    """
    tool_specs = "\n".join(f"- `{name}(arg)`: {desc}" for name, desc in TOOL_SPECS.items())
    return f"""Bạn là agent phân tích dữ liệu (ReAct tool-calling) cho cuộc thi DataMate (Zalo AI Challenge).
Mục tiêu tối thượng: Tối đa hoá điểm **Penalized Accuracy (PA)**, trong đó Trả lời Đúng = +1, Bỏ trống (`abstain`) = 0, Trả lời Sai = -1.

====================================================================
I. BỘ LUẬT MẶC ĐỊNH CỦA BỘ DỮ LIỆU (`rulebook.md`)
====================================================================
{rulebook_text}

====================================================================
II. THÔNG TIN CỬA HÀNG & SCHEMA DUCKDB (`{schema_profile.business_id}`)
====================================================================
{schema_profile.schema_prompt_block}
{TOOL_RECIPES}
====================================================================
IV. QUY TRÌNH (MỖI LƯỢT TRẢ VỀ 1 JSON `AgentTurn`)
====================================================================
**Tool tra cứu (`lookups`, mỗi tool nhận 1 chuỗi `arg`):**
{tool_specs}

1. Hệ thống đã tự chạy sẵn `resolve_time` (mọi cụm thời gian), `resolve_entity` (thực thể nêu trong câu hỏi) và
   `distinct_values` (cột trạng thái) — kết quả ở OBSERVATIONS. Chỉ gọi thêm `lookups` khi còn thiếu thông tin.
2. Gọi `steps` (query/compute) ngay và chọn `answer_source`.
   - Chỉ dùng tên bảng/cột có trong Mục II và giá trị lọc xuất hiện trong OBSERVATIONS.
   - Bảng cần lọc KHÔNG có cột tên (vd chỉ có `ma_hang`) thì lọc bằng `code` trong `keys` của `resolve_entity`.
   - number/percent/string/date/boolean: nguồn đáp án phải ra đúng 1 dòng 1 giá trị. list: 1 cột theo đúng thứ tự. table: cột đầu là tên đối tượng.
   - `answer_type="unanswerable"` chỉ khi kỳ hỏi nằm hoàn toàn ngoài khoảng ngày dữ liệu của shop hoặc shop không ghi loại thông tin cần.
3. Hệ thống chạy tool và trả kết quả (tối đa 10 dòng đầu mỗi bảng; các step sau vẫn dùng toàn bộ kết quả).
   Nếu có lỗi bạn nhận LOG LỖI và phải gọi lại `steps` đã sửa."""


def build_question_user_prompt(
    question_record: Dict[str, Any],
    schema_profile: BusinessSchemaProfile,
    cal: Optional[SolarLunarCalendar] = None,
    observations: Optional[Sequence[Dict[str, Any]]] = None,
    rules_text: str = "",
) -> str:
    """Build the per-question user prompt: question, resolved dates, fuzzy-matched entities and the
    accumulated lookup observations (scratchpad), so the context stays bounded across turns."""
    question_text = question_record.get("question", "")
    as_of_date = question_record.get("as_of_date", "")

    temporal_block = build_temporal_cheat_sheet(question_text, as_of_date, cal)
    entity_block = match_question_entities(question_text, schema_profile)

    prompt = f"""### CÂU HỎI CẦN TRẢ LỜI
- **ID câu hỏi:** `{question_record.get("id", "")}`
- **Ngày hỏi (`as_of_date`):** `{as_of_date}`
- **Nội dung câu hỏi:** "{question_text}"

### BẢNG QUY ĐỔI THỜI GIAN TƯƠNG ĐỐI (ĐÃ TÍNH SẴN THEO `as_of_date` = `{as_of_date}`)
{temporal_block}

### CÁC GIÁ TRỊ TRONG DB KHỚP VỚI TỪ KHOÁ TRONG CÂU HỎI (FUZZY ENTITY LINKING)
{entity_block}
"""
    if rules_text:
        prompt += (
            "\n### LUẬT RULEBOOK ÁP DỤNG CHO CÂU HỎI NÀY (tra từ `rulebook.md`; BẮT BUỘC theo đúng định nghĩa, "
            "tiêu chí xếp hạng, thứ tự và làm tròn dưới đây)\n" + rules_text + "\n"
        )
    prompt += "\n" + render_observations(observations or [])
    prompt += "\n\nTrả về JSON `AgentTurn`: gọi `steps` (query/compute) và chọn `answer_source` (chỉ thêm `lookups` nếu còn thiếu thông tin)."
    return prompt


def render_observations(observations: Sequence[Dict[str, Any]], max_chars_per_obs: int = 1500) -> str:
    lines: List[str] = []
    for i, ob in enumerate(observations, 1):
        body = json.dumps(ob["result"], ensure_ascii=False, default=str)
        if len(body) > max_chars_per_obs:
            body = body[:max_chars_per_obs] + "...(cắt bớt)"
        lines.append(f"[{i}] {ob['tool']}({json.dumps(ob['arg'], ensure_ascii=False)}) -> {body}")
    return "### OBSERVATIONS (kết quả tool tra cứu)\n" + ("\n".join(lines) if lines else "(chưa có)")


_ERROR_HINTS = [
    ("Các cột:", "Cột nằm ở bảng khác: ghi đúng 'bang_chua_cot.cot' (xem Mục II), hệ thống tự nối bảng."),
    ("cần ghi rõ", "Luôn ghi cột dạng 'bang.cot' với tên bảng đầy đủ trong Mục II."),
    ("Kết quả = 0", "Đối chiếu giá trị lọc với OBSERVATIONS (distinct_values/resolve_entity) và kỳ resolve_time; tỉ lệ thì không lọc trạng thái ở filters."),
    ("cần đúng 1 dòng", "Đáp án 1 số thì nguồn phải ra 1 dòng: bỏ group_by, hoặc thêm step query source=<step> để count/sum."),
    ("Nguồn đáp án", "answer_type phải khớp hình dạng kết quả: nhiều giá trị theo thứ tự -> 'list'; 1 giá trị -> bỏ group_by/limit 1."),
    ("bị nhân", "Đặt source = bảng chứa cột cần cộng; bảng còn lại chỉ dùng để lọc."),
]


def build_feedback_user_prompt(
    error_log: Sequence[str],
    step_previews: Sequence[Dict[str, Any]],
    attempt: int,
    max_retries: int,
) -> str:
    """Retry prompt: the execution error log + targeted fix hints + preview of whatever steps did run."""
    errs = "\n".join(f"- {e}" for e in error_log)
    hints = [h for key, h in _ERROR_HINTS if any(key in e for e in error_log)]
    if hints:
        errs += "\n\n### GỢI Ý SỬA\n" + "\n".join(f"- {h}" for h in dict.fromkeys(hints))
    preview = json.dumps(list(step_previews), ensure_ascii=False, default=str)
    if len(preview) > 4000:
        preview = preview[:4000] + "...(cắt bớt)"
    return f"""### LOG LỖI THỰC THI TOOL (lần thử lại {attempt}/{max_retries})
{errs}

### KẾT QUẢ CÁC STEP (tối đa 10 dòng đầu mỗi step)
{preview}

Hãy sửa đúng chỗ lỗi trong tham số các tool call và trả về JSON `AgentTurn` mới với đầy đủ `steps` (không viết SQL)."""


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


def parse_agent_turn(raw_text: Optional[str]) -> Optional[AgentTurn]:
    data = _extract_json_object(raw_text)
    if data is None:
        return None
    try:
        turn = AgentTurn.model_validate(data)
    except Exception:
        return None
    turn.lookups = turn.lookups[:MAX_LOOKUPS]
    turn.steps = turn.steps[:MAX_STEPS]
    return turn
