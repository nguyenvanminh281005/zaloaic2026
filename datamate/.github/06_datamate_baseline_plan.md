# DataMate — Mô tả hệ thống hiện tại (v2.0, cập nhật theo source `src/` ngày 2026-10-30)

> **Mục tiêu:** agent offline, tuân thủ luật thi, trả lời câu hỏi tiếng Việt đời thường trên dữ liệu CSV/XLSX/SQLite "bẩn" của từng cửa hàng và ghi `/result/submission.jsonl`.
>
> **Triết lý cốt lõi:** tối đa **Penalized Accuracy ($\text{PA} = \frac{\text{Correct} - \text{Wrong}}{N}$)**: sai bị $-1$, `abstain` được $0$. Mọi phần xác định được (chuẩn hoá câu hỏi, giải kỳ thời gian, liên kết thực thể, nối bảng, sinh SQL, kiểm tra luật rulebook, định dạng đáp án) đều làm bằng Python. LLM **không viết SQL**: nó chỉ điền tham số JSON cho các tool, hệ thống tự biên dịch thành SQL có tham số, chạy, kiểm tra, rồi trả lỗi về cho LLM sửa.

> [!NOTE]
> Bản v1.0 của file này mô tả kế hoạch ban đầu (LLM sinh `sql_query` + `verification_sql` qua schema `QueryPlan`, sửa lỗi 1 lần). Hệ thống hiện tại đã chuyển sang **ReAct tool-calling agent**: LLM sinh `AgentTurn` (tool `query`/`compute`) hoặc `AtomicTurn` (tool nguyên tử), có vòng phản hồi lỗi tối đa `max_retries` lần, cùng một lớp guard + auto-repair theo rulebook. Schema `QueryPlan` và `verification_sql` không còn trong code.

---

## 1. Ràng buộc cuộc thi & cách hệ thống đáp ứng

| Ràng buộc | Quy định | Hiện trạng trong code |
|---|---|---|
| **Offline** | Không API, không mạng (`--network none`). | Weights nằm trong `models/`, được `COPY` vào image (`Dockerfile`). Lúc suy luận chỉ dùng vLLM/Transformers cục bộ. (Các script sinh dữ liệu SFT có gọi OpenRouter, nhưng chỉ chạy lúc phát triển, không nằm trong `predict.sh`.) |
| **Ngân sách tham số** | **≤ 15B** tổng mọi model dùng khi suy luận. | Một LLM duy nhất `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` (AWQ 4-bit, **14.77B**) + LoRA tuỳ chọn. Bộ truy hồi là RapidFuzz + BM25 (0 tham số). `verify_model_parameter_budget` (`src/llm.py`) chặn khi `declared_params > 15_000_000_000`. |
| **Hạn phát hành model** | Trước 2026-10-01, giấy phép mở. | Qwen2.5-Coder-14B-Instruct-AWQ (Apache-2.0). |
| **Phần cứng & thời gian** | Server 2 × RTX 5090 (64 GB), ≤ 6 giờ. Máy dev 1 × RTX 5060 Ti 16 GB (Blackwell `sm_120`). | `detect_hardware_profile` tự chọn profile `local_16gb` / `server_64gb` / `cpu_only` (Mục 2). Câu hỏi được nhóm theo `business_id` và sinh theo batch trong vLLM với Prefix Caching. |
| **Tái lập** | $\lvert \text{PA}_{\text{uploaded}} - \text{PA}_{\text{re-run}} \rvert \le 0.03$. | Greedy (`temperature=0`, `top_p=1`, `seed=42`), giữ TP=1 cho AWQ ở cả hai máy, sắp xếp business/câu hỏi cố định, tie-break `ORDER BY ... , mã ASC` do compiler tự thêm. `predict.sh` đặt `PYTHONHASHSEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. |
| **Hệ thống file** | `/data` chỉ đọc, `/result` ghi được. | DuckDB in-memory, không ghi vào `/data`. Mỗi dòng đáp án được `flush` + `fsync` ngay (`append_submission_line`), log từng câu ở `/result/logs/<id>.json`. |

---

## 2. Model & profile phần cứng (`src/llm.py`, `configs/baseline.yaml`)

### Cấu hình đang dùng (`configs/baseline.yaml`)

```yaml
model_path: "models/Qwen2.5-Coder-14B-Instruct-AWQ"
lora_path: "models/datamate-qwen-lora"   # adapter riêng cho model này, chỉ nạp nếu thư mục tồn tại
declared_params: 14770000000
seed: 42
sql_timeout_seconds: 10.0
hardware_profile: null                    # null = tự phát hiện
max_retries: 1                            # số lần phản hồi lỗi tối đa mỗi câu
rulebook_mode: "full_retrieve"            # full | full_retrieve | retrieve
tool_mode: "query"                        # query | atomic
```

Có thể ghi đè bằng biến môi trường: `DATAMATE_MODEL_PATH`, `DATAMATE_LORA_PATH`, `DATAMATE_HW_PROFILE`, `DATAMATE_RULEBOOK_MODE`, `DATAMATE_TOOL_MODE`, `DATAMATE_ALLOW_DRY_RUN`.

### Profile phần cứng (giá trị thực trong code)

| Profile | Điều kiện | TP | `gpu_memory_utilization` | `max_model_len` | `max_num_seqs` (= batch câu hỏi) | `max_num_batched_tokens` | `enforce_eager` |
|---|---|---|---|---|---|---|---|
| `server_64gb` | VRAM ≥ 26 GB trên GPU đầu tiên | 1 | 0.90 | 24576 | 64 | 8192 | False |
| `local_16gb` | ≥ 1 GPU còn lại | 1 | 0.90 | 16384 | 8 | 4096 | True |
| `cpu_only` | không có GPU | 1 | — | 4096 | 1 | 4096 | — |

### Backend LLM (`LocalLLMEngine`)
1. **vLLM** (chính): `enable_prefix_caching=True`, LoRA qua `LoRARequest` nếu có. JSON có ràng buộc bằng `StructuredOutputsParams(json=schema)` (vLLM ≥ 0.26), nếu không có thì dùng `GuidedDecodingParams`. Schema JSON chính là `AgentTurn` / `AtomicTurn` của Pydantic.
2. **Transformers** (dự phòng): greedy, không ràng buộc JSON.
3. **dry_run**: mọi câu `abstain`. Chỉ được bật khi đặt `DATAMATE_ALLOW_DRY_RUN=1`; nếu không, việc không nạp được model sẽ gây `RuntimeError` (tránh nộp nhầm bài PA = 0).

Prompt dài hơn `max_model_len - max_tokens - 64` token bị cắt: giữ nửa đầu (system) và nửa cuối (câu hỏi + ngữ cảnh gần nhất). Trước `import vllm`, module này `dlopen` sẵn `libcudart`/`libnvrtc` CUDA 13 (wheel vLLM cần) và đặt `VLLM_USE_FLASHINFER_SAMPLER=0`, `TORCH_CUDA_ARCH_LIST=12.0` cho Blackwell.

`sample_plans.py` dùng tham số `sampling` của `generate_structured_batch` (temperature/top_p/top_k/seed cho từng hội thoại) để lấy mẫu nhiều plan.

---

## 3. Kiến trúc end-to-end

```mermaid
flowchart TD
    A["/data: rulebook.md, calendar.csv, questions.jsonl, data/biz_id/*"] --> B["ingest.py: đọc CSV/XLSX/SQLite, làm sạch, gộp file tách, DuckDB in-memory"]
    B --> C["schema.py: schema prompt + value index (RapidFuzz) + khoảng ngày"]
    A --> R["rules.py + rulebook_index.py: tách rulebook thành rule unit, BM25"]
    C --> S["System prompt / business (rulebook + schema + công thức tool), cache bằng APC"]
    R --> S
    Q["Câu hỏi"] --> N["question_normalizer.py: sửa Telex / viết tắt"]
    N --> T["time_resolver.py: kỳ thời gian (start/end) + kỳ so sánh"]
    N --> L["Lookup tự động: resolve_entity, distinct_values cột trạng thái, luật rulebook liên quan"]
    T --> O{"Mọi kỳ nằm ngoài dữ liệu?"}
    O -- "có" --> U["unanswerable"]
    O -- "không" --> P["LLM (vLLM guided JSON): AgentTurn / AtomicTurn"]
    L --> P
    S --> P
    P --> K{"Loại lượt"}
    K -- "abstain / unanswerable" --> F
    K -- "chỉ lookups" --> X["ToolBox chạy lookup -> OBSERVATIONS"] --> P
    K -- "có steps" --> RP["plan_repair.py: tự sửa lỗi plan có 1 cách đọc đúng"]
    RP --> E["query_tool.py: biên dịch -> SQL có tham số -> sql_guard -> executor (timeout 10s)<br/>(atomic_tools.py: temp table mỗi step, chạy thẳng trên conn)"]
    E --> W["Sửa khách lẻ (walk-in) và chạy lại"]
    W --> G["Guard: lỗi chạy + semantic issues + date issues + result issues"]
    G -- "có lỗi, còn lượt thử" --> FB["Feedback prompt: LOG LỖI + gợi ý + preview step"] --> P
    G -- "có lỗi, hết lượt thử" --> AB["abstain"]
    G -- "không lỗi" --> AN["answer.py: định dạng + chặn sai hình dạng; = 0 thì thử lại 1 lần"]
    AN --> F["submission.jsonl (fsync từng dòng) + logs/{id}.json"]
    U --> F
    AB --> F
```

---

## 4. Chi tiết từng module

### 4.1. Đọc & làm sạch dữ liệu (`src/ingest.py`)

`ingest_business(biz_dir)` → `BusinessDatabase(business_id, conn, tables: {name: TableMetadata}, readme_text)`.

- **CSV** (`read_csv_robust`): thử nhiều encoding và dấu phân cách.
- **XLSX** (`read_excel_sheets`): đọc mọi sheet; file bị cắt cụt thì giải nén luồng và parse XML thủ công (`_recover_truncated_xlsx_sheets`). Các sheet cùng bộ cột (vd sheet theo tháng) gộp thành một bảng, sheet khác tên thành bảng `<file>_<sheet>`.
- **SQLite** (`read_sqlite_robust`): file hỏng thì đọc thẳng các trang B-tree (`_read_sqlite_btree_records`).
- **Phát hiện header / bỏ dòng thừa** (`_rows_to_dataframe`, `_is_summary_or_repeated_header_row`): bỏ banner tiêu đề, dòng tổng cộng giữa bảng và cuối bảng, header lặp lại (§8).
- **`clean_dataframe`**: tên cột về snake_case (giữ ánh xạ ngược sang header gốc), forward-fill cột cấp đơn khi mã đơn bị gộp ô, bỏ dòng trùng y hệt trong cùng đơn (§8), chuẩn hoá số (`'1.250.000 đ'`, `'1tr090'`, `'29k'`, `'611 nghìn'`, `'2 viên'`) và ngày (`dd/mm/yyyy`, serial Excel, năm suy ra từ tên file/sheet), chuẩn hoá trạng thái về `'Đã hủy'` / `'Đã trả hàng'`.
- **Gộp file tách** (`_group_split_table_name`): `SoBanHang_1`, `BanHang_T10_2025`… gộp thành một bảng; bỏ dòng trùng giữa các phần.
- **Hậu xử lý trên cả business:**
  - `_propagate_partial_returns`: đơn có trả hàng (kể cả trả một phần) được gắn trạng thái `'Đã trả hàng'` (§1).
  - `_split_return_lines`: dòng số lượng âm (trả hàng ghi tay) chuyển sang bảng `<table>_dong_tra_hang`, để đơn không bị tính vào kỳ của ngày trả.
  - `_canonicalize_spellings`: các tên chỉ khác hoa/thường, khoảng trắng, vị trí dấu thanh hoặc thiếu dấu được gộp về một cách viết, ưu tiên cách viết trong bảng danh mục (§8).

### 4.2. Schema profile & liên kết thực thể (`src/schema.py`)

`build_schema_profile(db)` → `BusinessSchemaProfile`:
- `schema_prompt_block`: mỗi bảng gồm cột, header gốc, kiểu, giá trị mẫu, khoảng ngày `min..max` của cột ngày (dùng ngày kết thúc trong README nếu dữ liệu dừng sớm hơn), toàn bộ giá trị của cột ít giá trị (≤ 15 giá trị: trạng thái, phương thức thanh toán, đơn vị…).
- `value_entries`: chỉ mục giá trị text của cột có ≤ 5000 giá trị khác nhau (tên hàng, mã, khách, nhóm, hoạt chất…), lưu cả dạng `norm_lower` (giữ dấu) và `norm_ascii` (bỏ dấu).
- `low_cardinality_values`, `min_max_dates`: dùng cho `status_columns()` và để biết khoảng ngày của dữ liệu.
- `match_question_entities`: khối "FUZZY ENTITY LINKING" trong user prompt.

### 4.3. Chuẩn hoá câu hỏi (`src/question_normalizer.py`)

- `normalize_question(q, keep_words)`: sửa Telex sót (`thangs`→`tháng`, `tawng`→`tăng`, `ddeems`→`đếm`) và viết tắt (`dthu`, `bn`, `bnhiu`, `đc`, `z`). Các từ có trong tên hàng/khách của shop (`name_words`) không bị coi là Telex ("bếp gas", "INSEE Power-S").
- Câu đã chuẩn hoá được hiển thị cho LLM cạnh câu gốc, và là đầu vào của mọi lookup/guard (`_QuestionState.q_text`). Dữ liệu trong DB không bị sửa.
- `fold_question`: câu đã chuẩn hoá, bỏ dấu, viết thường. Đây là dạng duy nhất mà các regex guard đọc.

### 4.4. Thời gian (`src/time_resolver.py`, `src/temporal.py`)

> [!IMPORTANT]
> LLM không tự tính ngày. Mọi kỳ được giải trước khi lập plan, ghi vào khối **KỲ THỜI GIAN CỦA CÂU HỎI**. Plan dùng ngày nằm ngoài các kỳ này sẽ bị trả về sửa.

- `normalize_time_text` → `extract_time_phrases` → `resolve_time_phrase`: hiểu các cách viết tự do như `th1/2026`, `T11/2025`, `th 12/25`, `tháng ni`, `Th2, th3, th4/2026`, "từ đầu tháng này đến hết hôm nay", "3 tháng liền nhau kết thúc ở tháng 6/2025", câu về hạn dùng (`forward=True`).
- `question_periods`: mọi kỳ trong câu kèm các kỳ so sánh suy ra (cùng kỳ năm trước, tháng liền trước, "tháng này so với tháng trước" lấy cùng số ngày). Kỳ so sánh neo vào kỳ **chính** (kỳ đầu tiên), không neo vào `as_of_date`.
- `dates_outside_periods`: tìm các ngày trong plan nằm ngoài mọi kỳ đã giải (`2000-01-01`, mốc "từ đầu dữ liệu" của công nợ, luôn được phép).
- `temporal.py`: `SolarLunarCalendar` đọc `calendar.csv`, cho cửa sổ Tết (23 tháng Chạp → mùng 10 Giêng), cửa sổ trước Tết, tháng/quý không ghi năm (§2). `build_temporal_cheat_sheet` chỉ được đưa vào prompt khi còn kỳ chưa giải. Nếu mọi kỳ đã giải thì chỉ hiện `as_of_date`, tránh việc model tự lọc theo tháng của hôm nay.

### 4.5. Rulebook (`src/rules.py`, `src/rulebook_index.py`)

- `load_rulebook_text` đọc `rulebook.md` của split đang chạy (public/private có thể thêm luật).
- `RulebookIndex` tách markdown (`##`, `###`, dòng bảng `| key | value |`, bullet, đoạn văn) thành `RuleUnit`, không phụ thuộc vào nội dung cụ thể của rulebook:
  - `core_ids()`: phần mở đầu, §1 (đơn hợp lệ, doanh thu), §8 (quy ước file), §9 (định dạng, làm tròn, thứ tự, tie-break).
  - `industry_ids(profile_text)`: các tiểu mục §6 của ngành, nhận diện từ từ vựng trong README, header và tên hàng của shop. Luật của ngành khác bị loại khỏi phần truy hồi.
  - `question_rule_ids(q)`: các dòng có cụm khoá xuất hiện trong câu (placeholder `N`, `X`, `<đơn vị>` khớp với từ bất kỳ) cộng BM25 trên unigram/bigram âm tiết. `output_rule_ids(q)` thêm luật về hình dạng đáp án (thứ tự list, cột của bảng, làm tròn).
  - `lookup(arg)`: phục vụ tool `rulebook`.
- `rulebook_mode`:
  - `full`: toàn bộ rulebook trong system prompt (đây là định dạng prompt lúc SFT).
  - `full_retrieve` (mặc định): như `full`, thêm khối **LUẬT RULEBOOK ÁP DỤNG** riêng cho từng câu trong user prompt.
  - `retrieve`: system prompt chỉ giữ luật core + luật ngành (~1.5k token thay vì ~6k), các luật khác được truy hồi theo từng câu.

### 4.6. Tool tra cứu (`src/tools.py` — `ToolBox`)

Mỗi tool nhận một chuỗi `arg` và trả dict `{"ok": ..., ...}`; mọi exception đều được bắt bên trong tool.

| Tool | Chức năng |
|---|---|
| `resolve_entity` | Khớp cụm từ với giá trị trong DB: khớp chính xác (100), khớp sau khi bỏ dấu (97), hoặc fuzzy `token_sort_ratio` / `partial_ratio` (≥ 70). Trả tối đa 5 giá trị kèm `found_in`, mã khoá cùng dòng (`keys`, chỉ khi giá trị ứng với ≤ 3 mã) và các bảng khác chứa mã đó (`also_in`). |
| `resolve_time` | Giải một cụm thời gian thành start/end theo §2. |
| `distinct_values` | Top 10 giá trị của `bang.cot` kèm số dòng. |
| `join_path` | Điều kiện JOIN đã kiểm chứng giữa 2 bảng, nối trực tiếp hoặc qua 1 bảng trung gian (`find_direct_joins`: cột dạng mã có giá trị trùng nhau, tên cột được phép khác nhau). |
| `describe_table` | Cột, header, kiểu dữ liệu và 3 dòng mẫu. |
| `rulebook` | Các dòng luật khớp nhất với một khái niệm. |

Lookup tự động trước lượt LLM đầu tiên: `auto_entity_mentions` (tối đa 3 giá trị DB xuất hiện nguyên văn hoặc gần đúng trong câu, giá trị dài trước) và `distinct_values` cho tối đa 4 cột trạng thái.

### 4.7. Định dạng lượt agent (`src/planner.py`)

**`AgentTurn`** (khi `tool_mode=query`). Thứ tự field cũng là thứ tự model sinh ra:

```python
class AgentTurn(BaseModel):
    template_id: TemplateId = "T8_CUSTOM"     # T1..T8: nhãn loại câu hỏi (doanh thu, top-K, %, công nợ, nhập/tồn, giá, unanswerable)
    answer_type: Literal["number","percent","string","date","boolean","list","table","unanswerable","abstain"]
    time_periods: List[PeriodDecl]            # khai báo kỳ TRƯỚC steps (chép từ khối KỲ THỜI GIAN)
    lookups: List[ToolCall] = []              # ≤ 8
    steps: List[Step]                         # bắt buộc (có thể là []); ≤ 8 step query/compute
    answer_source: List[str] = []             # ['q1'], ['q1.cot'], ['c1'], hoặc nhiều tham chiếu
    month_only_date: bool = False
    unanswerable_reason: Optional[str] = None
```

`steps` không có giá trị mặc định là có chủ ý: khi lấy mẫu, nếu field này có mặc định thì guided decoding đôi khi bỏ qua `steps` và nhảy thẳng tới `answer_source` (10% số plan lấy mẫu).

**`AtomicTurn`** (khi `tool_mode=atomic`): giống `AgentTurn` nhưng `steps: List[AtomicStep]` (≤ 16), không có `template_id`.

**System prompt cho mỗi business** (`build_business_system_prompt`, được prefix cache): quy trình làm việc 6 bước (xác định yêu cầu → thu thập căn cứ → lập kế hoạch → thực thi → kiểm chứng → kết thúc, gồm khi nào dùng `unanswerable` và khi nào `abstain`), rulebook (Mục I), schema (Mục II), công thức gọi tool theo template (Mục III: `TOOL_RECIPES` hoặc `ATOMIC_RECIPES` + `tool_catalog()`), quy trình lượt và danh sách tool tra cứu (Mục IV).

**User prompt cho mỗi câu** (`build_question_user_prompt`): ID, `as_of_date`, câu gốc và câu đã chuẩn hoá, khối KỲ THỜI GIAN CỦA CÂU HỎI, bảng quy đổi thời gian tương đối (chỉ khi còn kỳ chưa giải), khối entity fuzzy, luật rulebook áp dụng, OBSERVATIONS (mỗi observation cắt ở 1500 ký tự).

**Feedback prompt** (`build_feedback_user_prompt`): LOG LỖI, **GỢI Ý SỬA** chọn theo từ khoá trong lỗi (`_ERROR_HINTS` / `_ATOMIC_ERROR_HINTS`) và preview kết quả các step (≤ 4000 ký tự). Ngữ cảnh luôn giới hạn ở `system + user(câu hỏi + observations) [+ assistant(lượt lỗi gần nhất) + user(feedback)]`.

### 4.8. Tool `query` / `compute` và trình biên dịch (`src/query_tool.py`)

- **`query`**: `source` (bảng hoặc id step trước), `filters`, `group_by`, `metrics`, `having`, `order_by`, `limit`.
  - Filter op: `= != > >= < <= between in not_in contains_any not_contains_any is_null not_null in_step not_in_step`.
  - Cột có thể bọc hàm `date()`, `month()`, `year()`, `hour()`, `weekday()`.
  - Metric agg: `sum count count_distinct avg min max weighted_avg value`, có biểu thức `column op column2` và `where` riêng cho từng metric (`FILTER (WHERE ...)`).
- **`compute`**: `add sub mul div pct pct_change floordiv mod` trên `q1.metric`, `c1` hoặc hằng số. Chia cho 0, giá trị NULL, hoặc step có ≠ 1 dòng đều báo lỗi.
- **`QueryCompiler`**:
  - Tự nối bảng: mỗi tham chiếu `bang.cot` tới bảng chưa có trong scope được nối qua khoá đã kiểm chứng (`_auto_path`), ưu tiên chiều nhiều-1, tối đa 2 bước nối.
  - **Chặn nhân dòng**: SUM/AVG/COUNT trên cột của bảng bị lặp dòng do join 1-nhiều sẽ báo `CompileError`.
  - Mọi giá trị literal được bind bằng `?`. Literal ngày so sánh theo độ chính xác của chính nó (`between '2026-04-01' and '2026-05'` lấy trọn tháng 5). `!=` và `not_contains_any` giữ lại dòng NULL.
  - `contains_any` tự sinh biến thể vị trí dấu thanh (`hủy`/`huỷ`, `hóa`/`hoá`) và từ đồng nghĩa trạng thái tiếng Anh (`cancel`, `return`, `refund`…).
  - Mỗi `ORDER BY` được tự thêm tie-break theo các key group (cột mã `ma_*`/`*_id` trước), tăng dần.
  - Step trước được inline thành CTE.
- **Kiểm tra trước khi chạy:**
  - `_logic_issues`: filter loại X nhưng metric lại đếm X (luôn ra 0, lỗi tỉ lệ huỷ kinh điển).
  - `_literal_issues`: giá trị lọc `=`/`in`/`contains_any` phải tồn tại trong cột. Nếu không, lỗi trả về chứa `giá trị '...' KHÔNG có`, và `main.py` sẽ tự chạy `resolve_entity` cho giá trị đó.
- **`run_steps`**: sắp lại step theo phụ thuộc (`_order_steps`), bỏ ngưỡng tiền bị chép thừa từ `having` sang `filters` (`_drop_line_thresholds`), chạy tuần tự và dừng ở step lỗi đầu tiên, rồi dựng bảng đáp án từ `answer_source` (nguồn là cả step, một cột, nhiều cột của cùng step thành `table`, hoặc nhiều giá trị vô hướng thành list).

### 4.9. Tool nguyên tử (`src/atomic_tools.py`) — `tool_mode: atomic`

Mỗi step `{"id": "s3", "tool": ..., "args": [...]}` có tham số theo vị trí, cố định số lượng. Kết quả thuộc một trong ba loại **FRAME** (dòng của một bảng, hoặc bảng nhóm `[key, gia_tri]`), **LIST** (một cột giá trị) hoặc **SCALAR**. Không có join tự do: muốn nối bảng thì `distinct` cột mã rồi `filter_in` ở bảng kia, hoặc dùng `attach_column` (tra cứu nhiều-1, khoá phải duy nhất ở bảng được tra). Mỗi FRAME được materialize thành temp table, nên lỗi luôn chỉ đúng step gây ra.

Nhóm tool: `table`; `filter_eq/ne/gt/ge/lt/le/between/contains/not_contains/in/not_in/null/not_null`; `valid_orders`, `cancelled_orders`, `returned_orders` (tự tìm cột trạng thái); `add_month/add_date/add_hour/add_weekday/add_product/attach_column`; `distinct`, `column_list`; `sum avg min max count_rows count_distinct weighted_avg first_value`; `group_sum/avg/max/min/count_rows/count_distinct`; `sort_desc/sort_asc` (tie-break theo cột đầu), `top_k`; `add sub mul div pct pct_change`. Ngoài ra `_check_overlap` báo lỗi khi `filter_in` không giữ lại dòng nào dù cả hai phía đều có giá trị (thường do so nhầm hai loại mã).

### 4.10. Tự sửa plan (`src/plan_repair.py`)

Khi rulebook chỉ cho phép **một** cách hiểu đúng, plan được sửa trực tiếp thay vì chỉ giải thích lỗi (log cho thấy model thường lặp lại cùng một plan sai đến hết lượt thử). Mọi thay đổi được ghi vào `turn_log["repairs"]`, và plan đã sửa trở thành điểm xuất phát của lượt retry.

| Repair | Sửa gì |
|---|---|
| `repair_metric_names` | Tên metric có dấu → ASCII, đổi tên ở mọi chỗ tham chiếu. |
| `repair_missing_group_by` | `answer_source` đọc `q1.ngay` nhưng q1 không group theo cột đó → thêm group_by ("ngày nào doanh thu cao nhất"). |
| `repair_count_groups` | "Có bao nhiêu khách còn nợ / mấy ngày ≥ X" → đáp án là số nhóm của q1, bỏ `LIMIT`. |
| `repair_list_sources` | List theo tháng: bỏ cột key tháng khỏi list (trừ khi câu hỏi hỏi "những ... nào"). |
| `repair_debt_filters` | Công nợ §4: giữ đơn ghi nợ và đơn trả hàng, tính từ đầu dữ liệu. |
| `repair_size_filter` | Hỏi "size M" thì bỏ các giá trị "(L)" model thêm vào, và ngược lại. |
| `repair_rounds_count` | §6 số đợt giao: đếm số nhóm (đơn, lần giao), không cộng số dòng. |
| `repair_share_filter` | "Nhóm X chiếm bao nhiêu %" viết trong 1 step: chuyển filter nhóm vào `where` của metric tử số. |

Sau khi chạy, `_walkin_repairs` (trong `main.py`) bỏ nhóm khách lẻ (`'Khách lẻ'`, `'kl'`, `'vãng lai'`, khách trống) khỏi các step group theo khách (§3) rồi chạy lại. Riêng câu hỏi công nợ, chỉ step trả đáp án bị lọc.

### 4.11. Guard theo rulebook (`src/main.py`)

Lỗi được trả về cho LLM sửa. Nếu hết `max_retries` mà vẫn còn lỗi thì `abstain`.

- **`_align_answer_type`**: đổi `number` ↔ `percent` theo việc câu hỏi có thật sự hỏi % hay không (dấu % nằm trong tên hàng như "Otrivin 0,1%" không tính).
- **`_semantic_issues`** (tool `query`):
  - hỏi số lượng nhưng lại sum cột tiền;
  - doanh thu phải là tổng thành tiền các dòng, không dùng tổng tiền cấp đơn;
  - tỉ lệ huỷ không được lọc trạng thái ở mẫu số;
  - ngưỡng doanh thu của đơn phải đặt trong `having`;
  - "bán chạy" xếp theo số lượng, không theo tiền;
  - lọc mặt hàng gián tiếp qua mã đơn sẽ cộng mọi dòng của đơn đó;
  - số đợt giao (§6);
  - thiếu lọc đơn hợp lệ (§1);
  - các guard công nợ `_debt_issues` (không loại đơn ghi nợ, đơn trả vẫn tính, tính từ đầu dữ liệu, phải loại đơn COD).
- **`_shape_issues`**: câu "theo từng ngày" phải group theo ngày; câu hỏi một con số tổng thì không trả list; mặt hàng "ế" phải so kỳ hỏi với giai đoạn trước kỳ bằng `not_in_step`.
- **`_date_issues`**: ngày dùng trong plan nằm ngoài các kỳ của câu hỏi (trên public, khoảng 14% plan có đáp án mắc lỗi này), hoặc một `between` gộp hai kỳ so sánh lại với nhau (`_merged_period_issues`).
- **`_result_issues`**: tỉ trọng ra đúng 100% nghĩa là mẫu số bị lọc giống tử số.
- **`_atomic_issues`**: các guard tương ứng cho plan nguyên tử (đếm dòng thay vì đếm đơn trên bảng chi tiết, ngưỡng tiền theo dòng, thiếu filter thực thể được nhắc trong câu, số lượng vs tiền, `valid_orders`…).
- **`_period_outside_data`**: mọi kỳ hỏi nằm hoàn toàn ngoài khoảng ngày giao dịch của shop thì trả `unanswerable` ngay, không gọi LLM (train: 11 câu, cả 11 đều có gold là `unanswerable`, không có dương tính giả trên 3000 câu).

### 4.12. Thực thi SQL an toàn (`src/sql_guard.py`, `src/executor.py`)

- `validate_readonly_sql`: dùng `sqlglot` (dialect duckdb), chỉ cho phép một câu `SELECT`/`WITH`, chặn DDL/DML và các lệnh đọc file/extension.
- `execute_sql_safely`: chạy với tham số bind trong một thread, quá `sql_timeout_seconds` (10 s) thì gọi `conn.interrupt()` và trả lỗi.
- Chỉ đường `query` (`run_steps`) đi qua guard + timeout này. `AtomicRunner` tự sinh SQL từ tên cột đã kiểm tra, tạo `CREATE TEMP TABLE` và chạy thẳng trên `conn`, không có timeout.

### 4.13. Định dạng đáp án & cổng abstain (`src/answer.py`, `src/logging_utils.py`)

`format_sql_result(question_id, answer_type, columns, rows, month_only_date)`:
- **Scalar** (`number/percent/string/date/boolean`): cần đúng 1 dòng. Nếu 0 dòng, > 1 dòng hoặc NULL thì trả `abstain` (lỗi được gửi lại cho LLM khi còn lượt). Với number/percent, nếu ô đầu không phải số thì lấy ô số đầu tiên trong dòng. `number` được làm tròn half-up về **số nguyên** (trên train, 100% gold kiểu number là số nguyên). `percent` làm tròn 2 chữ số. Chuỗi trông như ngày được chuyển thành kiểu `date` (`YYYY-MM-DD` / `YYYY-MM`).
- **List / table**: một dòng nhiều cột được hiểu là list nhiều số; nhiều dòng một cột là list; nhiều dòng nhiều cột là table. Có ô NULL thì `abstain`.
- **Kết quả = 0** (number/percent): lần đầu coi là lỗi và cho thử lại ("có thể filter loại hết dòng"). Lần thứ hai vẫn ra 0 thì `abstain` (`abstain_zero_after_retry`).
- `to_submission_record` ép bản ghi về đúng định dạng §9: `abstain` chỉ có `{id, type}`; `unanswerable` có `reason` nếu là chuỗi; đáp án NaN/không hợp lệ thì thành `abstain`; không bao giờ ghi `alias`.

**Trạng thái kết thúc** được ghi trong log: `answered`, `abstain_by_agent`, `unanswerable_by_agent`, `unanswerable_out_of_range`, `abstain_after_retries`, `abstain_zero_after_retry`, `abstain_turn_budget`, `abstain_dry_run`, `missing_biz_dir`, `abstain_business_error`.

### 4.14. Vòng lặp agent (`process_business_questions` trong `src/main.py`)

1. Với mỗi business: phát hiện ngành, chọn luật cho system prompt theo `rulebook_mode`, dựng system prompt **một lần**, tạo `ToolBox`, tính `data_span`.
2. Chia câu hỏi thành mini-batch kích thước `hw.max_num_seqs` (8 trên máy local, 64 trên server).
3. Với mỗi câu trong batch: chuẩn hoá câu hỏi, giải `periods`, chạy lookup tự động, kiểm tra kỳ ngoài dữ liệu, truy hồi luật rulebook.
4. Tối đa `max_turns = max_retries + 3` vòng. Mỗi vòng sinh **một batch vLLM** cho mọi câu còn chưa xong (chung prefix cache), `max_tokens` = 1024 (`query`) hoặc 1536 (`atomic`). Sau đó gọi `_advance` / `_advance_atomic` cho từng câu: parse, chạy lookups; nếu lượt chỉ có lookup thì sinh lại (không tính là retry); nếu không thì repair, chạy, guard, định dạng, hoặc chuyển sang lượt feedback.
5. Câu nào hết số vòng thì `abstain_turn_budget`. Ghi submission (fsync) và log đầy đủ: messages, raw output, parsed plan, repairs, SQL từng step, lỗi, thời gian.

`run_pipeline`: nạp config, rulebook, calendar, `questions.jsonl`; nhóm câu theo `business_id` (sắp xếp business theo tên, câu hỏi theo `id`). Thư mục business bị thiếu thì `abstain` cả business. Có exception trong một business thì chỉ `abstain` các câu chưa được ghi của business đó, rồi chạy tiếp.

### 4.15. Bộ chấm điểm cục bộ (`src/evaluator.py`)

Cài đặt đúng `02_evaluation.md`:
- `number`/`percent`: khớp chính xác sau khi làm tròn 2 chữ số;
- `string`: so sau khi chuẩn hoá NFC, viết thường, ký tự không phải chữ/số thành khoảng trắng (giữ dấu), có xét `alias`;
- `date`, `boolean`: khớp chính xác;
- `list`: khớp theo vị trí;
- `table`: ghép cột theo tên đã chuẩn hoá (không được thì theo vị trí), so dòng như tập hợp;
- `unanswerable`: đúng khi gold là `None` hoặc `unanswerable`;
- `abstain`: luôn 0.

`evaluate_predictions` trả `EvaluationReport`.

---

## 5. Cấu trúc repository (thực tế)

```text
datamate/
├── README.md                    # Khai báo model (tham số, license, ngày phát hành)
├── Dockerfile                   # FROM vllm/vllm-openai:latest; copy src/configs/scripts/tests/models
├── predict.sh                   # Entrypoint: /data -> /result (đặt seed/env Blackwell)
├── requirements.txt             # duckdb, openpyxl, pandas, pydantic, PyYAML, rapidfuzz, sqlglot, pytest
├── configs/baseline.yaml
├── src/
│   ├── main.py                  # Pipeline, vòng lặp agent, guard rulebook, walk-in repair
│   ├── planner.py               # AgentTurn/AtomicTurn, system/user/feedback prompt, parse JSON
│   ├── query_tool.py            # Tool query/compute -> SQL có tham số (auto-join, chặn nhân dòng, tie-break)
│   ├── atomic_tools.py          # Tool nguyên tử FRAME/LIST/SCALAR (temp table mỗi step)
│   ├── plan_repair.py           # Tự sửa plan khi rulebook chỉ có một cách hiểu đúng
│   ├── tools.py                 # ToolBox: resolve_entity/time, distinct_values, join_path, describe_table, rulebook
│   ├── question_normalizer.py   # Sửa Telex/viết tắt; fold cho regex guard
│   ├── time_resolver.py         # Trích & giải kỳ thời gian + kỳ so sánh; kiểm ngày trong plan
│   ├── temporal.py              # calendar.csv (âm lịch, Tết), cheat sheet thời gian tương đối
│   ├── rules.py                 # Đọc rulebook.md
│   ├── rulebook_index.py        # Tách rule unit, luật core/ngành/câu hỏi, BM25
│   ├── ingest.py                # Đọc CSV/XLSX/SQLite (kể cả file hỏng), làm sạch §8, DuckDB
│   ├── schema.py                # Schema prompt, value index, khoảng ngày, fuzzy entity block
│   ├── sql_guard.py             # sqlglot: chỉ cho phép SELECT/WITH
│   ├── executor.py              # Chạy DuckDB có timeout + interrupt
│   ├── answer.py                # Định dạng đáp án + cổng abstain
│   ├── evaluator.py             # Bộ chấm PA cục bộ
│   └── logging_utils.py         # Ghi submission (fsync) + log từng câu
├── scripts/
│   ├── evaluate_train.py        # Chạy pipeline trên train + chấm PA
│   ├── eval_hard.py             # Chạy tập câu khó: --mode llm | replay (chạy lại raw output cũ qua code mới, không cần GPU) | score
│   ├── sample_plans.py          # Lấy mẫu nhiều plan/câu với decoding ngẫu nhiên, phân loại lỗi model vs lỗi lập plan
│   ├── generate_sft_data.py     # (dev, có mạng) teacher qua OpenRouter + kiểm chứng bằng DuckDB -> SFT JSONL
│   ├── harvest_verified_sft.py  # Lấy trajectory đúng (+1) từ log train làm dữ liệu SFT
│   ├── train_sft_lora.py        # QLoRA -> models/datamate-qwen-lora
│   ├── download_models.py       # Tải weights + kiểm tra ≤ 15B
│   ├── install_env_cu128.sh     # vllm==0.26.0 + torch 2.11 cu128
│   └── run_eval_and_predict.sh, run_distill_sft_data.sh, run_train_lora.sh
├── tests/                       # test_evaluator, test_temporal, test_time_resolver, test_ingest_and_sql,
│                                # test_agent_tools, test_atomic_tools, test_atomic_guards, test_plan_repair,
│                                # test_question_normalizer, test_rulebook_index
└── models/                      # Qwen2.5-Coder-14B AWQ, LoRA nếu có
```

---

## 6. Quy trình đánh giá & debug

- **Toàn bộ train:** `PYTHONPATH=. python3 scripts/evaluate_train.py --train-dir ../data/datamate/train --output-dir outputs/train_eval`.
- **Tập câu khó:** `scripts/eval_hard.py --mode llm` (cần GPU). `--mode replay --replay-logs <dir>` chạy lại raw output cũ qua code hiện tại, để đo riêng tác dụng của thay đổi code (normalizer, periods, compiler, guard, repair, formatter) mà không cần GPU.
- **Phân tích lỗi:** `scripts/sample_plans.py` tách hai loại lỗi: lỗi do model (JSON hỏng, cột không tồn tại, join không có, bị guard chặn) và lỗi lập plan (plan chạy được, qua mọi guard, nhưng tính sai đại lượng).
- **Log từng câu** (`/result/logs/<id>.json`): system prompt, kỳ đã giải, lookup tự động, luật rulebook được chọn, mỗi lượt (messages, raw, parsed, repairs, SQL + kết quả từng step, lỗi), đáp án cuối, trạng thái, thời gian.
- **Vòng SFT (tuỳ chọn):** chạy train → `harvest_verified_sft.py` (hoặc `generate_sft_data.py`) → `train_sft_lora.py` → đặt LoRA tương thích vào `models/datamate-qwen-lora` (vLLM tự nạp). Prompt lúc SFT dùng định dạng `rulebook_mode: full`.

---

## 7. Runtime & tái lập

- Nạp model một lần. Mỗi business được ingest và profile **một lần**, system prompt dựng một lần và được prefix cache. Câu hỏi chạy theo mini-batch, mỗi vòng agent là một lần gọi `generate` cho cả batch.
- Mọi lời gọi LLM đều greedy, seed 42. Thứ tự business/câu hỏi được sắp xếp cố định. Tie-break xếp hạng do compiler thêm vào, không phụ thuộc vào model.
- `predict.sh`: `PYTHONHASHSEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `TORCH_CUDA_ARCH_LIST=12.0`, thêm `nvidia/cu13/lib` vào `LD_LIBRARY_PATH`.

---

## 8. Điểm lệch / việc còn mở (phát hiện khi đọc code)

| Vấn đề | Chi tiết | Đề xuất |
|---|---|---|
| Model mặc định download/config | Đã khôi phục Qwen2.5-Coder-14B-Instruct-AWQ. Context model 32K; profile chạy giới hạn 16K local / 24K server. | Nếu đổi model lần nữa, cập nhật đồng thời `model_path`, `MODEL_REPO`, `declared_params`, README và adapter LoRA. |
| Image chưa pin phiên bản | `Dockerfile` dùng `vllm/vllm-openai:latest`; `requirements.txt` để torch/vllm ở dạng comment; `install_env_cu128.sh` pin `vllm==0.26.0`. | Pin tag image và phiên bản vLLM đã test, để PA khi BTC chạy lại không bị lệch. |
| Kiểm tra số tham số chỉ dựa vào khai báo | `verify_model_parameter_budget` chỉ so `declared_params` trong config, không đọc `config.json` của model. | Đọc số tham số chính thức từ metadata của model và assert. |
| `template_id` chỉ là nhãn | `AgentTurn.template_id` có trong schema và prompt, nhưng không có code nào rẽ nhánh theo nó. | Hoặc dùng nó để chọn guard theo loại câu, hoặc bỏ đi để tiết kiệm token. |
| Atomic mode không có timeout | `atomic_tools.py` không gọi `execute_sql_safely`, nên một step nặng có thể chạy quá giờ. | Bọc `_materialize` và các truy vấn scalar bằng cùng cơ chế timeout + `interrupt()`. |
| Hai bộ guard song song | `_semantic_issues` (query) và `_atomic_issues` (atomic) mã hoá cùng các luật §1/§3/§4 bằng regex riêng. | Khi thêm luật, nhớ cập nhật cả hai, hoặc gom lại thành bảng luật dùng chung. |
| Môi trường test | Python hiện tại (`conda env swiftbrush`) chưa cài `pytest` nên chưa chạy được `tests/`. | Chạy `pip install -r requirements.txt` rồi `python -m pytest -q`. |
