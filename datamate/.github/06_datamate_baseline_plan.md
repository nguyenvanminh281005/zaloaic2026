# DataMate — Concrete Offline Baseline & Engineering Plan (v1.0)

> **Goal:** Build a reproducible, competition-compliant, high-PA offline agent that answers everyday Vietnamese questions over messy CSV/XLSX/SQLite business datasets and outputs `/result/submission.jsonl`.
>
> **Core Philosophy:** Maximize **Penalized Accuracy ($\text{PA} = \frac{\text{Correct} - \text{Wrong}}{N}$)**. Every wrong answer costs **$-1$**, while `abstain` costs **$0$**. Therefore, deterministic Python pre-processing (date resolution, fuzzy value linking, schema profiling, post-execution verification) handles everything deterministic, while a local LLM focuses strictly on semantic intent and SQL synthesis.

---

## 1. Hard Competition Constraints & Strategy

| Constraint | Official Specification | Engineering Decision |
|---|---|---|
| **Offline Inference** | No external APIs, no internet (`--network none`). | Bake all model weights, tokenizers, and wheels into Docker image. |
| **Parameter Budget** | **$\le 15\text{B}$ total parameters** across ALL models used in inference (MoE counts total params; quantization does not reduce count). | Use **14B dense LLM (14.77B)** + **0-param lexical/fuzzy retriever** (`rapidfuzz` + BM25), OR **7B Coder (7.61B) + 7B Instruct (7.61B) IS ILLEGAL (15.22B > 15B)**. See Section 2 for exact model math. |
| **Model Cutoff** | Weights publicly released **before 2026-10-01** with permissive license. | Pin exact HuggingFace commit hash (`revision`) and verify config `num_parameters` via script before locking. |
| **Hardware & Time** | **Server: 2 × NVIDIA RTX 5090 (32 GB × 2 = 64 GB VRAM)**, 512 GB RAM, **$\le 6$ hours** (~43.2s/question). **Local Dev: 1 × NVIDIA RTX 5060 Ti (16 GB VRAM, Blackwell `sm_120`)**. | Auto-detect GPU count & VRAM (`src/llm.py`) to switch between **Local 16GB Profile** (`TP=1, batch=4..8, AWQ/FP8`) and **Server 64GB Profile** (`TP=2 or DP=2, batch=32..64`). Group questions by `business_id` to ingest once per business and leverage vLLM Automatic Prefix Caching (APC). Target **< 5s/question**. |
| **Reproducibility** | $\lvert \text{PA}_{\text{uploaded}} - \text{PA}_{\text{re-run}} \rvert \le 0.03$. | `temperature=0.0`, `seed=42`, greedy decoding, fixed question ordering, deterministic SQL tie-breaking (`ORDER BY metric DESC, code ASC`). |
| **Filesystem** | `/data` (read-only), `/tmp` (writable workspace), `/result/submission.jsonl` & `/result/logs/` (writable output). | Never write to `/data`. Incrementally flush + `fsync` every line to `/result/submission.jsonl`. |

---

## 2. Model Selection & 15B Parameter Budget ("Dùng Model Gì?")

> [!CAUTION]
> **The 15B Parameter Trap:** Two 7B models from the Qwen2.5 family (`7.61B × 2 = 15.22B`) **exceed the 15B limit** and will cause disqualification. Every model loaded at any point during inference (even sequentially) counts toward the 15B cap.

### Recommended Model Configurations (Choose One)

| Configuration | Models Used | Exact Param Count | License | Why / When to Use |
|---|---|---|---|---|
| **Config A (Recommended Unified 16GB/64GB)** | `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` *(or `Qwen/Qwen2.5-14B-Instruct-AWQ`)* + **BM25 / RapidFuzz (0 params)** | **14.77B** $\le 15\text{B}$ | Apache-2.0 | **Best for Local 16GB + Server 64GB parity:** 4-bit AWQ takes only **~9.2 GB VRAM** (fits easily on RTX 5060 Ti 16GB with ~6 GB KV cache), produces identical outputs on RTX 5090, and shrinks Docker image size by ~20 GB. |
| **Config A-Full (Server-Only BF16)** | `Qwen/Qwen2.5-Coder-14B-Instruct` (`bfloat16`) + **BM25 / RapidFuzz (0 params)** | **14.77B** $\le 15\text{B}$ | Apache-2.0 | Unquantized BF16 (~29.5 GB VRAM); requires `tensor_parallel_size=2` on 2 × RTX 5090 (64 GB). Cannot run in BF16 on 16 GB local VRAM. |
| **Config B (Fast + Semantic Retrieval)** | `Qwen/Qwen2.5-Coder-7B-Instruct` (7.62B, `bfloat16` or `FP8`/`AWQ`) + `BAAI/bge-m3` (0.57B) | **8.19B** $\le 15\text{B}$ | Apache-2.0 / MIT | Very fast on RTX 5060 Ti 16GB; leaves ~6.8B budget for a second small verifier (`Qwen/Qwen2.5-3B-Instruct` at 3.09B $\rightarrow$ **11.28B total**). |
| **Config C (Dual-Model Cross-Check)** | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` (7.62B) + `Qwen/Qwen2.5-3B-Instruct-AWQ` (3.09B) + **BM25 / RapidFuzz (0 params)** | **10.71B** $\le 15\text{B}$ | Apache-2.0 | Both AWQ models fit simultaneously in 16 GB VRAM (~5.5 GB + ~2.5 GB = 8 GB); 7B generates primary SQL, 3B generates independent verification SQL. |

### Dual-Hardware Deployment Strategy: Local RTX 5060 Ti (16 GB) $\rightarrow$ Server 2 × RTX 5090 (64 GB)

Both your local **RTX 5060 Ti (16 GB)** and the competition server's **2 × RTX 5090 (64 GB)** share the exact same **NVIDIA Blackwell (`sm_120`) architecture and CUDA $\ge 12.8$ stack**. This is a huge advantage over Kaggle (T4/P100): every CUDA kernel, FlashAttention-2 build, and vLLM quantization format tested locally is guaranteed to work on the evaluation server.

1. **Why Use `Qwen2.5-Coder-14B-Instruct-AWQ` Across Both Environments:**
   - **Rule Compliance:** Quantization does not reduce the parameter count toward the 15B limit, and `14.77B <= 15B` is 100% compliant.
   - **Reproducibility ($\lvert \text{PA}_{\text{uploaded}} - \text{PA}_{\text{re-run}} \rvert \le 0.03$):** If you generate `submission.jsonl` on your local RTX 5060 Ti 16GB for the Public/Private leaderboard and the organizers re-run your Docker image on 2 × RTX 5090, running the **exact same `14B-AWQ` weights with `tensor_parallel_size=1`** ensures identical floating-point kernels and near-zero PA drift!
2. **Automatic Hardware Profile Detection (`src/llm.py` & `configs/baseline.yaml`):**
   - At startup, `src/llm.py` queries `torch.cuda.device_count()` and `torch.cuda.get_device_properties(0).total_memory`:
   - **Profile 1 — `local_16gb` (Detected VRAM $\le 20\text{ GB}$, 1 GPU, e.g. RTX 5060 Ti 16GB):**
     - `tensor_parallel_size = 1`
     - `gpu_memory_utilization = 0.88` (~14.0 GB usable; ~9.2 GB weights + ~4.8 GB KV cache)
     - `max_model_len = 8192`
     - `max_num_seqs = 8` (processes up to 8 questions per business concurrently with shared Prefix Cache)
     - `enforce_eager = False`
   - **Profile 2 — `server_64gb` (Detected VRAM $\ge 28\text{ GB}$ per GPU or $\ge 2$ GPUs, e.g. 2 × RTX 5090 64GB):**
     - For `14B-AWQ`: `tensor_parallel_size = 1` (keeps exact numerical parity with local 1 GPU!), `gpu_memory_utilization = 0.90`, `max_model_len = 16384`, `max_num_seqs = 64` (batches all questions of a business in one pass!). Optionally runs 2 independent worker processes (`CUDA_VISIBLE_DEVICES=0` and `1`) across business groups for $2\times$ throughput.
     - For `14B-BF16`: `tensor_parallel_size = 2`, `gpu_memory_utilization = 0.90`, `max_model_len = 16384`, `max_num_seqs = 64`.
3. **Parameter Budget Verification Gate:**
   - Verify parameter count automatically before inference:
     ```python
     # Note: For AWQ/GPTQ, check config or official unquantized parameter count <= 15B
     assert official_total_params <= 15_000_000_000, f"Parameter limit exceeded: {official_total_params}"
     ```

---

## 3. End-to-End System Architecture

```mermaid
flowchart TD
    A["/data (rulebook.md, calendar.csv, questions.jsonl, data/biz_id/*)"] --> B["1. Business Ingestion & Cleaning (ingest.py)"]
    B --> C["In-Memory DuckDB + Value Inverted Index (schema.py)"]
    A --> D["2. Deterministic Temporal & Rulebook Grounder (temporal.py, rules.py)"]
    C --> E["3. Context Builder (Schema + Fuzzy Value Matches + Resolved Dates)"]
    D --> E
    E --> F["4. LLM Structured Planner & SQL Generator (planner.py via vLLM Guided JSON)"]
    F --> G{"Is Unanswerable?"}
    G -- "Strong schema proof (missing domain)" --> H["Emit type='unanswerable'"]
    G -- "Answerable intent" --> I["5. SQL Guard & DuckDB Read-Only Execution (sql_guard.py, executor.py)"]
    I --> J{"Execution & Sanity Check"}
    J -- "Syntax/Column Error" --> K["One-Shot Error Repair (max 1 retry)"]
    K --> I
    J -- "Ambiguous / Failed / Low Confidence" --> L["Emit type='abstain' (0 penalty)"]
    J -- "Valid Result" --> M["6. Deterministic Formatter & Exact-Match Normalizer (answer.py)"]
    H --> N["/result/submission.jsonl + /result/logs/{q_id}.json"]
    L --> N
    M --> N
```

---

## 4. Detailed Module Design ("Code Thế Nào?")

### 4.1. Data Ingestion & Messy Spreadsheet Cleaning (`src/ingest.py`)

Vietnamese SME spreadsheets contain real-world traps that break naive `pd.read_excel()` or `duckdb.read_csv()` calls. `ingest.py` must sanitize every table before loading into DuckDB:

1. **Encoding & Delimiter Detection (CSV):**
   - Try `utf-8-sig`, `utf-8`, `utf-16`, `cp1258`, `latin1`. Sniff delimiter (`,`, `;`, `\t`, `|`).
2. **Excel Multi-Sheet & Header Detection (XLSX):**
   - Inspect all sheets via `openpyxl` (`data_only=True` so formulas resolve to cached values).
   - **Header Row Detection:** Scan the first 15 rows; pick the first row with $\ge 2$ non-empty string cells and high column density as the header row (skipping title banners like *"BÁO CÁO BÁN HÀNG THÁNG 8"*).
   - **Footer / Summary Row Stripping:** Detect and remove trailing summary rows where text columns contain `"tổng"`, `"tổng cộng"`, `"total"`, `"cộng"` and key ID columns are null—otherwise `SUM()` queries will double-count!
3. **Vietnamese Number & Date Sanitization:**
   - Convert currency/formatted strings like `"1.250.000 đ"`, `"1,250,000"`, `"45%"` into clean numeric columns while keeping raw columns if mixed.
   - Standardize date columns (`dd/mm/yyyy`, `dd-mm-yyyy`, `yyyy/mm/dd`, Excel serial numbers) into ISO `DATE` (`YYYY-MM-DD`) and `TIMESTAMP` columns in DuckDB.
4. **Identifier Normalization:**
   - Map original table/sheet/column names (e.g., `"Mã ĐH"`, `"Thành tiền (VNĐ)"`) to safe SQL identifiers (`ma_dh`, `thanh_tien_vnd`) while storing the bidirectional mapping in `TableMetadata`.

### 4.2. Schema Profiling & Fuzzy Value Linking (`src/schema.py`)

A major failure mode in Vietnamese Text-to-SQL is **entity mismatch**: the user asks *"tuần rồi bán được bao nhiêu ly trà sữa"* or *"sp xi mang ha tien"*, while the DB stores `"Trà sữa trân châu đường đen"` or code `"SP0042"`.

- **Zero-Parameter Entity Linker (RapidFuzz + Unicode Normalization):**
  - During business ingestion (runs once per `business_id` on CPU in < 2 seconds using 512 GB RAM), extract distinct string values from low/medium-cardinality text columns ($\le 10,000$ unique values: product names, codes, categories, customer names, order statuses, payment methods, branches).
  - For each question, tokenize n-grams and run `rapidfuzz.process.extract` against both normalized (diacritic-kept and diacritic-stripped) column values.
  - Inject the top-5 matched database values and their exact column/table names into the prompt:
    ```text
    [Matched DB Values for Question]
    - Table `products`, column `ten_sp`: "Xi măng Hà Tiên PCB40 bao 50kg" (code `ma_sp` = "SP0001", score=95.2)
    - Table `orders`, column `trang_thai`: distinct values = ["Hoàn thành", "Đã hủy", "Hoàn trả"]
    ```

### 4.3. Deterministic Temporal & Lunar Calendar Grounding (`src/temporal.py`)

> [!IMPORTANT]
> Never let the LLM compute relative dates or lunar-to-solar conversions on its own. Resolve them in Python and hand the LLM exact `'YYYY-MM-DD'` literals.

Given `as_of_date` (e.g., `"2026-03-04"`), `calendar.csv`, and `rulebook.md`:
1. Parse `as_of_date` as `datetime.date`.
2. Pre-calculate a **Date Cheat Sheet** injected into every prompt:
   - `hôm nay` (`as_of_date`): `2026-03-04`
   - `hôm qua`: `2026-03-03`
   - `tuần này` (Monday to `as_of_date`, per rulebook): `2026-03-02` to `2026-03-04`
   - `tuần rồi / tuần trước` (full previous Monday–Sunday): `2026-02-23` to `2026-03-01`
   - `tháng này` (1st of month to `as_of_date`, per rulebook): `2026-03-01` to `2026-03-04`
   - `tháng trước / tháng rồi` (full previous month): `2026-02-01` to `2026-02-28`
   - `cùng kỳ tháng trước` (1st of prev month to min(as_of_day, last_day_prev_month)): `2026-02-01` to `2026-02-04`
   - `quý này`, `quý trước`, `năm nay` (`2026-01-01` to `2026-03-04`), `năm ngoái` (`2025-01-01` to `2025-12-31`).
   - **Lunar / Tết dates (`calendar.csv`):** Lookup exact Solar start/end dates for *"Tết năm nay"*, *"Tết năm ngoái"* (23 tháng Chạp to mùng 10 Tết per rulebook), *"Rằm"*, *"Mùng 1"*, *"Trung thu"*, and any lunar date mentioned in the question.

### 4.4. Rulebook Parser (`src/rules.py`)

Read `/data/rulebook.md` dynamically at startup (since public/private test splits may modify rule definitions!):
- Parse key sections (Revenue definition, Valid order filter, Cost/Profit formula, Ranking default criterion, Tie-breaking rule, Week/Month/Tết definitions).
- Include the full text of `/data/rulebook.md` (typically 1–3 KB) in the system prompt so it is cached by vLLM Prefix Caching across all questions.

### 4.5. Structured Planning & SQL Generation (`src/planner.py`)

Use **vLLM Structured Outputs (`guided_json`)** with a strict Pydantic schema so the model never outputs malformed JSON:

```python
from typing import Literal, Optional, List
from pydantic import BaseModel, Field

class QueryPlan(BaseModel):
    reasoning: str = Field(description="Step-by-step mapping of question to rulebook, schema, valid order filters, and date range.")
    decision: Literal["answer", "unanswerable", "abstain"] = Field(
        description="Use 'unanswerable' ONLY if required data domain/column is completely absent from all tables."
    )
    unanswerable_reason: Optional[str] = Field(default=None, description="Vietnamese explanation if unanswerable.")
    answer_type: Literal["number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain"]
    return_code_or_name: Optional[Literal["name", "code", "other"]] = Field(default=None)
    sql_query: Optional[str] = Field(
        default=None,
        description="Single read-only DuckDB SQL query. For rankings, always include tie-breaker ORDER BY metric DESC, code_col ASC."
    )
    verification_sql: Optional[str] = Field(
        default=None,
        description="Alternative or sanity-check SQL query to verify row counts or totals."
    )
    confidence: Literal["high", "medium", "low"]
```

**Key Prompting Rules for SQL Generation:**
1. **Valid Orders Filter:** Always filter out canceled/returned/refunded orders when computing revenue or sales rankings, strictly following `rulebook.md`.
2. **Ranking Tie-Breaking:** For any top-$k$ or `"... nhất"` query, always `ORDER BY criterion DESC, item_code ASC` as mandated by `02_evaluation.md`.
3. **Percentage Formula:** Return percentages on the `0–100` scale (e.g., `-12.45` for `-12.45%`), rounded to 2 decimal places: `ROUND((new_val - old_val) * 100.0 / NULLIF(old_val, 0), 2)`.
4. **Do Not Round Intermediate Calculations:** Only round at the final output stage.

### 4.6. SQL Guard, Execution & One-Shot Repair (`src/sql_guard.py`, `src/executor.py`)

1. **Static Validation (`sqlglot`):**
   - Parse generated SQL with `sqlglot.parse_one(sql, read="duckdb")`.
   - Reject any statement that is not `SELECT` / `WITH` (block `COPY`, `ATTACH`, `INSTALL`, `LOAD`, `PRAGMA`, `INSERT`, `UPDATE`, `DELETE`, `DROP`, `read_csv`, `read_parquet`).
2. **Execution with Timeout:**
   - Execute against the per-business in-memory/read-only DuckDB connection with a **10-second timeout**.
3. **One-Shot Repair Loop:**
   - If DuckDB raises a `BinderException`, `CatalogException`, or `ParserException`, feed the exact error message + available column names back to the LLM **once**. If the repaired query still fails, return `abstain`.

### 4.7. Answer Formatting, Normalization & Abstain Gates (`src/answer.py`)

Implement the exact normalization and formatting rules from `02_evaluation.md`:

```python
import re
import unicodedata
from decimal import Decimal, ROUND_HALF_UP

def normalize_vietnamese_string(s: str) -> str:
    """Official string normalization from 02_evaluation.md."""
    # (1) Unicode NFC
    s = unicodedata.normalize("NFC", str(s))
    # (2) lowercase
    s = s.lower()
    # (3) every character that is not a letter, a digit or whitespace -> space
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    # (4) collapse whitespace and strip
    return re.sub(r"\s+", " ", s).strip()

def format_number(val: float | int | Decimal) -> int | float:
    """Reference values are integers (VND, counts, quantities) or rounded to 2 decimals."""
    d = Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if d == d.to_integral_value():
        return int(d)
    return float(d)
```

#### Conservative Confidence & Abstention Gates (Protecting PA)
Because **Wrong = $-1$** and **Abstain = $0$**, convert an answer to `{"id": q_id, "type": "abstain"}` whenever ANY of the following hold:
1. SQL execution fails after 1 repair attempt.
2. `answer_type in ("number", "percent", "string", "date", "boolean")` and the SQL returns `0 rows`, `NULL`, `NaN`, or `Inf` (unless the question is a count/existence question where 0 is verified by `verification_sql`).
3. `answer_type in ("number", "percent", "string", "date", "boolean")` (scalar expected), but the query returns `> 1` rows without a `LIMIT 1` / ranking intent.
4. Both `sql_query` and `verification_sql` execute, and their results contradict each other.
5. For `unanswerable`: **Only** emit `{"id": q_id, "type": "unanswerable", "reason": ...}` when:
   - `decision == "unanswerable"` AND `confidence == "high"`, AND
   - Deterministic schema inspection confirms the missing concept (e.g., question asks about profit/giá vốn/lương nhân viên/tồn kho, and zero columns in the business schema match those domain keywords). If uncertain whether a column exists under an obscure name, emit **`abstain`** instead of guessing `unanswerable`.

---

## 5. Repository Structure

```text
datamate/
├── README.md                   # Model declaration (exact params, license, release date)
├── Dockerfile                  # Offline container with CUDA >= 12.8 & Blackwell support
├── predict.sh                  # Official entrypoint: /data -> /result/submission.jsonl
├── requirements.txt            # Locked dependencies
├── configs/
│   └── baseline.yaml           # Model path, vLLM args, abstain thresholds
├── src/
│   ├── __init__.py
│   ├── main.py                 # Entrypoint: groups questions by business_id, runs loop, writes JSONL
│   ├── ingest.py               # CSV/XLSX/SQLite reader, header/footer cleaner, DuckDB loader
│   ├── schema.py               # Schema profiler + RapidFuzz/BM25 entity value linker
│   ├── rules.py                # Dynamic /data/rulebook.md parser
│   ├── temporal.py             # as_of_date + calendar.csv deterministic date resolver
│   ├── llm.py                  # vLLM offline engine wrapper with Guided JSON decoding
│   ├── planner.py              # Prompt builder + QueryPlan Pydantic schema + 1-shot repair
│   ├── sql_guard.py            # sqlglot AST validator (read-only enforcement)
│   ├── executor.py             # DuckDB execution with timeout & result extraction
│   ├── answer.py               # Type formatter, exact-match normalizer, abstain gates
│   ├── evaluator.py            # Local implementation of official PA scorer (02_evaluation.md)
│   └── logging_utils.py        # Writes /result/logs/<question_id>.json
├── scripts/
│   ├── download_models.py      # Downloads & verifies <=15B model weights into models/
│   ├── evaluate_train.py       # Runs business-held-out CV and reports PA + error breakdown
│   └── inspect_errors.py       # Summarize wrong vs abstain cases on train split
├── tests/
│   ├── test_evaluator.py       # Tests string normalization, table/list matching, PA math
│   ├── test_temporal.py        # Tests week/month/lunar/Tet window calculations
│   ├── test_ingest.py          # Tests dirty CSV/XLSX header detection & summary row removal
│   └── test_sql_guard.py       # Tests read-only SQL validation
└── models/                     # Local model weights baked into Docker image
```

---

## 6. Local Evaluation Protocol (`src/evaluator.py`)

Before touching the LLM prompt, implement the exact scorer from `02_evaluation.md` in `src/evaluator.py`:
- **`number`:** Exact match (integer or 2 decimals).
- **`percent`:** Exact match after rounding to 2 decimals + sign check.
- **`string`:** Compare `normalize_vietnamese_string(pred)` against `{normalize_vietnamese_string(ref)} | {normalize_vietnamese_string(a) for a in alias}`.
- **`date`:** Exact string match (`YYYY-MM-DD` or `YYYY-MM`).
- **`boolean`:** Exact boolean match (`true` / `false`).
- **`list`:** Positional match (`len(pred) == len(ref)` and every element $i$ matches via `string` or `number` rule).
- **`table`:** Match columns by normalized name (fallback to position); match rows as a **set** (order-independent) using `string` / `number` cell rules.
- **`unanswerable`:** Correct iff reference `answer is None` (or `type == "unanswerable"`).
- **`abstain`:** Always scores `0`.

**Validation Split Strategy:**
- Split the 30 training businesses into **24 Dev Businesses** (~2,400 questions) and **6 Held-Out Val Businesses** (~600 questions), stratified across business sectors (retail, F&B, pharmacy, building materials, etc.).
- Tune prompts and abstain gates on Dev; measure generalization on the 6 unseen Val businesses.

---

## 7. Runtime Budget, Reproducibility & Docker Contract

### Runtime Optimization (Grouping by Business)
Instead of processing `questions.jsonl` in arbitrary row order:
1. Read all questions from `/data/questions.jsonl`.
2. **Group questions by `business_id`** (while preserving deterministic sorted order of `question_id` within each business).
3. For each `business_id`:
   - Ingest CSV/XLSX/SQLite into DuckDB **once** (~1–3s).
   - Build the business schema prompt prefix **once** (cached in vLLM KV cache via `enable_prefix_caching=True`).
   - Run all ~25–100 questions for that business.
   - Immediately write each result to `/result/submission.jsonl` (`file.write(line + "\n"); file.flush(); os.fsync(file.fileno())`) and write `/result/logs/{q_id}.json`.
4. **Budget:**
   - Model load: ~30–45s.
   - Data ingestion for 20 businesses: ~40s total.
   - 500 questions × ~3s/question (with prefix caching) = ~25 minutes total (well inside the **6-hour** limit, and fast runtime wins leaderboard ties per `02_evaluation.md`).

### Reproducibility Checklist ($\lvert \text{PA}_{\text{uploaded}} - \text{PA}_{\text{re-run}} \rvert \le 0.03$)
- Set environment variables in `predict.sh`:
  ```bash
  export PYTHONHASHSEED=42
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  export VLLM_CONFIGURE_LOGGING=1
  ```
- Use `temperature=0.0`, `top_p=1.0`, `seed=42` in vLLM `SamplingParams`.
- Ensure all SQL queries with `LIMIT` or `list` output include a deterministic final tie-breaker column (`ORDER BY ..., code ASC`).

---

## 8. 7-Day Implementation Roadmap

| Day | Milestone | Concrete Tasks & Verification |
|---|---|---|
| **Day 1** | **Evaluator, Skeleton & Offline I/O** | Implement `src/evaluator.py`, `src/answer.py`, `src/main.py`, and `predict.sh`. Verify all unit tests in `tests/test_evaluator.py` pass and an abstain-only baseline runs end-to-end on `/data` producing `PA = 0.000`. |
| **Day 2** | **Messy Data Ingestion & DuckDB Loader** | Implement `src/ingest.py` and `src/schema.py` (CSV encoding detection, XLSX header/summary-row cleaning, date/currency parsing, RapidFuzz value index). Test on all 30 training businesses without crashes. |
| **Day 3** | **Deterministic Temporal & Rulebook Engine** | Implement `src/temporal.py` (`as_of_date` + `calendar.csv` Tết/lunar windows) and `src/rules.py`. Pass 100% of unit tests on tricky relative Vietnamese date phrases. |
| **Day 4** | **vLLM Integration & Guided SQL Planner** | Set up `Qwen/Qwen2.5-14B-Instruct` in `src/llm.py` and `src/planner.py` with `QueryPlan` Guided JSON, `src/sql_guard.py`, and `src/executor.py` with 1-shot SQL repair. |
| **Day 5** | **Abstain Calibration & Unanswerable Gate** | Run full evaluation on the 30 training businesses. Analyze false positives (`Wrong = -1` cases). Tighten `verification_sql` agreement checks and `unanswerable` domain checks to maximize PA. |
| **Day 6** | **Error Taxonomy & Prompt Refinement** | Fix top SQL failure patterns (e.g., order-level voucher vs line discount, refunded item exclusion, weighted-average lot cost, tie-breaking by code). |
| **Day 7** | **Docker Packaging & Reproducibility Dry-Run** | Build Docker image with CUDA 12.8 / Blackwell support, run twice with `--network none` and `--read-only` mount on `/data`, verify $\lvert \text{PA}_1 - \text{PA}_2 \rvert = 0.000$ and logs in `/result/logs/`. |
