# DataMate — Talking To Your Data Through Agentic AI

## 1. Overview

Spreadsheets and simple databases are among the most widely used data systems in the world. They support everyday operations across many sectors:

- **Retail:** Shop owners manage sales and inventory in Excel.
- **Education:** Teachers track grades and attendance.
- **Healthcare:** Clinics maintain patient visits and medicine batches.
- **Human Resources:** HR officers manage timesheets.
- **Agriculture:** Cooperatives track yields and input costs.
- **Public Administration:** Commune offices maintain household statistics.
- **Journalism:** Journalists analyze open data from the General Statistics Office.
- **Enterprise:** Employees retrieve information from data warehouses without relying on data teams.

Despite having access to data, most users cannot write database queries.

Instead, they want to ask questions in natural Vietnamese, such as:

> - "Tháng này bán chạy nhất mặt hàng gì?"
> - "Tuần rồi bán được bao nhiêu ly trà sữa?"
> - "Còn ai nợ tiền chưa trả?"
> - "Thuốc nào sắp hết hạn trong kho?"

The goal is to provide **accurate answers directly from existing business data**, without requiring users to understand SQL or database structures.

## 2. Challenge Objective

DataMate challenges participants to build an **AI agent for natural-language question answering over structured data**.

Given raw business data and a Vietnamese question, the agent must:

1. **Understand the question** expressed in everyday Vietnamese.
2. **Interpret the available structured data** from CSV, Excel, or SQLite files.
3. **Determine whether the data supports the question.**
4. **Return the correct answer** when sufficient information is available.
5. **Identify unanswerable questions** when the required information is missing.

The competition focuses on Vietnamese small businesses, whose data often reflects diverse and complex real-world operations.

However, the underlying capability is general:

**Natural-language question answering over tabular data.**

## 3. Input

Each question is accompanied by the following inputs:

| Component | Description |
|---|---|
| **Business Data Package** | One or more structured data files (`.csv`, `.xlsx`, `.sqlite`) and a `README.md` describing the business. |
| **Question** | A natural-language question written in everyday Vietnamese. |
| **As-of Date** | A reference date used to interpret relative time expressions such as "tháng này", "tuần rồi", and "cùng kỳ năm ngoái". |
| **Rulebook** | A shared set of business rules and definitions applicable to the current data split. |
| **Solar–Lunar Calendar** | Calendar information used to interpret Vietnamese dates and lunar-calendar references. |

For further details, see the [Data](03_data.md) section.

## 4. Output

The agent must produce a final answer in one of the supported types.

| Output Type | Description |
|---|---|
| `number` | A numeric value. |
| `percent` | A percentage value. |
| `string` | A textual answer, such as a product or customer name. |
| `date` | A date value. |
| `boolean` | A true/false answer. |
| `list` | A list of values. |
| `table` | A structured table containing columns and rows. |
| `unanswerable` | The available data does not support answering the question. |
| `abstain` | The agent chooses not to provide an answer. |

**Note:** The output must follow the exact formatting and matching requirements specified in [Evaluation](02_evaluation.md).

## 5. Example

### 5.1. Input

A sample record from `questions.jsonl`:

```json
{
  "id": "q_06de33fa21cc",
  "business_id": "biz_118",
  "question": "sp bán dc nhiều nhất tuần rồi là gì",
  "as_of_date": "2026-03-04"
}
```

**Question interpretation:**

> "Sản phẩm bán được nhiều nhất tuần trước là gì?"

### 5.2. Output

The corresponding record in `submission.jsonl`:

```json
{
  "id": "q_06de33fa21cc",
  "type": "string",
  "answer": "Xi măng Hà Tiên PCB40 bao 50kg"
}
```

The agent identifies the best-selling product for the requested period and returns its name using the required output format.

**Submission format:** Each line of `submission.jsonl` contains one JSON object representing the answer to a question.