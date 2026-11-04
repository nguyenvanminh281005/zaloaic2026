# Ba ví dụ giả lập đã chạy qua engine

Không phải dữ liệu hay đáp án thật. Mỗi example có input hoàn chỉnh, fixture_sources, chuỗi action hợp lệ, observation thật từ fixture và expected_submission. ID chỉ dùng trong registry fixture; bước sau đọc result_id của bước trước qua input_bindings. Backend không dùng các expected_submission này để trả lời câu hỏi thật.

## Ví dụ 1 — số đối tượng đạt N sự kiện và tỷ lệ

Input: [JSON hoàn chỉnh](data-agent-example-1.input.json). Dữ liệu: xem fixture_sources trong [bundle thực thi](data-agent-examples.json).

Kế hoạch ngắn: Giới hạn sự kiện về đúng tổng thể và kỳ; Đếm distinct sự kiện theo đối tượng rồi đếm đối tượng đạt 2; Tính tỷ lệ trên toàn danh mục bằng tool.

| Bước | Tool | ID đầu vào đọc từ bước |
|---|---|---|
| 1 | inspect_source | Không có ID kết quả trước |
| 2 | load_list | Không có ID kết quả trước |
| 3 | load_list | Không có ID kết quả trước |
| 4 | match_records | arguments.left_id ← bước 3.result_id; arguments.right_id ← bước 2.result_id |
| 5 | get_list | arguments.list_id ← bước 4.result_id |
| 6 | group_by | arguments.list_id ← bước 5.result_id |
| 7 | get_list | arguments.list_id ← bước 6.result_id |
| 8 | group_by | arguments.list_id ← bước 7.result_id |
| 9 | group_by | arguments.list_id ← bước 2.result_id |
| 10 | match_records | arguments.left_id ← bước 8.result_id; arguments.right_id ← bước 9.result_id |
| 11 | valid_list | arguments.list_id ← bước 10.result_id |
| 12 | derive | arguments.list_id ← bước 10.result_id |
| 13 | answer | arguments.result.result_id ← bước 12.result_id |

Kết quả chỉ của fixture:

```json
{
  "id": "demo_count_ratio",
  "type": "table",
  "answer": {
    "columns": [
      "qualified_count",
      "total_entities",
      "qualified_pct"
    ],
    "rows": [
      [
        2,
        4,
        50
      ]
    ]
  }
}
```

## Ví dụ 2 — chuyển đầu tiên và hai cửa sổ

Input: [JSON hoàn chỉnh](data-agent-example-2.input.json). Dữ liệu: xem fixture_sources trong [bundle thực thi](data-agent-examples.json).

Kế hoạch ngắn: Lag trên lịch sử gồm trước kỳ; chọn chuyển đầu trong kỳ; Tạo biên hai cửa sổ 2 ngày và tổng hợp số đo riêng; Ghép hai tổng rồi tính delta.

| Bước | Tool | ID đầu vào đọc từ bước |
|---|---|---|
| 1 | inspect_source | Không có ID kết quả trước |
| 2 | load_list | Không có ID kết quả trước |
| 3 | window | arguments.list_id ← bước 2.result_id |
| 4 | get_list | arguments.list_id ← bước 3.result_id |
| 5 | window | arguments.list_id ← bước 4.result_id |
| 6 | get_list | arguments.list_id ← bước 5.result_id |
| 7 | derive | arguments.list_id ← bước 6.result_id |
| 8 | derive | arguments.list_id ← bước 7.result_id |
| 9 | derive | arguments.list_id ← bước 8.result_id |
| 10 | load_list | Không có ID kết quả trước |
| 11 | match_records | arguments.left_id ← bước 9.result_id; arguments.right_id ← bước 10.result_id |
| 12 | group_by | arguments.list_id ← bước 11.result_id |
| 13 | match_records | arguments.left_id ← bước 9.result_id; arguments.right_id ← bước 10.result_id |
| 14 | group_by | arguments.list_id ← bước 13.result_id |
| 15 | match_records | arguments.left_id ← bước 12.result_id; arguments.right_id ← bước 14.result_id |
| 16 | valid_list | arguments.list_id ← bước 15.result_id |
| 17 | derive | arguments.list_id ← bước 15.result_id |
| 18 | sort_of_list | arguments.list_id ← bước 17.result_id |
| 19 | answer | arguments.result.result_id ← bước 18.result_id |

Kết quả chỉ của fixture:

```json
{
  "id": "demo_transition",
  "type": "table",
  "answer": {
    "columns": [
      "entity_id",
      "day",
      "before_total",
      "after_total",
      "delta"
    ],
    "rows": [
      [
        "a",
        "2026-01-02",
        8,
        16,
        8
      ]
    ]
  }
}
```

## Ví dụ 3 — hai nguồn nhiều dòng, số dư và phân nhóm

Input: [JSON hoàn chỉnh](data-agent-example-3.input.json). Dữ liệu: xem fixture_sources trong [bundle thực thi](data-agent-examples.json).

Kế hoạch ngắn: Lọc hai nguồn tới cutoff lịch sử, tổng hợp riêng theo đối tượng; Ghép về opening, dùng 0 cho nhánh vắng theo coverage rule; Tính số dư, phân nhóm theo biên câu hỏi và tổng hợp.

| Bước | Tool | ID đầu vào đọc từ bước |
|---|---|---|
| 1 | inspect_source | Không có ID kết quả trước |
| 2 | inspect_source | Không có ID kết quả trước |
| 3 | load_list | Không có ID kết quả trước |
| 4 | load_list | Không có ID kết quả trước |
| 5 | get_list | arguments.list_id ← bước 4.result_id |
| 6 | group_by | arguments.list_id ← bước 5.result_id |
| 7 | load_list | Không có ID kết quả trước |
| 8 | get_list | arguments.list_id ← bước 7.result_id |
| 9 | group_by | arguments.list_id ← bước 8.result_id |
| 10 | match_records | arguments.left_id ← bước 3.result_id; arguments.right_id ← bước 6.result_id |
| 11 | match_records | arguments.left_id ← bước 10.result_id; arguments.right_id ← bước 9.result_id |
| 12 | derive | arguments.list_id ← bước 11.result_id |
| 13 | derive | arguments.list_id ← bước 12.result_id |
| 14 | derive | arguments.list_id ← bước 13.result_id |
| 15 | group_by | arguments.list_id ← bước 14.result_id |
| 16 | sort_of_list | arguments.list_id ← bước 15.result_id |
| 17 | adjust_list | arguments.list_id ← bước 16.result_id |
| 18 | answer | arguments.result.result_id ← bước 17.result_id |

Kết quả chỉ của fixture:

```json
{
  "id": "demo_balance",
  "type": "table",
  "answer": {
    "columns": [
      "bucket",
      "entity_count",
      "balance_total"
    ],
    "rows": [
      [
        "negative",
        1,
        -5
      ],
      [
        "zero",
        1,
        0
      ],
      [
        "positive",
        2,
        163
      ]
    ]
  }
}
```

Mọi action cụ thể nằm trong expected_actions của bundle JSON, đã được schema validator và engine thực thi. Không dùng placeholder L1/L2. Hạn chế: không có extract_scalar hay date_add trong conditions; ví dụ dùng match list một dòng hoặc derive cột mốc trước khi ghép.
