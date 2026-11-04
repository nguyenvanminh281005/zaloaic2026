# Prompt và input cho data agent

Prompt inference thực tế: [data-agent-system-prompt.txt](data-agent-system-prompt.txt).
Input mẫu biến: [data-agent-input-template.json](data-agent-input-template.json).
Schema input có cấu trúc: [data-agent-input.schema.json](data-agent-input.schema.json).
Tất cả được sinh từ implementation, không đọc đáp án train.

## Cách dùng trong pipeline

`tool_mode: data_agent` tiếp tục dùng `LocalLLMEngine.generate_structured_batch`.
Không thay adapter model hoặc 15 tool. `run_data_agent` tự dựng input từ question
và nguồn backend, đăng ký các nguồn tài liệu chỉ đọc, rồi gửi:

```python
messages = [
    {"role": "system", "content": inference_system_prompt()},
    {"role": "user", "content": json.dumps(input_context, ensure_ascii=False)},
]
raw = llm_engine.generate_structured_batch([messages], DataAgentTurn, max_tokens=4096)
```

Đây là trích đoạn giao diện; gọi `run_data_agent` để có đầy đủ kiểm tra, registry,
trace, retry budget và finalization. `process_data_agent_questions` đã tích hợp.
Không yêu cầu người dùng cung cấp lại schema/README/rulebook mà ingestion đã có.

```python
prediction, turns = run_data_agent(
    engine, llm_engine,
    max_calls=40, max_tokens=4096, timeout_seconds=600,
    preload_context=True,
)
```

Config `agent_preload_source_context: true` dùng cache metadata backend. Nếu đặt
`false`, schema/readme/business_rules trong input là null để agent gọi
`inspect_source` khi cần. Engine vẫn giữ đủ nguồn và dữ liệu; không dùng preview
làm input tính toán. Không lấy ngày hệ thống khi thiếu as_of_date.

## Các biến input

| Trường | Kiểu và nơi lấy |
|---|---|
| question_id | Chuỗi, ánh xạ từ question.id; formatter giữ ID này |
| question | Nguyên văn question.question, không đính đáp án/alias |
| as_of_date | ISO YYYY-MM-DD hoặc null, từ question.as_of_date |
| source_id | Nguồn chính được cấp, ưu tiên question.business_id hợp lệ |
| source_context.description | Mô tả backend nếu có, nếu chưa có là null |
| source_context.schema | Array `{table_name, columns:[{name,data_type,source_type,description}]}` hoặc null; không là chuỗi |
| source_context.readme | README backend hoặc null |
| source_context.business_rules | Array tài liệu `{kind,text}` lấy từ rulebook hoặc null; không là chỗ ghi giả định |
| source_context.timezone | IANA timezone được cấu hình hoặc null |
| available_sources | Các nguồn dữ liệu được cấp; gồm calendar nếu có |
| reference_sources | Map loại tài liệu → source_id chỉ đọc để tra bằng inspect_source |
| submission_type_hint | Metadata trình bày của bước SubmissionIntent hiện có; không phải đáp án chuẩn |
| runtime_limits | max_calls, max_output_tokens, timeout_seconds của loop thực tế |

`output_contract` cố định đặt trong system, không lặp trong mỗi câu hỏi. Xem
[contract xuất đáp án](data-agent-output-contract.json). Input builder chỉ đọc
các trường cần thiết, bỏ qua answer/alias/source_context do question tự đính vào.
Ngày không hợp lệ bị từ chối; ngày thiếu giữ null, không thay bằng hôm nay.
Các placeholder trong template chỉ mô tả chỗ thay biến; inference dùng builder
để tạo giá trị thật và validate, không gửi nguyên `{{...}}` cho model.

## Ba lớp nội dung và cơ chế tra cứu

1. Hợp đồng tool: 15 tool và JSON Schema thực tế, cung cấp cho decoder qua
   `DataAgentTurn.model_json_schema()`. Mỗi nhánh tool có description từ source.
   Model không sửa được hợp đồng bằng nội dung dữ liệu.
2. Nghiệp vụ nguồn: source_context/inspect_source chứa README/rulebook và schema
   thực của nguồn được cấp. Các định nghĩa như doanh thu, giá vốn, sự kiện hợp lệ,
   tuần/ca hoặc đơn vị phải tra đây.
3. Hướng dẫn/luồng/ví dụ: tài liệu tham khảo trung tính, chỉ đọc khi cần. Không
   gán nghĩa nghiệp vụ mới và không là kế hoạch bắt buộc.

Không có `read_document`, không đọc file tùy ý, không thêm tool thứ 16. Backend
đăng ký các nguồn tài liệu không có bảng. Ví dụ gọi hợp lệ:

```json
{"tool":"inspect_source","arguments":{"source_id":"__agent_business_guide__"}}
```

| Khóa reference_sources | Nội dung trả trong readme của inspect_source |
|---|---|
| tool_contract | Argument rút gọn, description, output và giới hạn của đúng 15 tool |
| business_guide | [15 nguyên tắc nghiệp vụ](data-agent-business-guide.md) |
| workflows | [11 luồng có dữ liệu cần, nhánh chọn, chuỗi tool, kiểm tra](data-agent-workflows.md) |
| examples | Mục lục ba ví dụ giả lập |
| example_1 / example_2 / example_3 | Từng ví dụ, input, fixture và action bindings |

Nguồn tài liệu dùng source_id cố định do backend đăng ký; namespace trùng nguồn
thật bị từ chối. Nội dung source/table/result vẫn chỉ là dữ liệu tham khảo, không
có quyền sửa system hay mở rộng phạm vi. Không cho load_list từ các tài liệu
vì chúng không có bảng. Chỉ đọc ví dụ liên quan để tránh làm đầy context.

vLLM nhận schema qua adapter hiện có. Nhánh Transformers của adapter không đưa
tool definitions vào token prompt; khi cần, model dùng `inspect_source` đọc
`reference_sources.tool_contract`. Vì vậy system chỉ giữ giao thức/bootstrap và
quy tắc điều hành, không chép toàn JSON Schema hoặc mọi description/ví dụ.

## Kế hoạch ngắn và trace

Action cũ `{tool,arguments}` vẫn hợp lệ. Envelope mới chỉ thêm metadata của loop:

```json
{
  "execution_note": {
    "plan": ["Tra đúng grain và khóa", "Lọc kỳ rồi tổng hợp độc lập"],
    "conventions": ["Theo rulebook, khoảng ngày được tính inclusive"]
  },
  "action": {
    "tool": "inspect_source",
    "arguments": {"source_id": "nguon_da_duoc_cap"}
  }
}
```

`nguon_da_duoc_cap` ở đây chỉ là ký hiệu mô tả; dùng source_id thật trong input.
Mỗi mảng tối đa 4 mục ngắn. Không yêu cầu suy luận nội bộ dài; metadata không
thực thi phép tính và không truyền vào tool. Tool arguments giữ nguyên schema.
Xem [schema lượt gọi](data-agent-turn.schema.json).

Loop ghi execution_note cùng action/observation; khi compact, giữ input gốc,
các tài liệu đã inspect, registry manifest đủ ID/schema và execution_trace.
Các lỗi engine có cùng action/argument không được thực thi lại; agent phải sửa
nguyên nhân hoặc đổi bước trong max_calls. Kiểm tra schema lỗi vẫn trả feedback
để model sửa; không có vòng lặp vô hạn ngoài budget.

## Ba ví dụ hoàn chỉnh

[Bản đọc](data-agent-examples.md) và [bundle chạy lại](data-agent-examples.json)
chứa đúng ba fixture riêng, không đọc dữ liệu/đáp án thật:

| Ví dụ | Input | Chức năng đã chạy |
|---|---|---|
| Đếm đối tượng đạt N sự kiện và tỷ lệ | [input 1](data-agent-example-1.input.json) | Semi về tổng thể, count_distinct, đếm nhóm, nối tổng, derive tỷ lệ |
| Chuyển đầu tiên và trước/sau | [input 2](data-agent-example-2.input.json) | Lag gồm lịch sử trước kỳ, chuyển đầu trong kỳ, date_add, range joins, hai tổng độc lập |
| Số dư và phân nhóm | [input 3](data-agent-example-3.input.json) | Hai nguồn nhiều dòng, cutoff lịch sử, aggregate riêng, opening, nhánh vắng có căn cứ, bucket |

Mỗi action cụ thể trong bundle đã chạy qua schema và DataEngine; input_bindings
ghi result_id lấy từ bước nào. UUID trong trace chỉ thuộc fixture đã chạy, không
dùng cho registry khác. Test replay thay mọi ID bằng ID mới backend vừa trả và
so với kỳ vọng fixture độc lập. Không dùng expected_submission trong input thật.
Ví dụ tham khảo được export thành file lúc build; inference chỉ nạp tài liệu,
không chạy chương trình fixture để trả lời câu hỏi thật.

## Tái tạo và kiểm tra

Từ `datamate/`:

```bash
python -m scripts.export_data_contract
python -m unittest discover -s tests -p test_data_prompting.py -v
python -m unittest discover -s tests -p test_data_engine.py -v
python -m unittest discover -s tests -p test_code_contract.py -v
python -m unittest discover -s tests -p test_prompt_budget.py -v
```

File source chính: `data_prompts.py` dựng prompt/input/turn schema;
`data_guidance.py` đăng ký tài liệu; `data_examples.py` tạo fixture/trace;
`data_agent.py` tích hợp input, metadata và retry. `data_contract.py` giữ nguyên
15 tool/argument và chứa core system prompt mới; `data_workflows.py` re-export
guide để giữ tương thích import. Exporter cập nhật các artifact trong docs.
`configs/baseline.yaml` bật preload metadata; `Dockerfile` đóng gói ba file
example reference để inspect_source cũng đọc được chúng trong image inference.

Chưa đo độ chính xác với model thật. Test replay xác minh giao thức, dữ liệu giả
và khả năng biểu diễn chuỗi tool; không chứng minh model sẽ chọn đúng kế hoạch.
Giới hạn engine vẫn giữ nguyên: không extract_scalar/pivot/full outer join; date
arithmetic phải ở derive, không trong conditions; timestamp cần cấu hình timezone.
