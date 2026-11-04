# Đánh giá và sửa agent SQL/Python

Đã rà luồng `run_pipeline → process_code_agent_questions → CodeAgentTools`, executor,
SQL guard, ingest/metadata, model/context budgeting, submission, scripts eval/replay,
sampling và SFT. Pipeline nhập dữ liệu DuckDB, model và backend được giữ nguyên.
Các module relational/atomic cũ vẫn còn cho regression test và helper chẩn đoán;
chúng không được đăng ký làm tool của agent mới. Chưa xóa toàn bộ mã legacy.

## Phần tham khảo và phần thiết kế riêng

Đã đọc [zz_agent_v2.py](https://github.com/zhezh/kddcup2026_champion/blob/main/src/data_agent_baseline/zz_agent_v2.py),
[scaffold_tool.py](https://github.com/zhezh/kddcup2026_champion/blob/main/src/data_agent_baseline/tools_v2/scaffold_tool.py)
và [solver_agent.py](https://github.com/zhezh/kddcup2026_champion/blob/main/src/data_agent_baseline/agents_v2/solver_agent.py).
Phần tham khảo: tạo trước solver, dùng cùng SQL runtime khi khám phá và giải, rút gọn
mô tả bảng mà không bỏ quyền truy cập, lưu lịch sử và tránh dùng kết quả cũ khi thử lại.
Không sao chép bước import dữ liệu, agent video, multi-agent voting, API model hay
quy tắc chấm CSV của repository đó.

Thiết kế riêng của DataMate: broker truy vấn database DuckDB đang có trong process
cha; Unix RPC; result_id bất biến trong workspace câu hỏi; sandbox filesystem/seccomp;
schema tool theo từng action; submit kiểm tra kết quả theo run/version của solver.
Không coi các phần này là cơ chế bảo mật được bảo đảm bởi mã tham khảo.

## Lỗi đã tìm và sửa

| Vấn đề trong source nhận được | Sửa đổi |
|---|---|
| `describe_table` dùng lại biến columns trong vòng lặp constraint | Tách constraint_columns; giữ đủ metadata cột |
| number bị ép số nguyên khi submit | Cho số tối đa 2 chữ số thập phân; từ chối mất độ chính xác thay vì tự sửa |
| Có thể submit SQL khám phá mà solver chưa giải | Chỉ nhận result từ run_code thành công của version hiện tại; chống submit hai lần |
| JSON schema chỉ ràng buộc tên tool, arguments là dict tự do | Schema từng tool ràng buộc trường bắt buộc, kiểu và extra fields; cache schema |
| JSON record mất ô nếu SQL có hai cột trùng alias | Báo lỗi yêu cầu alias rõ, không ghi đè ô |
| Cho mọi bảng trùng tên CTE đi qua guard | Kiểm tra scope CTE; schema-qualified relation vẫn phải thuộc allowlist |
| Quyền DuckDB chỉ cấu hình ở ingest | Executor tự tắt external access và extension auto-load/install; DuckDB kiểm tra statement type |
| Sandbox mount host root read-only, vẫn lộ nhiều file ngoài phạm vi | Mount runtime cần thiết và workspace; không mount root/dataset/home đầy đủ |
| Giới hạn ghi chủ yếu qua polling, preexec_fn dùng sau fork parent nhiều thread | Output tmpfs có quota; resource limits trong interpreter mới; seccomp chặn child process/thread/exec |
| run_code trả ok dù child thất bại | Error có cấu trúc kèm exit status, stderr và traceback; kết quả failed run không đủ điều kiện submit |
| run_code trả cả artifact cũ, stdout có thể che mất result IDs khi bị cắt | Chỉ liệt kê kết quả mới, ưu tiên latest_result_id/run metadata trước output |
| Lặp đọc tài liệu hoặc chạy lại code đã sửa bị dừng oan | Theo dõi lỗi cùng action + code version; nhắc trước khi dừng lỗi lặp |
| Tóm tắt cũ cắt đuôi chuỗi JSON, làm mất luật/schema | Giữ JSON hợp lệ và chứng cứ nguyên văn có giới hạn; không xóa câu hỏi dài |
| Preview không báo cắt khi bảng lớn hơn mẫu | Đọc thêm một dòng để phát hiện cắt mẫu; không áp LIMIT lên kết quả tính toán |
| Format string/date/list làm đổi hoặc từ chối dữ liệu hợp lệ | Giữ chuỗi, thứ tự, trùng lặp, list/table rỗng và NULL cells; kiểm tra date nghiêm |
| Date/Decimal khi đi qua JSON có thể mất kiểu | Tag lossless cho Decimal/date/time/datetime, xử lý pd.NA/pd.NaT |
| SFT CLI vẫn gọi API teacher và dùng tool contract cũ | Sinh bằng local run_pipeline; harvest/train dùng code_agent; sampler đọc trace mới |

Không thêm công thức nghiệp vụ, lookup ID câu hỏi hay đáp án chuẩn vào tool.
Ingest vốn đã tắt external access: thay đổi executor là bảo đảm thêm tại biên thực thi,
không phải khẳng định source trước đó cho mọi SQL đọc file tự do.

## Bộ tool hiện tại

Mọi argument bên dưới đều bắt buộc. Kiểu int là strict int, không nhận boolean.
Tên bảng agent thấy là tên schema-qualified, ví dụ `main.sales`.

| Tool | Argument |
|---|---|
| list_tables | `{}` |
| describe_table | table_name: str |
| preview_table | table_name: str, limit: int |
| search_values | table_name: str, column_name: str, query: str, limit: int |
| list_documents | `{}` |
| search_documents | query: str, limit: int |
| read_document | document_id: str, start_line: int, end_line: int |
| execute_sql | sql: str |
| read_code | start_line: int, end_line: int |
| replace_code | start_line: int, end_line: int, replacement: str |
| run_code | `{}` |
| submit_answer | result_id: str, answer_type: number/percent/string/date/boolean/list/table/unanswerable/abstain |
| inspect_result (mới) | result_id: str, offset: int, limit: int |

`inspect_result` giúp kiểm tra kết quả Python/SQL đã lưu, có phân trang, không bắt model
đọc toàn bộ dữ liệu hoặc tự tính. Không thêm tool nghiệp vụ chồng lên SQL/Python.
Schema máy đọc đầy đủ: [code-agent-tools.schema.json](code-agent-tools.schema.json).
System prompt tiếng Việt đầy đủ: [code-agent-system-prompt.txt](code-agent-system-prompt.txt).

## File đã sửa trong lượt rà soát

- Runtime: `src/code_agent.py`, `src/executor.py`, `src/sql_guard.py`, `src/prompt_budget.py`.
- Tách mới: `src/agent_contract.py`, `src/result_contract.py`, `src/code_sandbox.py`.
- Luồng gọi: `scripts/inference_preflight.py`, `scripts/eval_hard.py`, `scripts/sample_plans.py`.
- SFT: `scripts/generate_sft_data.py`, `scripts/harvest_verified_sft.py`, `scripts/train_sft_lora.py`, `scripts/run_distill_sft_data.sh`.
- Kiểm tra: `scripts/check_code_runtime.py`, `tests/test_code_contract.py`, `tests/test_code_agent.py`, `tests/test_result_prompts.py`.
- Cấu hình/tài liệu: `configs/baseline.yaml`, `Dockerfile`, `README.md`, `SSH_INFERENCE.md`, thư mục `docs/`, manifest đồng bộ.

Không commit, hoàn tác hay ghi đè các thay đổi khác đang có trong workspace.

## Kiểm chứng và giới hạn

Đã chạy 11 unittest thực tế trên Python 3.12 với pandas/Pydantic: schema action,
serialization, Decimal, date, shape/type/status, empty/NULL/order, bảo toàn câu hỏi
khi compact, cấu trúc mount và kiểm tra chồng lấn dữ liệu/runtime đều qua.
Hai test sandbox command dùng mock platform/lookup; chúng không phải thử sandbox Linux.
Toàn bộ Python source/tests/scripts được parse AST; bootstrap ghép với resource/seccomp
được compile. Bash syntax và git diff --check qua.

Chưa chạy được pytest/DuckDB/Linux integration: môi trường hiện tại thiếu pytest,
DuckDB và sqlglot; pip bị chặn mạng, WSL bị từ chối, Docker daemon không chạy.
Không khẳng định SQL guard, bwrap/seccomp hay toàn bộ pipeline đã qua integration test.

Trên server, chạy bằng env inference đã hoạt động:

```bash
.venv-inference-cu128-clean/bin/python -m unittest discover -s tests -p test_code_contract.py -v
.venv-inference-cu128-clean/bin/python scripts/check_code_runtime.py
.venv-inference-cu128-clean/bin/python -m pytest tests/test_code_agent.py tests/test_code_contract.py -q
```

Smoke test dùng DuckDB và process Linux thật, không nạp LLM/GPU: tổng hợp, JOIN,
metadata/tra giá trị/tra luật, lỗi cú pháp rồi sửa, Python Decimal, giới hạn filesystem/
process/network, xuất artifact, nộp kết quả, structured missing-data và timeout.
Nó fail khi sandbox không khả dụng; không giả lập thành công.

Máy Linux cần bwrap hỗ trợ `--size` (0.8 trở lên), libseccomp2 và user namespaces.
Bubblewrap 0.6.x có thể có trong Ubuntu cũ nhưng không hỗ trợ quota này; cần admin
nâng cấp. Preflight kiểm tra capability thực tế trước khi tải trọng số.

Giới hạn còn lại: timeout cả câu hỏi được kiểm tra trước/sau generate, chưa ngắt cứng
được lời gọi GPU LLM đang chạy mà không khởi động lại engine. DuckDB dùng interrupt;
connection bị vô hiệu nếu query không dừng trong thời gian chờ. Kết quả nộp có provenance
không chứng minh công thức nghiệp vụ đúng. Chưa chạy lại 209 câu hoặc đo cải thiện điểm.
Replay tool trace có result_id ngẫu nhiên chưa bảo đảm tái hiện chính xác trajectory cũ;
dùng lượt inference mới để đánh giá chất lượng, không coi replay là benchmark tương đương.
Adapter LoRA đã train theo tool cũ cần đánh giá lại với contract mới; không tự thay model/adapter.

Tự đánh giá: accuracy 4/5 (11 unit tests có thật, integration chưa có), completeness 3/5
(cần môi trường Linux và dữ liệu/GPU để hoàn tất kiểm chứng), clarity/actionability/conciseness
đều 4/5 (schema, prompt, file và lệnh cụ thể nhưng báo cáo còn dài). Trung bình 3.8/5.
Ưu tiên tiếp theo: chạy smoke test Linux, chạy toàn bộ pytest, rồi inference mới 209 câu
và so sánh bằng compare_predictions. Người dùng nên xem đây là patch đã kiểm tra contract,
chưa phải chứng nhận runtime/safety hoặc bằng chứng tăng điểm.


## Follow-up: LLM answer relevance review

Added `src/answer_relevance.py`, integrated before the submission write in code_agent,
updated the agent prompt/configuration and preserved question context when budgeting the
judge request. No additional service/model or domain-specific classifier was added.
The judge checks semantic relevance only; its verdict is not an accuracy score.
Clear mismatch returns repair feedback without writing. Uncertain is an explicit warning;
invalid model output is an error and never silent approval. Each new candidate has one
judge call; caching and a separate call budget prevent repeated judging of unchanged results.

Eight new unittest cases passed with a fake engine; the 11 contract regressions also passed.
They check scope/payload, caching, revised context, uncertainty, malformed/backend errors,
review budget, truncation and preserving judge input under context limits. Added DuckDB-backed
submission-blocking/repair/warning tests and updated the loop fixture for the new judge request;
these pytest integrations and real-model judge behavior remain unverified locally because
DuckDB/pytest are unavailable. No claim of actual judge classification quality is made.

Self-review for this follow-up: accuracy 4/5 (contract tested, real model untested), completeness
4/5 (submit hook, feedback, config, prompt/schema and trace covered; integration pending),
clarity/actionability/conciseness 4/5 each. Mean 4.0/5. Highest-impact next check is the
submission integration on Linux, then an inference sample to inspect false rejections.


## Server follow-up: bubblewrap 0.6.1

The server reported 34 passing tests and one blocked real-process test, plus the smoke
failure identifying missing --size support. Added setup_sandbox.sh to build upstream
0.13.1 in .tools/bubblewrap with its published SHA256. Runtime, smoke test and integration
test select the same project-local executable (or DATAMATE_BWRAP override).
System bubblewrap and the inference environment are not replaced. Required build packages
are listed explicitly. Locally, 13 contract tests pass, including two new executable-selection
regressions; shell syntax and diff checks pass. The Linux build/runtime remains unexecuted
here. No claim that the server's remaining integration test has passed yet.
Self-review: accuracy/completeness/clarity/actionability/conciseness 4/5 each (4.0 mean);
remaining improvement is to execute the native build and smoke test on the server.


Installer follow-up: default installation now targets the selected virtualenv, and missing
libcap-dev/libcap2 can be downloaded/extracted without sudo. Explicit C_INCLUDE_PATH and
LIBRARY_PATH address pkg-config omitting standard include/library paths in the local sysroot.
Shell syntax checked; native build remains unverified locally.
