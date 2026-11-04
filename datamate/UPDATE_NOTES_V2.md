# DataMate update V2

Sửa luồng thực thi sau lượt chạy bị hồi quy:

- Bắt buộc kiểm tra thuộc tính cần hỏi trước khi gọi model: kênh bán, phương thức thanh toán, giới tính,
  địa chỉ khách và tay nghề nhân viên. Không lấy tổng tiền hay số đơn thay thuộc tính không được ghi.
- Tra giá trị các cột cần dùng trước khi lập plan; lookup mới phải được model đọc ở lượt sau trước khi chạy steps.
- Tool chuẩn tính trực tiếp các yêu cầu rõ về đếm đơn theo kỳ, công nợ, trả nợ, tuổi nợ và giá trị tồn kho.
  Nhận diện theo schema và rulebook; không có question ID, business ID hay gold trong mã xử lý.
  Rulebook thay đổi hoặc schema không đủ chắc thì trả về planner, không ép một công thức khác vào dữ liệu.
- Không ép kết quả 0 hoặc 100% thành abstain. Không chặn lọc ngưỡng trên kết quả đã nhóm.
- Không cắt token ở giữa prompt. Rút gọn các khối tài liệu trùng tại ranh giới mục, giữ schema/công thức/kỳ hỏi.
  Log từng lượt có `prompt_budget`. Định nghĩa liên quan được đặt cạnh câu hỏi.
- Tăng ngân sách đầu ra; không âm thầm bỏ phần cuối plan sau step thứ 8.

## Kiểm chứng local

- 24 unit test cho tool chuẩn và 3 test cho prompt budget đã chạy thành công, không cần GPU.
- 12 case kiểm chứng trực tiếp trên CSV/Excel/SQLite khớp gold. Chi tiết trong file local
  `outputs/reported_cases/standard_tool_checks.json` (không đưa file gold/kết quả vào runtime).
- Kiểm tra cú pháp Python và `git diff --check` thành công.
- Chưa chạy toàn bộ pytest với DuckDB và chưa chạy lại LLM trên 209 câu trong môi trường local này.
  Kiểm chứng tool trên nguồn không thay cho việc đo lại chất lượng mô hình.

## Kiểm tra sau khi upload

Giải nén vào đúng thư mục datamate, không chép lồng src/src hoặc tests/tests. Gói chỉ gồm code, test,
script và requirements; không chứa env, model, config GPU hay dữ liệu train.

```bash
source .venv-inference-cu128/bin/activate
python scripts/verify_code_sync.py
python -m unittest discover -s tests -p test_standard_tools.py -v
python -m unittest discover -s tests -p test_prompt_budget.py -v
python -m pytest tests -q
```

Các case đã dùng tool chuẩn có trạng thái log `answered_by_standard_tool` và trường `standard_tool`.
Case thiếu thuộc tính có trạng thái `unanswerable_missing_attribute`. Các câu khác tiếp tục dùng planner.
Khi chạy lại inference, chọn output mới để không trộn submission cũ.
