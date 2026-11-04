# Cài trên server và predict 209 câu

Chạy từ `zaloaic2026/datamate` trên server Linux có NVIDIA GPU đã được cấp.
Source/scripts/configs/docs/tests và `209_cau_hoi.txt` cần có trên server.
Không chép venv Windows sang Linux. Dữ liệu phải có các bảng thực tế; danh sách
209 câu không thay thế được dataset. Nếu upload bằng SCP/ZIP, giữ newline LF
cho các file `.sh` (các script triển khai mới và dependency shell đã dùng LF).

## Luồng nhanh

```bash
cd /duong/dan/zaloaic2026/datamate

# Nếu scheduler đã cấp GPU bằng CUDA_VISIBLE_DEVICES thì giữ nguyên.
# Nếu tự chọn GPU, dùng GPU được cấp cho bạn, ví dụ:
export CUDA_VISIBLE_DEVICES=2

PYTHON_BIN=python3.12 bash scripts/setup_data_agent_server.sh

# Chỉ kiểm tra danh sách và dữ liệu; không nạp model, không đọc answers.jsonl.
bash scripts/run_predict_209.sh --prepare-only

# Thử 3 ID đầu trong danh sách để kiểm tra nạp model/VRAM/trace.
bash scripts/run_predict_209.sh --limit 3 --output-dir outputs/data_agent_smoke_v1

# Chạy đủ 209 câu, output riêng.
bash scripts/run_predict_209.sh --output-dir outputs/data_agent_209_v1
```

Python 3.10–3.13 cần có `venv`/`ensurepip`; khuyến nghị dùng 3.11 hoặc 3.12.
Nếu thiếu gói venv hoặc driver, cần môi trường máy chủ được cài sẵn các thành phần
đó; script không chạy sudo, cài driver hay thay CUDA hệ thống.

Dataset được tự tìm theo thứ tự: `train/train`, `../data/datamate/train`, `train`.
Đường dẫn trong tham số tính từ `datamate/`. Có thể chỉ rõ:

```bash
bash scripts/run_predict_209.sh \
  --data-dir /data/datamate/train \
  --ids 209_cau_hoi.txt \
  --output-dir outputs/data_agent_209_v2
```

Dataset cần `questions.jsonl`, `rulebook.md`, `data/<business_id>/` và
`calendar.csv` nếu câu hỏi cần lịch được cấp. `answers.jsonl` chỉ dùng để chấm
sau predict; không có file này vẫn predict được.

## Script cài môi trường và model làm gì?

`setup_data_agent_server.sh` dùng venv riêng `.venv-data-agent`, gọi installer
hiện có với `configs/data-agent-server.yaml`, cài dependencies, kiểm tra pip/CUDA
kernels, tải model, export prompt/schema/tài liệu, chạy các suite liên quan và
kiểm tra model files. Model mặc định giữ theo dự án:
[Qwen/Qwen2.5-Coder-14B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-AWQ).

Config server chọn `data_agent`, `lora_path: null`: không tự nhặt adapter cũ
SQL/Python ở thư mục model. Chỉ dùng `DATAMATE_LORA_PATH` khi chủ động chọn một
adapter phù hợp bộ tool mới. Adapter model trong source được giữ nguyên.

Stack mặc định giữ `vllm==0.26.0` của installer hiện có, dùng `uv pip` với
`--torch-backend auto`, theo
[hướng dẫn vLLM](https://docs.vllm.ai/en/v0.26.0/getting_started/installation/gpu/).
Lựa chọn index PyTorch không tự bảo đảm mọi CUDA API của vLLM tương thích driver;
preflight chạy kernel thực tế và smoke run mới kiểm tra nạp model vào VRAM.

Với server cần bộ CUDA 12.8 đã dùng trong dự án, chọn venv riêng:

```bash
DATAMATE_VENV=.venv-data-agent-cu128 PYTHON_BIN=python3.12 \
  bash scripts/setup_data_agent_server.sh --stack cu128

DATAMATE_VENV=.venv-data-agent-cu128 \
  bash scripts/run_predict_209.sh --limit 3 --output-dir outputs/data_agent_cu128_smoke
```

Tùy chọn này dùng wheel vLLM 0.15.0 CUDA 12.8 được chỉ định rõ từ
[release chính thức](https://github.com/vllm-project/vllm/releases/tag/v0.15.0),
không chỉ thêm index cu128 cho một wheel vLLM bất kỳ. Không đổi stack ngay trong
venv của stack khác. `VLLM_SPEC`/`TORCH_BACKEND` vẫn cho phép override có chủ đích.
Khả năng chạy thực tế cần kiểm tra trên GPU/driver server, chưa được xác nhận ở
môi trường Windows đang viết source này.

Các biến/option hữu ích:

| Lựa chọn | Tác dụng |
|---|---|
| PYTHON_BIN | Python dùng tạo venv |
| DATAMATE_VENV | Venv cài/chạy, phải dùng cùng giá trị ở hai lệnh |
| CUDA_VISIBLE_DEVICES | Mặc định GPU 2; giữ giá trị nếu scheduler/người dùng đã đặt |
| DATAMATE_MODEL_PATH | Model local khác, dùng nhất quán khi setup/run |
| MODEL_REPO | Repo tải model; nếu đổi model phải dùng config/declared_params tương ứng |
| HF_TOKEN | Xác thực Hugging Face khi cần, script không ghi token vào manifest |
| --config FILE | Config setup/run; default configs/data-agent-server.yaml |
| --skip-download | Model đã có local, bỏ bước tải; cuối setup vẫn kiểm tra model files |
| --skip-tests | Bỏ suite Python trong setup; vẫn chạy preflight |

Ví dụ model đã được chép sẵn:

```bash
DATAMATE_MODEL_PATH=/models/Qwen2.5-Coder-14B-Instruct-AWQ \
  bash scripts/setup_data_agent_server.sh --skip-download

DATAMATE_MODEL_PATH=/models/Qwen2.5-Coder-14B-Instruct-AWQ \
  bash scripts/run_predict_209.sh --limit 3
```

Chế độ data agent không thực thi SQL/Python từ model nên không yêu cầu bubblewrap.
Các script legacy dùng code_agent vẫn giữ kiểm tra sandbox riêng.

## Chọn đúng 209 câu và kiểm tra kết quả

Nếu preflight của Torch 2.11/cu129 + vLLM 0.26 báo driver insufficient dù
phép toán Torch chạy được, chuyển sang venv mới thay vì đổi riêng Torch trong
venv cũ:

```bash
export CUDA_VISIBLE_DEVICES=2
export DATAMATE_VENV="$PWD/.venv-data-agent-cu128"
unset VLLM_SPEC TORCH_BACKEND
PYTHON_BIN=python3 bash scripts/setup_data_agent_server.sh --stack cu128
bash scripts/run_predict_209.sh --limit 3 --output-dir outputs/cu128_gpu2_smoke_v1
```

Nhánh `--stack cu128` chỉ định wheel vLLM 0.15.0 và backend cu128; release này
[yêu cầu Torch 2.9.1](https://github.com/vllm-project/vllm/blob/v0.15.0/requirements/cuda.txt).
Script mới tự chọn `.venv-data-agent-cu128` nếu chưa đặt DATAMATE_VENV.
Giữ nguyên export venv khi predict để không quay về venv cu129 cũ. GPU 2 ở host
hiện thành GPU 0 bên trong tiến trình là hành vi ánh xạ thiết bị bình thường.
Chưa biết driver cụ thể thì không bảo đảm CUDA 12.8 sẽ chạy: nếu vẫn lỗi, thu
`nvidia-smi --query-gpu=index,name,driver_version --format=csv` và LD_LIBRARY_PATH
để kiểm tra driver hoặc thư viện libcuda đang được nạp. CUDA minor compatibility
có giới hạn về tính năng/PTX theo
[tài liệu NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

`scripts/predict_209.py` đọc ID ở đầu mỗi dòng `[q_...]`, bỏ qua ID vô tình nằm
trong nội dung câu hỏi. Nó kiểm tra đúng 209 ID duy nhất, ID tồn tại trong
questions.jsonl và thư mục nguồn từng business tồn tại trước khi nạp model.
`--limit 3` chọn ba ID đầu của chính danh sách 209, không phải ba câu đầu corpus.
Danh sách thay thế cần khai báo `--expected-count N` đúng số ID dự định chạy.

Predict dùng model local/offline sau setup, yêu cầu backend thật là vLLM. Nó từ
chối dry-run và không coi Transformers fallback/abstain-only là một lần inference
GPU thành công. Nguồn và câu hỏi đi qua pipeline data agent hiện có; không đọc
đáp án chuẩn vào model. Không có sửa câu hỏi/công thức riêng cho danh sách 209.

Mỗi output directory có:

| File/thư mục | Nội dung |
|---|---|
| submission.jsonl | Đáp án theo contract hiện có |
| logs/<question_id>.json | Input, action, execution_note, observation, lineage hoặc lỗi |
| run_manifest.json | ID được chọn, hash danh sách/questions/config, số business |
| selected_ids.txt, selected_questions.jsonl | Tập chạy được chốt, chỉ các trường question dùng ở inference |
| run_config.yaml, effective_config.yaml | Config yêu cầu và config hiệu lực |
| runtime.json | Backend thực tế, profile GPU, model/adapter path |
| summary.json | Số đáp án, kiểu trả, ID thiếu, lỗi execution/tool, câu không có tool trace, điểm khi có reference |
| score.json | Correct/wrong/abstain và PA trên toàn tập được yêu cầu |

Console log nằm ở `outputs/run_logs/predict_209_*.log`. Agent in tiến độ từng câu,
số tool calls và thời gian; không phải đợi xong cả business mới thấy tiến độ.
Setup lưu package lock tại `outputs/setup/requirements-inference.lock.txt`.

Không ghi đè submission cũ; chạy lại phải dùng output directory mới. `run.lock`
ngăn hai job ghi cùng thư mục. Sau khi kill cứng, kiểm tra PID ghi trong lock
trước khi xử lý lock đó; không có tự xóa lock của job khác.

Nếu có answers.jsonl, script chấm **sau khi predict xong**. Có thể tắt:

```bash
bash scripts/run_predict_209.sh --no-score --output-dir outputs/predict_without_score
```

Chấm lại không cần GPU/model:

```bash
bash scripts/run_predict_209.sh --score-only --output-dir outputs/data_agent_209_v1
```

Score-only dùng manifest của lần chạy, kể cả smoke 3 câu. Mẫu số điểm là toàn bộ
ID được yêu cầu; ID thiếu được tính abstain và báo incomplete, không âm thầm chấm
ít hơn 209. Duplicate/ID ngoài tập bị từ chối. Predict lỗi giữa chừng vẫn giữ
submission/log đã ghi; có thể score partial để kiểm tra, nhưng command trả mã lỗi
cho tập chưa đủ. Không tự resume hay nối đáp án vào submission cũ.

## Chạy nền khi SSH ngắt

```bash
mkdir -p outputs
nohup bash scripts/run_predict_209.sh \
  --data-dir train/train \
  --output-dir outputs/data_agent_209_background \
  > outputs/data_agent_209.nohup.log 2>&1 < /dev/null &
echo "PID: $!"
tail -f outputs/data_agent_209.nohup.log
```

CUDA_VISIBLE_DEVICES và DATAMATE_VENV đã export sẽ được giữ. Mỗi lần chạy mới
cần output directory mới, cả khi lần trước chưa hoàn tất.

## Xác minh tại workspace

Đã chạy `--prepare-only` trên danh sách thật: đủ **209 ID / 28 businesses**, không
nạp model và không đọc answers.jsonl. Bộ `test_server_209.py` có 14 test đạt,
gồm chọn đúng tập, không lấy ID trong question text, kiểm tra trước GPU, chống
ghi đè/concurrency, chấm cả ID thiếu và dispatch smoke. Bash syntax/help của năm
script liên quan đã kiểm tra bằng Git Bash; các shell file triển khai dùng LF.

Chưa cài vLLM/tải weights hoặc chạy GPU inference trong workspace Windows này.
Các kiểm tra CUDA/model load và chất lượng trên 209 câu cần chạy bằng các lệnh
trên server; chưa có điểm PA hay độ chính xác để báo.
