# Current structured data-agent server path

Use [DATA_AGENT_SERVER.md](docs/DATA_AGENT_SERVER.md) for installation and prediction
on `209_cau_hoi.txt`. The new entrypoints are `setup_data_agent_server.sh` and
`run_predict_209.sh`; they preserve GPU allocation, select the new 15-tool agent
and do not require reference answers for prediction. The older instructions below
describe legacy entrypoints and datasets.


---

# Chạy DataMate qua SSH trên Linux + GPU NVIDIA

Các lệnh dưới đây chạy từ thư mục `zaloaic2026/datamate`.
Đưa dữ liệu train của ban tổ chức vào `zaloaic2026/data/datamate/train/`, gồm
`questions.jsonl`, `answers.jsonl`, `rulebook.md`, thư mục `data/` và `calendar.csv` nếu có.
Danh sách câu hỏi đã nằm trong repo: `datamate/List_distinct_query.txt` (chú ý chữ L hoa).
Danh sách này chứa ID câu hỏi trong train, không chứa dữ liệu bảng.

## Cài một lần (cần Internet)

```bash
cd /duong/dan/zaloaic2026/datamate
nvidia-smi
bash scripts/setup_inference.sh
```

Script tạo `.venv-inference`, cài dependency và tải
`Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` vào `models/Qwen2.5-Coder-14B-Instruct-AWQ`,
đúng đường dẫn của `configs/baseline.yaml`. Model hỗ trợ tối đa 32,768 positions;
profile mặc định dùng context 16,384 trên GPU khoảng 16GB và 24,576 trên GPU có
tối thiểu 26GB, để dành VRAM cho weights và KV cache.
Script cài môi trường không cần sudo. Cần Python 3.10–3.13 có hỗ trợ venv,
khuyến nghị 3.11/3.12. Agent chạy `solver.py` trong sandbox bubblewrap nên máy
chủ phải có `bwrap` và cho phép tạo namespace; preflight `check` xác minh cả hai.
Nếu thiếu hoặc namespace bị chặn, nhờ quản trị viên cài/cấu hình; inference không
chạy code theo phương án unsandboxed.
Nếu Python mặc định không phù hợp: `PYTHON_BIN=python3.11 bash scripts/setup_inference.sh`.
Nếu đã chép đủ model lên server: `bash scripts/setup_inference.sh --skip-download`.
Script dùng cách cài uv với `--torch-backend auto` theo
[hướng dẫn vLLM](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/),
và giữ `vllm==0.26.0` từ script cũ của dự án. Có thể đặt `VLLM_SPEC` và
`TORCH_BACKEND` theo môi trường của trường; tính tương thích cần kiểm tra trên GPU thực tế.

## Dự đoán và chấm điểm tập list_query

```bash
# Chỉ chọn GPU được cấp cho bạn; bỏ dòng này nếu scheduler đã đặt sẵn.
export CUDA_VISIBLE_DEVICES=0
bash scripts/run_inference.sh check
bash scripts/run_inference.sh list_query \
  --ids List_distinct_query.txt \
  --train-dir ../data/datamate/train \
  --output-dir outputs/list_query
```

Agent dùng DuckDB SQL tự do (read-only) và `solver.py` riêng cho từng câu hỏi.
Code Python có giới hạn thời gian/bộ nhớ/dung lượng, chỉ ghi vào thư mục output
riêng, và không có network namespace. Ngân sách được đặt trong `configs/baseline.yaml`.
Kết quả: `outputs/list_query/submission.jsonl`; log từng câu:
`outputs/list_query/logs/`; log console: `outputs/run_logs/`.
Cuối lệnh có điểm PA so với đáp án train. Đây là inference mới bằng LLM.
Nếu adapter LoRA tương thích với Qwen2.5-Coder tại `models/datamate-qwen-lora` tồn tại, code tự nạp adapter đó.
Các script tự chọn venv, chạy offline và kiểm tra model/data trước khi inference.
Lệnh `check` chưa nạp model vào VRAM; lần inference đầu mới xác nhận đủ bộ nhớ.
Chạy lại thì dùng thư mục output mới, ví dụ `--output-dir outputs/list_query_v2`.

## Lỗi driver CUDA khi khởi tạo vLLM

Nếu log có `Using V2 Model Runner`, rồi `cudaHostGetDevicePointer failed:
CUDA driver version is insufficient for CUDA runtime version`, thử tắt V2 runner.
Launcher mặc định đặt `VLLM_USE_V2_MODEL_RUNNER=0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`
và dùng multiprocessing `spawn`; biến môi trường do bạn đặt vẫn được ưu tiên.
[vLLM 0.26 hỗ trợ biến chọn runner này](https://docs.vllm.ai/en/v0.26.0/configuration/env_vars/).
Với bản script cũ trên server, có thể thử ngay mà không cài lại môi trường:

```bash
cd ~/Doft/datamate/zaloaic2026/datamate
CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  bash scripts/run_inference.sh list_query \
  --ids List_distinct_query.txt \
  --train-dir train/train \
  --output-dir outputs/list_query_retry
```

Đây là cách tránh đường khởi tạo UVA của V2, chưa đảm bảo mọi kernel đều tương thích.
Nếu vẫn lỗi driver, lấy thông tin `nvidia-smi` và nhờ quản trị viên cập nhật driver,
hoặc dùng bộ wheel vLLM/PyTorch/CUDA tương thích với driver hiện tại.
`torch.cuda.is_available()` và phép tính CUDA đơn giản có thể chạy được trong khi
API ánh xạ bộ nhớ của vLLM vẫn thất bại.
Lỗi thiếu `gptqmodel` là lỗi thứ hai của Transformers fallback; cài gói này không
sửa lỗi driver của vLLM. Không bật `DATAMATE_ALLOW_DRY_RUN=1` để xử lý lỗi này,
vì chế độ đó chỉ tạo câu trả lời abstain.

Máy có nhiều loại GPU: dùng `nvidia-smi --query-gpu=index,uuid,name --format=csv`
để xác định GPU được cấp; có thể đặt `CUDA_VISIBLE_DEVICES=GPU-...` bằng UUID.
Không dựa vào số thứ tự GPU trong log trước khi thay đổi `CUDA_DEVICE_ORDER`.

## Giữ tiến trình khi mất kết nối SSH

```bash
mkdir -p outputs
nohup bash scripts/run_inference.sh list_query \
  --ids List_distinct_query.txt \
  --train-dir ../data/datamate/train \
  --output-dir outputs/list_query \
  > outputs/list_query.nohup.log 2>&1 < /dev/null &
echo "PID: $!"
tail -f outputs/list_query.nohup.log
```

`Ctrl+C` thoát xem log; tiến trình nohup vẫn chạy. Nếu trường dùng Slurm/PBS,
đưa lệnh `bash scripts/run_inference.sh ...` vào job GPU được cấp thay vì chạy ở login node.

## Chấm lại kết quả đã có (không gọi LLM)

```bash
PYTHONPATH=. .venv-inference/bin/python scripts/eval_hard.py \
  --mode score --ids List_distinct_query.txt \
  --train-dir ../data/datamate/train \
  --submission outputs/list_query/submission.jsonl
```


## SQL/Python agent runtime

The current pipeline requires `bubblewrap >= 0.8` (tmpfs `--size` support) and `libseccomp2` on Linux, with user namespaces
available. Install those host packages with your administrator, then check the complete
DuckDB/Python path without loading the model:

```bash
.venv-inference-cu128-clean/bin/python scripts/check_code_runtime.py
```

Run the 209-question list with the same model environment after that check passes:

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH PYTHONNOUSERSITE=1 \
  DATAMATE_VENV="$PWD/.venv-inference-cu128-clean" \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  bash scripts/run_inference.sh list_query --ids List_distinct_query.txt \
  --train-dir train/train --output-dir outputs/code_agent_209
```

Each question log includes tool calls, RPC SQL, solver version, submission provenance and
an artifact directory containing solver.py, question metadata, results and persisted output.
Use a new output directory to compare with the previous run. Inference preflight checks a
real namespace/seccomp probe; passing it does not substitute for the full smoke test above.


For hosts with bubblewrap 0.6.x, install build prerequisites, then build the pinned
upstream release into the project-local tool directory:

```bash
sudo apt-get install build-essential pkg-config libcap-dev meson ninja-build curl xz-utils libseccomp2
bash scripts/setup_sandbox.sh
.tools/bubblewrap/bin/bwrap --version
.venv-inference-cu128-clean/bin/python scripts/check_code_runtime.py
```

DataMate selects `.tools/bubblewrap/bin/bwrap` automatically; `DATAMATE_BWRAP` can
explicitly select another executable. This installer does not reinstall the inference env.
The source archive is verified against the SHA256 published in the upstream release.
