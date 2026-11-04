# Đưa DataMate lên server và train từ đầu

Kiểm tra ngày 01/11/2026: đã có script QLoRA/LoRA, kiểm tra định dạng dữ liệu,
checkpoint và resume. Chưa xác nhận một bước train GPU thành công. Log
`outputs/lora_smoke/run.log` mới ghi tới bước tải PyTorch; chưa có metrics hay
adapter của lần thử đó. Phiên kiểm tra không chạy được WSL (Access denied), cũng
không có Python Windows khả dụng để chạy lại unit test.

Chưa có `outputs/sft_data/sft_train_verified.jsonl` trong bản hiện tại. 133 log
ở `list_query_cu128/logs` dùng contract cũ `query`, không dùng để train contract
`code_agent`. File `outputs/lora_smoke/synthetic_train.jsonl` chỉ là mẫu kỹ thuật,
không dùng train chất lượng. Vì vậy cần hoàn thành bước dữ liệu và smoke test
bên dưới trước khi chạy dài.

Các lệnh server dùng Bash, chạy từ thư mục `datamate`. Giả định Linux x86_64,
Python 3.10–3.12, GPU NVIDIA và driver hỗ trợ CUDA 12.8. Dùng một GPU trước;
VRAM của hai GPU không tự cộng lại khi chạy lệnh `python` bên dưới.

## 1. Chép những gì lên server

Chép **toàn bộ thư mục `zaloaic2026/datamate` hiện tại**, bao gồm `src/`,
`scripts/`, `configs/`, `tests/`, `docs/`, các file requirements và `train/train/`.
Không chỉ chép các zip vá lỗi cũ. Không cần chép `.venv-*`, `__pycache__` hay
`.pytest_cache`; môi trường Linux phải cài lại. Model có thể tải lại trên server.

Ví dụ đóng gói từ PowerShell tại `C:\work\zalo_AI` (cần tar và OpenSSH client):

```powershell
tar -czf datamate-train-server.tar.gz --exclude=".venv-*" --exclude="__pycache__" --exclude=".pytest_cache" -C zaloaic2026 datamate
scp datamate-train-server.tar.gz USER@SERVER:~/
```

Thay `USER@SERVER` bằng tài khoản SSH thực tế. Trên server:

```bash
mkdir -p ~/datamate-work
tar -xzf ~/datamate-train-server.tar.gz -C ~/datamate-work
cd ~/datamate-work/datamate
ls train/train/{questions.jsonl,answers.jsonl,rulebook.md}
test -d train/train/data
nvidia-smi
python3 --version
df -h .
```

Nếu dữ liệu đã nằm nơi khác, dùng đường dẫn đó ở `--train-dir` / `--data-dir`.
Dành chỗ cho cả model inference 14B AWQ, base train 7B và checkpoint; kích thước
thực tế phụ thuộc cache và dữ liệu. Chạy trên GPU được cấp, trong job scheduler
nếu server dùng Slurm/PBS; không train trên login node.

## 2. Tạo môi trường train riêng

Nếu Ubuntu chưa có venv: `sudo apt-get install python3-venv`. Nếu không có sudo,
nhờ quản trị viên cung cấp Python có venv. Không cần cài toàn bộ CUDA Toolkit chỉ
để dùng wheel PyTorch; host vẫn phải có driver NVIDIA tương thích.

```bash
python3 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-train.txt
python -m pip check
mkdir -p outputs/setup
python -m pip freeze > outputs/setup/requirements-train.lock.txt
export PYTHONPATH="$PWD"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Cho phép tải base/tokenizer lần đầu nếu shell trước đó bật offline.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
```

Stack train này tách riêng vLLM. Lệnh PyTorch được đối chiếu với hướng dẫn chính
thức; chưa phải stack đã kiểm chứng end-to-end trên GPU server của bạn. Không
ép cài wheel này nếu driver không tương thích; cần dùng driver/stack phù hợp.

Nếu scheduler đã đặt `CUDA_VISIBLE_DEVICES`, giữ nguyên. Nếu chạy trực tiếp trên
máy riêng, xem `nvidia-smi` rồi chọn GPU còn trống, ví dụ:

```bash
export CUDA_VISIBLE_DEVICES=0
```

Kiểm tra phép tính GPU thật và unit test, chỉ đi tiếp khi cả hai thành công:

```bash
python - <<'PY'
import torch
print('torch:', torch.__version__, 'CUDA:', torch.version.cuda)
assert torch.cuda.is_available(), 'Chưa có CUDA khả dụng'
print('GPU:', torch.cuda.get_device_name(0))
x = torch.randn(256, 256, device='cuda')
print('CUDA matmul:', (x @ x).mean().item())
torch.cuda.synchronize()
PY
python -m unittest discover -s tests -p test_train_sft_lora.py -v
```

## 3. Chuẩn bị dữ liệu SFT đã xác minh

`train/train/questions.jsonl` và `answers.jsonl` là bộ câu hỏi/đáp án, **không
phải đầu vào trực tiếp của script train**. Đầu vào train phải là hội thoại JSONL
của agent hiện tại, có `tool_mode=code_agent` và action assistant hợp lệ.

Nếu đã có log **mới** của code agent chạy đúng, chỉ harvest; không cần chạy lại
inference. Dùng môi trường inference đã hoạt động trên server vì script harvest
import các module runtime:

```bash
DATAMATE_VENV="$PWD/.venv-inference-cu128-clean"  # thay bằng env inference thực tế
"$DATAMATE_VENV/bin/python" scripts/harvest_verified_sft.py \
  --data-dir train/train \
  --logs-dir outputs/TEN_LAN_CHAY_CODE_AGENT/logs \
  --output-path outputs/sft_data/sft_train_verified.jsonl
```

Nếu chưa có log phù hợp, tạo mới bằng model inference cục bộ. Bước này cần
vLLM, model inference 14B AWQ và sandbox; env train không thay thế env inference.
Nếu server đã có env inference chạy được thì dùng lại, bỏ bước cài sau:

```bash
# Trong shell mới, vẫn cd vào datamate; tạo env inference riêng.
export DATAMATE_VENV="$PWD/.venv-inference-cu128"
bash scripts/install_env_cu128.sh
```

Script trên cài bộ vLLM 0.15.0 / torch 2.9.1 CUDA 12.8 được dự án cung cấp,
đồng thời tải model inference. Cần Internet và driver tương thích. Nếu server
đã có một stack inference khác hoạt động thì ưu tiên stack đó.

Sandbox cần `bubblewrap >= 0.8`, `libseccomp2` và quyền tạo user namespace:

```bash
sudo apt-get install bubblewrap libseccomp2
bwrap --version
# Nếu bản hệ thống dưới 0.8:
sudo apt-get install build-essential pkg-config libcap-dev meson ninja-build curl xz-utils
bash scripts/setup_sandbox.sh
"$DATAMATE_VENV/bin/python" scripts/check_code_runtime.py
```

Nếu runtime báo namespace bị chặn, cần quản trị viên cấu hình trước khi generate.
Train từ file SFT có sẵn không cần bubblewrap.

Chạy thử generate 5 câu với đường dẫn output thống nhất với script train:

```bash
export PYTHONPATH="$PWD"
bash scripts/run_distill_sft_data.sh \
  --train-dir train/train \
  --config configs/baseline.yaml \
  --run-dir outputs/code_agent_sft_probe \
  --output-file outputs/sft_data/sft_probe_verified.jsonl \
  --limit 5
wc -l outputs/sft_data/sft_probe_verified.jsonl
```

Sau khi runtime chạy ổn, generate toàn bộ bằng thư mục mới:

```bash
bash scripts/run_distill_sft_data.sh \
  --train-dir train/train \
  --config configs/baseline.yaml \
  --run-dir outputs/code_agent_sft_full \
  --output-file outputs/sft_data/sft_train_verified.jsonl
wc -l outputs/sft_data/sft_train_verified.jsonl
```

Mỗi lần chạy phải chọn `--run-dir` chưa có submission. Chỉ lời giải có điểm
đúng +1 mới được harvest, nên 5 câu có thể thu được 0 mẫu. Nếu toàn bộ vẫn 0
mẫu, xem log giải câu hỏi và sửa chất lượng/runtime trước, không train file rỗng.
Mặc định generator xuất tên `code_agent_verified.jsonl`, khác mặc định trainer;
các lệnh trên đã đặt tên rõ để tránh nhầm.

Giới hạn chất lượng hiện tại: harvester giữ cả lịch sử nhưng chỉ tạo target
cho action cuối `submit_answer` của mỗi câu đúng. Script train chỉ tính loss
trên action cuối đó. Chạy được pipeline này chưa chứng minh model học tốt cách
viết SQL/sửa solver; để SFT đầy đủ các bước cần mở rộng cách trích mẫu sau này.

## 4. Kiểm tra dữ liệu bằng tokenizer thật, chưa nạp weights GPU

Quay lại môi trường train; dừng tiến trình inference dùng chung GPU trước khi
train. Lệnh dưới tải tokenizer nếu chưa cache, kiểm tra đúng contract và token
boundary, đồng thời báo độ dài lớn nhất:

```bash
source .venv-train/bin/activate
export PYTHONPATH="$PWD"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python - <<'PY'
from pathlib import Path
from transformers import AutoTokenizer
from scripts.train_sft_lora import read_sft_records
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-Coder-7B-Instruct')
rows = read_sft_records(Path('outputs/sft_data/sft_train_verified.jsonl'), tokenizer, 32768)
lengths = sorted(len(row['input_ids']) for row in rows)
print('Samples:', len(rows), 'Max tokens:', lengths[-1])
print('Over 4096:', sum(n > 4096 for n in lengths))
print('Over 8192:', sum(n > 8192 for n in lengths))
PY
```

Các lệnh tiếp theo dùng 4096. Nếu có mẫu dài hơn, tăng `--max-seq-length` cho
cả smoke test và train, trong giới hạn context model và VRAM. Ví dụ max 7000
thì thử 8192. Script cố ý dừng khi mẫu quá dài, không cắt mất target. Nếu không
đủ VRAM cần rút gọn/tái tạo dữ liệu có kiểm soát hoặc chọn tập mẫu phù hợp;
giảm tham số context đơn thuần không làm file dài tự hợp lệ.

## 5. Chạy thử một optimizer step

```bash
python scripts/train_sft_lora.py \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --train-data outputs/sft_data/sft_train_verified.jsonl \
  --output-dir models/datamate-qwen-7b-lora-smoke \
  --max-steps 1 --max-seq-length 4096 \
  --batch-size 1 --gradient-accumulation-steps 1
```

Lần đầu sẽ tải base model 7B gốc, khác model AWQ dùng để generate. Không dùng
AWQ/GPTQ làm base train. Smoke test vẫn đọc/kiểm tra toàn bộ file trước khi
train một bước, nên mẫu quá dài ở bất kỳ dòng nào cũng làm lệnh dừng.

Chỉ coi train đã chạy thực tế khi exit code 0, loss hữu hạn, log có
`[SFT] Saved PEFT adapter`, và có các file sau:

```bash
ls models/datamate-qwen-7b-lora-smoke/{adapter_config.json,adapter_model.safetensors,train_results.json,training_config.json}
cat models/datamate-qwen-7b-lora-smoke/train_results.json
```

## 6. Train đầy đủ, giữ job khi ngắt SSH

```bash
mkdir -p outputs/train_logs
nohup .venv-train/bin/python -u scripts/train_sft_lora.py \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --train-data outputs/sft_data/sft_train_verified.jsonl \
  --output-dir models/datamate-qwen-7b-lora \
  --epochs 2 --max-seq-length 4096 --lr 1e-4 \
  --batch-size 1 --gradient-accumulation-steps 8 \
  > outputs/train_logs/qwen7b.log 2>&1 < /dev/null &
echo "PID: $!"
tail -f outputs/train_logs/qwen7b.log
```

`Ctrl+C` ở `tail` chỉ thoát xem log. Theo dõi VRAM bằng `nvidia-smi` trong
shell khác. Dùng output/log mới cho lần train độc lập để tránh lẫn kết quả cũ.
Nếu có validation JSONL độc lập, thêm `--eval-data PATH`; tách theo câu hỏi hoặc
business, không dùng lại các hội thoại cùng câu cho cả train và validation.

Train kết thúc lưu adapter, tokenizer, `train_results.json`, `trainer_state.json`
và `training_config.json` trong `models/datamate-qwen-7b-lora/`.
Checkpoint được lưu mỗi epoch và giữ tối đa 2 checkpoint; đây không phải lưu
mỗi 10 logging steps. Nếu ngắt trước checkpoint đầu thì phải train lại.

## 7. Resume khi có checkpoint

```bash
ls -d models/datamate-qwen-7b-lora/checkpoint-*
# Thay N bằng checkpoint thực tế; giữ cùng base, dữ liệu và cấu hình training.
python scripts/train_sft_lora.py \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --train-data outputs/sft_data/sft_train_verified.jsonl \
  --output-dir models/datamate-qwen-7b-lora \
  --epochs 2 --max-seq-length 4096 --lr 1e-4 \
  --batch-size 1 --gradient-accumulation-steps 8 \
  --resume-from-checkpoint models/datamate-qwen-7b-lora/checkpoint-N
```

`--epochs 2` là tổng mục tiêu 2 epoch, không phải cộng thêm 2 epoch. Không resume
từ thư mục adapter gốc chỉ vì nó có `adapter_model.safetensors`; cần checkpoint
chứa cả trạng thái optimizer/scheduler. Không resume checkpoint 14B vào 7B.

## 8. Sau train và xử lý lỗi

- Adapter 7B phải dùng base tương ứng 7B. `configs/baseline.yaml` hiện vẫn trỏ
  model 14B AWQ và `models/datamate-qwen-lora`, nên chưa tự dùng adapter vừa train.
  Tạo cấu hình inference 7B riêng rồi đánh giá trước/sau trên tập giữ lại; không
  chỉ thay lora_path trong cấu hình 14B. Loss giảm không đảm bảo điểm QA tăng.
- `No training records`: chưa harvest được lời giải đúng; kiểm tra log code agent.
- `record does not match code-agent`: dữ liệu contract cũ, phải generate lại.
- `exceeds --max-seq-length`: quay lại bước thống kê độ dài, chọn context phù hợp.
- CUDA OOM: đảm bảo inference đã dừng, GPU được cấp còn trống, giữ batch 1 và
  QLoRA 4-bit; xem lại độ dài mẫu. Hai card không tự gộp VRAM cho lệnh hiện tại.
- CUDA/bitsandbytes/kernel error: lưu `nvidia-smi`, phiên bản torch/CUDA và lỗi
  đầy đủ; cần kiểm tra stack trên đúng GPU, không kết luận từ mỗi is_available().
- `ModuleNotFoundError`: kiểm tra `which python` và `python -m pip check`; tránh
  vô tình dùng env inference cho train hoặc ngược lại.

Tham khảo chính thức: [PyTorch 2.9.1 CUDA wheels](https://pytorch.org/get-started/previous-versions/),
[TRL 0.23.1 SFTTrainer và completion mask](https://huggingface.co/docs/trl/v0.23.1/en/sft_trainer).
