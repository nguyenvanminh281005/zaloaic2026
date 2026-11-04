# Fine-tuning DataMate bằng PEFT LoRA

Hướng dẫn từ lúc chép project lên server, cài env, tạo SFT, chạy thử và train
đầy đủ: [TRAIN_SERVER.md](TRAIN_SERVER.md). Bản hiện tại chưa có xác nhận smoke
test GPU thành công; cần chạy bước kiểm tra trên server trước khi train dài.

Script `scripts/train_sft_lora.py` dùng `AutoModelForCausalLM`, PEFT và TRL.
Mặc định: Qwen2.5-Coder-7B-Instruct, NF4 4-bit (QLoRA), rank 16, alpha 32,
batch 1, tích lũy gradient 8 bước. Chỉ câu trả lời assistant cuối cùng được
tính loss; lịch sử hội thoại là ngữ cảnh. Không cắt ngầm mẫu dài quá giới hạn.

## Chuẩn bị

Chạy ở thư mục gốc dự án, ưu tiên Linux/WSL2 và GPU NVIDIA CUDA. Cài bản
PyTorch CUDA phù hợp GPU/driver trước, rồi cài dependency trong môi trường
training riêng để tránh xung đột với vLLM:

```bash
python3 -m venv .venv-train
source .venv-train/bin/activate
# Cài PyTorch CUDA phù hợp trước bước tiếp theo.
python -m pip install -r requirements-train.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Dùng model gốc `Qwen/Qwen2.5-Coder-7B-Instruct`, hoặc đường dẫn local tới
model gốc. Script lượng tử hóa NF4 khi nạp; không dùng checkpoint AWQ/GPTQ.
VRAM cần dùng tùy GPU/phần mềm/dữ liệu. Nếu gặp OOM, giảm context sau khi
rút ngắn mẫu. Batch mặc định là 1 và có bật gradient checkpointing.

## Dữ liệu JSONL

Dùng file đã được pipeline hiện tại xác minh:
`outputs/sft_data/sft_train_verified.jsonl`. Mỗi dòng có `tool_mode` là
`code_agent`, `messages` gồm system prompt thực tế (có `solver.py`), user và
assistant cuối là JSON hợp lệ theo `AgentAction`. Ví dụ hình dạng tối thiểu:

```json
{"id":"example-1","tool_mode":"code_agent","messages":[{"role":"system","content":"Bạn là DataMate, sử dụng solver.py và các tool."},{"role":"user","content":"Liệt kê các bảng dữ liệu hiện có."},{"role":"assistant","content":"{\"tool\":\"list_tables\",\"arguments\":{}}"}]}
```

Ví dụ chỉ minh họa định dạng; khi train hãy giữ nguyên prompt và lịch sử từ
trace thực tế. Có thể tạo file bằng pipeline generate/harvest hiện có. Nếu dùng
`--eval-data`, chọn câu hỏi/business riêng để tránh rò rỉ giữa train và validation.

## Chạy training

```bash
python scripts/train_sft_lora.py \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --train-data outputs/sft_data/sft_train_verified.jsonl \
  --output-dir models/datamate-qwen-7b-lora \
  --epochs 2 --max-seq-length 4096 --lr 1e-4

# Hoặc wrapper với cùng mặc định:
bash scripts/run_train_lora.sh
```

Các tùy chọn:

- `--eval-data PATH`: tính validation loss mỗi epoch.
- `--max-steps 1`: chạy thử một optimizer step trước khi train đầy đủ.
- `--resume-from-checkpoint models/datamate-qwen-7b-lora/checkpoint-N`: tiếp tục
  cả trọng số adapter, optimizer và scheduler từ checkpoint.
- `--no-load-in-4bit`: LoRA thường với base BF16/FP16, cần nhiều VRAM hơn.
- `--lora-r`, `--lora-alpha`, `--lora-dropout`, `--batch-size`,
  `--gradient-accumulation-steps`, `--seed`: điều chỉnh training.

Đầu ra gồm adapter PEFT, tokenizer, checkpoint, metrics và `training_config.json`.
Đây là adapter; cần base model tương ứng để inference. Model nền và tokenizer
phải cùng họ/phiên bản với lúc train. Adapter 7B được lưu riêng tại
`models/datamate-qwen-7b-lora`. Khi dùng adapter này để inference, đặt model
inference tương ứng 7B và đường dẫn adapter trong cấu hình. Cấu hình inference
hiện tại `configs/baseline.yaml` vẫn dùng model 14B và adapter cũ;
không dùng adapter 7B cho model 14B hay resume từ checkpoint 14B.
Chất lượng adapter khi dùng với bản AWQ inference cần được đánh giá riêng.

API tham khảo: [TRL SFTTrainer](https://huggingface.co/docs/trl/v0.23.1/en/sft_trainer),
[PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization).
