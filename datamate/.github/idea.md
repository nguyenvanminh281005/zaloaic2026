# Kế hoạch: distill dữ liệu từ teacher API → SFT Qwen3.5-4B (bf16 LoRA, Unsloth)

> Cập nhật 2026-11-01. Thay cho ý tưởng refactor "agent tự viết SQL/Python" trước đó (tạm gác lại).
> Giữ nguyên flow agent hiện tại (`src/main.py`: AgentTurn JSON → `query_tool` biên dịch SQL → guard → retry → answer judge).
> Chỉ đổi **model sinh** và **học lại từ các lời giải đúng**.

## 1. Ý tưởng

Model local hiện tại (Qwen2.5-Coder-14B-AWQ) chiếm gần hết 16 GB VRAM nên không fine-tune được.
Chuyển sang **Qwen3.5-4B** (`models/Qwen3.5-4B`, 4,66B tham số trong đó vision 0,33B, Apache-2.0,
phát hành 03/2026, nằm trong giới hạn ≤ 15B và trước 2026-10-01) và dạy nó bằng **distillation có kiểm chứng**:

1. **Teacher chạy đúng flow hiện tại.** Thay `LocalLLMEngine` bằng một teacher qua OpenRouter
   (mặc định `deepseek/deepseek-v4-flash`) trong `run_pipeline`. Ingest, prompt, tool, guard, retry và judge giữ nguyên;
   chỉ thay bên sinh JSON.
2. **Lọc theo đáp án gold (rejection sampling).** Chấm từng câu train bằng `score_single_prediction` với
   `train/answers.jsonl`. Chỉ giữ câu **đúng (+1)**. Teacher **không được thấy đáp án gold**, nên mọi lời giải giữ lại
   đều là lời giải học sinh có thể tự sinh ra từ cùng prompt (không có lời giải nào "dò ngược" từ đáp án).
3. **SFT.** Mỗi lượt có ích của câu đúng thành một mẫu `prompt → JSON`. Train Qwen3.5-4B bằng Unsloth,
   **bf16 LoRA** (không dùng QLoRA: Unsloth khuyên không train 4-bit cho Qwen3.5; 4B bf16 vừa 16 GB).
4. **Lặp lại.** Câu teacher làm sai/abstain được ghi vào `not_correct_ids.txt` để chạy lại (temperature > 0,
   reasoning cao hơn hoặc teacher khác). Sau khi train, cho học sinh chạy train split để gom thêm mẫu đúng
   (self-distillation, miễn phí).

## 2. Nguyên tắc nhất quán prompt (quan trọng nhất)

Học sinh phải được train trên **đúng chuỗi** nó sẽ nhìn thấy lúc thi:

- **Nén prompt chung một hàm.** `src/prompt_budget.fit_message_list` nén prompt theo tokenizer của học sinh
  và context 16384 (profile `local_16gb`, chừa 2048 token sinh).
  Teacher đọc prompt đã nén → mẫu SFT dùng prompt đã nén → `LocalLLMEngine` lúc suy luận nén y hệt.
- **Tắt thinking ở cả 3 nơi.** Chat template Qwen3.5 mặc định mở `<think>`. `chat_template_kwargs()` đặt
  `enable_thinking=False` khi template hỗ trợ (sinh data, train, `src/llm.py` lúc suy luận).
  Qwen2.5 không bị ảnh hưởng.
- **JSON đích theo thứ tự field của schema.** `AgentTurn.model_dump(exclude_unset=True)` cho thứ tự field giống
  guided decoding của vLLM, và không thêm giá trị mặc định mà teacher không viết.
- **Phần suy luận của teacher không đưa vào dữ liệu.** Reasoning bị loại (`exclude`). Học sinh chỉ học sinh JSON.

## 3. Chọn lượt nào làm mẫu (`scripts/harvest_verified_sft.py`)

Chỉ lấy từ câu có đáp án cuối **đúng**:

| Loại lượt | Giữ? | Lý do |
|---|---|---|
| Lượt cuối (plan ra đáp án đúng) | ✅ `answer` | Mục tiêu chính |
| Lượt cuối sau khi nhận log lỗi | ✅ `repair` | Dạy cách sửa lỗi từ feedback |
| Lượt chỉ gọi lookup (`awaiting_lookup_results`) | ✅ `lookup` | Dạy chủ động tra cứu bằng chứng |
| Lượt bị lỗi (`errors`) | ❌ | Plan sai |
| Lượt bị plan sau thay thế | ❌ | Không phải lời giải cuối |

Hai business cuối (sắp xếp theo tên) được tách làm **validation** (`sft_val.jsonl`) để theo dõi overfit.
Lời gọi answer-judge (`AnswerJudgeVerdict`) chưa được harvest (log không lưu prompt judge). Có thể bổ sung sau.

## 4. Teacher và chi phí (giá OpenRouter API, lấy ngày 2026-11-01)

| Model | Input $/1M | Output $/1M | Ghi chú |
|---|---|---|---|
| `deepseek/deepseek-v4-flash` | 0.091 | 0.182 | Mặc định. Rẻ, output rẻ |
| `deepseek/deepseek-v4.1-flash` | 0.045 | 0.50 | Mới hơn, input rẻ hơn, output đắt hơn |
| `deepseek/deepseek-v4-pro` | 1.60 | 3.20 | Đắt khoảng 15×. Chỉ dùng cho câu khó còn sót |

Ước lượng 1 lượt full train (3000 câu × khoảng 3–4 call × khoảng 11k token prompt ≈ 100–130M input,
khoảng 15M output nếu reasoning `low`): **v4-flash khoảng 10–14 USD, v4.1-flash khoảng 11–13 USD**.
Rẻ hơn nữa nếu provider cache prompt. Smoke test 50 câu tốn khoảng 0,2–0,3 USD.
Việc nên làm: **chạy 100 câu với cả hai bản flash, so `teacher_PA` trong `harvest_report.json` rồi chọn.**

## 5. Cách chạy

Môi trường: conda `aime` (torch 2.11.0+cu128, vLLM 0.26.0, unsloth 2026.10.11, transformers 5.17.0,
trl 1.15.0, datasets 4.8.5, flash-linear-attention 0.6.0). Key: `OPENROUTER_API_KEY` trong `datamate/.env`.

```bash
cd datamate
# 1) Smoke test, xem chi phí in ở cuối và harvest_report.json
scripts/run_distill_sft_data.sh --limit 50
TEACHER_MODEL=deepseek/deepseek-v4.1-flash RUN_DIR=outputs/distill/v41flash scripts/run_distill_sft_data.sh --limit 50

# 2) Full train split, 4 process song song (chạy lại cùng lệnh để resume; có api_cache nên không trả tiền 2 lần)
SHARDS=4 scripts/run_distill_sft_data.sh --max-cost-usd 10

# 3) Lượt bù cho câu chưa đúng (sampling khác, suy nghĩ nhiều hơn), rồi harvest gộp
RUN_DIR=outputs/distill/v4flash_pass2 scripts/run_distill_sft_data.sh \
    --question-ids-file outputs/sft_data/not_correct_ids.txt --temperature 0.7 --reasoning high
/mnt/data/Application/miniconda3/envs/aime/bin/python scripts/harvest_verified_sft.py \
    --run-dir outputs/distill/v4flash outputs/distill/v4flash_pass2

# 4) Train (sau khi GPU rảnh)
scripts/run_train_lora.sh --dry-run               # thống kê độ dài token, không cần GPU
scripts/run_train_lora.sh --merge                 # -> models/datamate-qwen35-4b-lora (+ -merged)
```

Chạy thử thẳng teacher trên public test (nộp leaderboard để đo trần của flow, **không phải bài nộp offline chính thức**):

```bash
./scripts/run_eval_and_predict.sh predict_public_api --limit 20            # thử nhỏ
SHARDS=4 ./scripts/run_eval_and_predict.sh predict_public_api --max-cost-usd 5
#   -> outputs/public_test_api/deepseek-v4-flash/submission_full.jsonl (đủ 1000 dòng, câu thiếu log = abstain)
./scripts/run_eval_and_predict.sh eval_train_api --limit 100               # PA của teacher trên train
```

Đầu ra: `outputs/distill/<run>/logs/*.json` (trace đầy đủ từng câu), `api_cache.jsonl`, `api_usage.jsonl`;
`outputs/sft_data/{sft_train,sft_val}.jsonl`, `harvest_report.json`, `not_correct_ids.txt`.

## 6. Cấu hình train (`scripts/train_unsloth_lora.py`)

- `FastModel.from_pretrained(..., load_in_16bit=True, text_only=True)`, LoRA trên attention + MLP của
  phần ngôn ngữ (không train phần vision). r=16, alpha=32, dropout 0, gradient checkpointing `"unsloth"`.
- Loss **chỉ tính trên JSON đích** (prompt có label -100). Không cắt mẫu dài; mẫu vượt `--max-seq-length` bị bỏ và được báo số lượng.
- Mặc định: lr 1e-4 cosine, warmup 3%, 2 epoch, batch 1 × grad-accum 8, `adamw_8bit`, seed 42. Có eval trên val.
- VRAM dự kiến: weights bf16 khoảng 8–9 GB cộng activation của prompt dài (p95 khoảng 10k token). Nếu OOM thì giảm
  `--max-seq-length 12288`. Chỉ chạy khi GPU trống (job ConvNeXtUNet đang giữ khoảng 13 GB).

## 7. Sau khi train: suy luận và đánh giá

- `configs/baseline.yaml`: `model_path` trỏ vào bản merged (khuyên dùng) hoặc base + `lora_path` trỏ vào adapter.
  Đặt `declared_params: 4659865088`.
- Kiểm tra vLLM 0.26 nạp Qwen3.5 (+ LoRA) qua `src/llm.py`. Nếu LoRA trên Qwen3.5 không chạy được thì dùng bản merged.
- So sánh với baseline bằng `scripts/eval_hard.py` và `scripts/evaluate_train.py` trên các business **val**
  (không có trong dữ liệu SFT).
- Tiêu chí: PA = (đúng − sai)/N. Theo dõi riêng tỉ lệ sai, vì sai bị −1.

## 8. Rủi ro và việc còn mở

- **Teacher bị guard hiện tại chặn:** guard viết theo thói quen của Qwen2.5 có thể bắt lỗi nhầm plan đúng của
  teacher, làm mất mẫu. Xem `status` / `teacher_PA` trong report để phát hiện.
- **Lệch phân bố:** mẫu chỉ đến từ câu teacher làm đúng, nên câu khó bị thiếu. Lượt bù (mục 5, bước 3) và
  self-distillation giúp lấp phần này.
- **Học sinh không có guided decoding khi chạy Transformers fallback:** cần vLLM để ép JSON đúng schema.
- **Chưa kiểm chứng:** gọi API thật (json_schema với provider DeepSeek; code tự chuyển sang `json_object` nếu bị từ chối),
  train thật trên GPU, vLLM chạy Qwen3.5 + LoRA.


[DataMate] Ingested biz_108 (7 tables, 3342 entity values) in 9.21s for 83 questions.
[DataMate] Ingested biz_109 (9 tables, 3382 entity values) in 12.10s for 86 questions.
[Teacher] API error: RuntimeError: empty completion (finish_reason=length)