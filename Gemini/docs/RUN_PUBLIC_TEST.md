# Chạy public test

Source runtime, public_test và RAG ở GitHub; adapter checkpoint 275, tokenizer và
processor ở https://huggingface.co/ZRT235/datamate-qwen35-lora . Cả hai repo private.
Không cần dữ liệu train, optimizer hoặc tokenized dataset để chạy.

## Môi trường và model

Dùng môi trường đã train trên Linux/WSL có CUDA GPU, hoặc chạy
`bash scripts/setup_qwen35.sh` (mặc định Python 3.11, torch cu128 và Unsloth).
Đổi PYTHON_BIN/ENV_DIR trong setup nếu cần. Môi trường đang hoạt động không cần cài lại.

```bash
source .venv-qwen35/bin/activate
hf auth login
export PYTHON_BIN=.venv-qwen35/bin/python
export MODEL_REPO=ZRT235/datamate-qwen35-lora
export MODEL_REVISION=e1733befdb58a06c6f77b418ad588f8d506c7ab9
export CUDA_VISIBLE_DEVICES=0
bash scripts/run_public_predict.sh --limit 1

set -o pipefail
bash scripts/run_public_predict.sh 2>&1 | tee public-test-predict.log
```

Model gốc Qwen/Qwen3.5-9B được nạp cùng LoRA, cần cache hoặc kết nối để tải.
Chạy sau khi kết thúc/dừng train nếu dùng cùng GPU. Model chỉ nạp một lần; 3 plan
chạy tuần tự với database/workspace riêng. Có thể dùng adapter local bằng cách
unset MODEL_REPO và đặt ADAPTER=PATH.

Không truyền --limit hoặc --limit 0 sẽ chạy toàn bộ test. Output được tạo theo
timestamp trong results/qwen35/. Có thể đặt OUTPUT=PATH_MOI; không ghi đè output
đã có và chưa hỗ trợ resume.

## Theo dõi

Console in tiến độ sau mỗi plan/câu, elapsed, ETA và bộ đếm abstain/agree2/agree3.
ETA bắt đầu sau khi nạp model, lấy trung bình các đơn vị hoàn tất (3 plan/câu),
ban đầu --:--:--. Đây là ước tính vì các câu dài ngắn khác nhau.

- progress.json: trạng thái cập nhật sau mỗi plan/câu, ETA và prediction_counts.
- submission.jsonl: đáp án từng câu được flush ngay; không có accuracy trên test.
- trajectories.jsonl: toàn bộ 3 plan và retrieval, ghi sau khi xong cả 3 plan/câu.
- summary.json: thống kê cuối run; run.json: cấu hình và hash corpus.
- workspaces/: kết quả SQL thực thi thật.

```bash
tail -f public-test-predict.log
watch -n 5 cat results/qwen35/TEN_RUN/progress.json
```

agreement_2 chỉ tính đúng 2 plan hoàn tất cùng đáp án không-abstain; agreement_3
tính cả 3, không cộng trùng vào nhóm 2. Abstain đếm kết quả cuối, gồm lỗi hoặc
không đồng thuận. Unanswerable khác abstain.

## RAG và sampling

BM25 (k1=1.5, b=0.75) chỉ index câu hỏi, chữ thường/bỏ dấu, lấy tối đa 3 câu
khớp rồi mới lấy SQL/giải thích đi kèm. Không dùng toàn plan để xếp hạng.
Loại câu trùng ID/nội dung với câu hiện tại và không thêm ví dụ điểm 0.
Ba plan của mỗi câu dùng chung ví dụ. Không có đáp án chuẩn trong ví dụ.

Mỗi plan tối đa 15 tool calls tính cả lỗi; configs/qwen35_multiplan.json chứa
(temperature, top_p, top_k): (0.2,0.8,20), (0.6,0.9,40), (0.9,0.95,80).
Sampling không bảo đảm 3 cách giải khác nhau. Ít nhất 2 plan hoàn tất trùng JSON
mới chọn; nếu không thì abstain. Bỏ qua thứ tự key object nhưng giữ thứ tự list
và khác biệt biểu diễn số. Đồng thuận không bảo đảm đáp án đúng về nghiệp vụ.

Tùy chọn truyền thêm vào launcher: --max-new-tokens 1024, --max-context-length
32768 (khi GPU đủ), --seed 3407, --rag-corpus PATH, --no-rag, --sampling-config PATH.
Context overflow/generation truncated được ghi log và abstain, không tự cắt prompt.

Kiểm tra prompt không dùng GPU:

```bash
"$PYTHON_BIN" -m qwen_react.predict \
  --config configs/qwen35_public_predict.json --prepare-only --limit 1 \
  --output results/qwen35/prompt-check
```

Kiểm tra CPU của loader/BM25/rollout/voting/ETA/bộ đếm đã qua trong workspace
chuẩn bị release; chưa xác nhận accuracy hoặc chạy GPU end-to-end cho release.
