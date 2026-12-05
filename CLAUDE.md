# LifeMate — ghi chú cho Claude Code

Track LifeMate, Zalo AI Challenge 2026. Tiến độ và việc tiếp theo nằm trong [ROADMAP.md](ROADMAP.md): **đọc trước khi làm, đánh dấu `[x]` và cập nhật dòng "Đang làm" khi xong mỗi việc.**

## Bài toán

Audio tiếng Việt (yêu cầu cuối + các lượt user trong history) + context (thời gian, vị trí, hồ sơ, `installed_apps`) → agent gọi tool trên app giả lập `zaic_tools` → nộp `{"id", "tool_calls", "state_hash"}` mỗi dòng trong `submission.jsonl`. Ba kiểu phản hồi: thực thi; thiếu thông tin → `sys.ask_missing_info(tool_name, params)`; ngoài phạm vi → `[]`.

## Chấm điểm

- Đáp án rỗng → 1 nếu nộp rỗng, ngược lại 0.
- Còn lại → 0 nếu `state_hash` khác đáp án hoặc M = 0; ngược lại F1 với P = M/(M+U), R = M/|G|. U tính cả lời gọi bị từ chối do sai schema.
- Lời gọi khớp: cùng tên, tham số thường giống hệt, tham số `x-match: fuzzy` có token-F1 > 0,6 (lowercase + NFC); ghép 1–1, không xét thứ tự.
- Final = 100/N × Σ score. Cài đặt ở `lifemate/eval/scorer.py` (giả định ghi ở đầu file).

## Luật bắt buộc

- Tổng tham số < 6B (ASR + LLM + mọi thứ); LLM < 5B, context ≤ 16.384 token.
- ≤ 30 giây/mẫu trên 1× A30 (24 GB, không có FP8); chạy offline; cố định seed, giải mã greedy.
- Model phát hành trước 26/10/2026, license cho phép.
- **Code agent không được đọc / copy / parse `<split>_environment/`** (kể cả `state.json`). Chỉ truy cập dữ liệu app qua `ToolEnv`; đúng một `ToolEnv` mỗi mẫu; mọi lời gọi đều vào bài nộp. Scorer được phép replay qua `ToolEnv`.
- Không gán nhãn public/private test; dịch vụ ngoài (LLM, TTS) chỉ dùng để sinh dữ liệu lúc phát triển.
- Docker: đọc `/data`, ghi `result/submission.jsonl`. Hạn nộp 16/11/2026 23:59 (GMT+7).

## Cấu trúc và dữ liệu

- Repo `nguyenvanminh281005/zaloaic2026`: code LifeMate nằm ở gốc repo (trước 12/2026 nằm trong `lifemate/`, cạnh track `datamate/` đã bỏ); `data/`, `models/`, `outputs/` bị git-ignore.
- Dữ liệu: `data/lifemate/{train,public_test}`. Mỗi split có `zaic_tools` riêng, một process chỉ import được một bản (`lifemate/tools/sandbox.py: import_zaic_tools`).
- `splits/`: `train_fit` 1.101 · `dev` 300 · `unseen_apps` 144 (door_lock, medication, bike_rental, library, podcast_radio — không đưa vào train).
- Agent v3 (29/10): `lifemate/agent/prompts.py` (prompt tiếng Anh, ví dụ truy hồi), `lifemate/agent/dates.py` (bảng ngày + gợi ý ngày), `lifemate/agent/optfilter.py` (bỏ tham số tùy chọn hiếm), `lifemate/agent/loop.py` (guard, `ask_missing_info` không kết thúc mẫu). Mỗi phần có cờ trong `predict.py` (xem `docs/DEVELOPMENT.md`); prompt tiếng Việt cũ là `--prompt vi`. Số đo và việc tiếp theo: `docs/RESULTS.md`. Chạy public/private với `--bank-ids all`. **Model hiện tại là LoRA SFT** (`configs/qwen3.5-4b-sft.json`, gộp bằng `scripts/merge_lora.py`): nó được huấn luyện trên đúng prompt `lifemate/agent/` dựng (`tests/test_golden.py` giữ băm của mọi prompt trên dev; test này đỏ nghĩa là prompt đã đổi), nên mô tả tool (`lifemate/agent/specs.py`), truy hồi ví dụ (`lifemate/agent/examples.py`), prompt (`lifemate/agent/prompts.py`) và định dạng kết quả tool phải giữ nguyên từng ký tự, nếu đổi thì phải huấn luyện lại. Quy tắc bằng mã (30/10): `lifemate/agent/rules.py` (`--rules`, mặc định bật).

## Lệnh (chạy ở gốc repo)

```bash
PYTHONPATH=. .venv/Scripts/python -m pytest -q
PYTHONPATH=. .venv/Scripts/python scripts/predict.py --ids splits/dev.txt --llm mock --opt-filter 0 --no-block-repeats --no-rules --out outputs/dev_mock/submission.jsonl  # tự chạy --validate; mock phải ra 100 (bộ lọc, chặn lặp và quy tắc bật mặc định sẽ làm mock xuống dưới 100)
PYTHONPATH=. .venv/Scripts/python scripts/evaluate.py --pred <submission.jsonl> --ids splits/dev.txt
# kiểm tra schema theo BTC, chạy trong data/lifemate:
PYTHONUTF8=1 PYTHONPATH=public_test ../../.venv/Scripts/python -m zaic_tools --split public_test --root . --validate <file>
```

Máy GPU (Vast): repo private nên không clone; `bash experiments/legacy/sync_vast.sh push-data | push | pull` (alias ssh `vast`), rồi `bash setup.sh` trên máy thuê. Model cache ở `models/hf` (`HF_HOME`). LLM chọn bằng `--llm configs/<x>.json`; transcript bằng `--transcripts gold` (train) hoặc file cache của `transcribe.py`.

Windows: đặt `PYTHONUTF8=1` khi in tiếng Việt ra console, và mở file bằng `encoding="utf-8"`.

## Quy ước code

- `from __future__ import annotations`, type hints, docstring ngắn; mật độ comment thấp.
- Code lõi là package `lifemate/` (`agent/`, `asr/`, `tools/`, `eval/`, `data.py`), import dạng `from lifemate.agent import ...`; `scripts/` là điểm chạy, `experiments/` là code huấn luyện / nghiên cứu; script dùng `argparse`, đường dẫn mặc định tương đối với gốc repo, chạy với `PYTHONPATH=.`.
- Test bằng pytest trong `tests/`; test cần dữ liệu thì `skipif` khi không có `data/lifemate`.
- Không commit dữ liệu thi, `outputs/`, `.venv/`, trọng số model.
