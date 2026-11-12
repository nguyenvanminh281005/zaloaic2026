# LifeMate – Lộ trình thực hiện

> Zalo AI Challenge 2026 · Track LifeMate. Lập ngày 27/10/2026.
> Đánh dấu `[x]` khi xong. Ai làm: **[Claude]** = Claude Code làm trong repo, **[Bạn]** = bạn tự làm (tài khoản, thanh toán, nộp bài).
> Kế hoạch trực quan: https://claude.ai/artifact/PsR3c7swuKb4sYhbvJMmJp
> Ghi chú cho Claude Code: [CLAUDE.md](CLAUDE.md)

**Đang làm:** Bước 6 (12/11). Bản tốt nhất: Qwen3.5-4B, trọng số là trung bình đều của hai LoRA đã gộp hệ số 1,0 (`v8_full_synth12`: 1.545 mẫu train đọc qua ASR k-fold + 5.988 mẫu tổng hợp; `v17_full_aug`: v8 + 630 mẫu augmentation của bạn) = **v18**, + ASR `G1F2DM1_optuna_tta7` của bạn + các luật bằng mã (timeguard, moneyguard, recheck-new, opt-keep-said): **public 66,60** (v17 66,14, v8 65,54, cùng ASR; ba bản hòa trong nhiễu ±1,4; ASR `D_specaug_e8_tta`: v8 64,38; mọi thử nghiệm đổi LLM khác từ 10/11 đều hòa hoặc giảm). `src/` đã khớp từng ký tự với pipeline đã đo (634/634 mẫu public); code huấn luyện nằm ở `training/` (xem `training/README.md`), dựng v18 từ hai file LoRA bằng `scripts/build_v18.sh`. Việc tiếp theo: **Docker offline chưa dựng** (hạn 16/11 23:59): predict.py chạy từng mẫu, ASR của bạn (trọng số, mã TTA, mã huấn luyện), `training_code/` cho BTC tái tạo, đo độ trễ ≤ 30 giây/mẫu trên RTX 5090 32 GB theo hướng dẫn Docker (cũ ghi A30) và kiểm tra tương thích CUDA/Blackwell. Chi tiết: [docs/RESULTS.md](docs/RESULTS.md).

> Quy ước git: mọi thay đổi chỉ nằm trong `lifemate/` (kể cả `lifemate/.gitignore`), không sửa file ở gốc repo hay `datamate/`, để không xung đột với nhóm DataMate.

## Mốc chính

| Mốc | Ngày | Việc |
|---|---|---|
| M1 | **02/11** | Lần nộp public đầu tiên |
| M2 | 12/11 | Chốt model + prompt |
| M3 | **15/11** | Nộp Docker (hạn BTC: 16/11 23:59) |
| M4 | 21/11 | Nộp kết quả private (hạn BTC: 23/11 23:59) |
| — | 02/12 | BTC công bố top 2 |

## Ràng buộc phải nhớ

- Tổng tham số **< 6B** (ASR + LLM + mọi thứ); LLM **< 5B**, context **≤ 16.384** token
- **≤ 30 giây/mẫu** trên 1× A30; chạy **offline**; giải mã tất định, cố định seed
- Model phát hành **trước 26/10/2026**, license cho phép
- **Không đọc** file trong `<split>_environment/`; **một `ToolEnv` mỗi mẫu**; mọi lời gọi đều vào bài nộp
- Điểm mẫu = 0 nếu sai `state_hash`; đúng thì F1 với P = M/(M+U), R = M/|G|; đáp án rỗng chỉ ăn điểm khi nộp rỗng

## Cấu trúc thư mục

Repo nhóm: `nguyenvanminh281005/zaloaic2026`, nhánh làm việc **`dungx`**. Lệnh chạy từ trong `lifemate/` với `PYTHONPATH=.`.

```
zaloaic2026/
├── .gitignore                  # của nhóm: chặn /data (không sửa)
├── data/lifemate/              # dữ liệu gốc, KHÔNG commit
│   ├── train/                  # train.jsonl, catalog, environment, audio, zaic_tools
│   └── public_test/
├── datamate/                   # track còn lại của nhóm
└── lifemate/
    ├── .gitignore              # chặn outputs/, .venv/, model trong lifemate/
    ├── ROADMAP.md
    ├── README.md
    ├── src/
    │   ├── data.py             # ✅ đọc jsonl, catalog, ToolEnv của từng split
    │   ├── scorer.py           # ✅ chấm điểm đúng công thức BTC
    │   ├── tools.py            # ✅ lọc schema tool, format cho prompt
    │   ├── llm.py              # ✅ MockLLM (CPU) · backend model thật ở Bước 3
    │   ├── agent.py            # ✅ vòng lặp: LLM → validate → call
    │   └── asr.py              # ✅ phiên âm audio + WER
    ├── scripts/
    │   ├── make_splits.py      # ✅ tách train_fit / dev / unseen_apps
    │   ├── evaluate.py         # ✅ chấm submission trên train
    │   ├── transcribe.py       # ✅ ASR toàn bộ audio → cache
    │   └── predict.py          # ✅ chạy agent → submission.jsonl
    ├── splits/                 # ✅ danh sách id (có commit)
    ├── tests/                  # ✅ pytest
    ├── configs/                # ✅ cấu hình LLM (*.json; v8: qwen3.5-4b-sft-v8.json, v18: qwen3.5-4b-sft-v18.json)
    ├── training/               # ✅ code huấn luyện và đo của bản tốt nhất (xem training/README.md)
    ├── docker/
    ├── outputs/                # transcript, log, submission (KHÔNG commit)
    ├── requirements.txt        # ✅ + requirements-gpu.txt
    └── setup.sh                # ✅ cài đặt một lệnh trên máy GPU
```

---

## Bước 0 · Chuẩn bị local — 27/10 (CPU, miễn phí) ✅

- [x] **[Claude]** Xoá `__MACOSX/` (13.627 file `._*` của macOS)
- [x] **[Claude]** Chuyển dữ liệu vào `zaloaic2026/data/lifemate/{train,public_test}`
- [x] **[Bạn + Claude]** Kết nối repo nhóm, clone, tạo nhánh `dungx`, danh tính commit `Binbonk5` (noreply)
- [x] **[Claude]** `lifemate/.gitignore` (bỏ `outputs/`, `.venv/`, model); `/data` đã được `.gitignore` gốc của nhóm chặn
- [x] **[Claude]** Tạo `lifemate/.venv` bằng Python 3.12, cài `requirements.txt`
- [x] **[Claude]** Chạy thử `zaic_tools --apps`, `--validate` và một lời gọi tool trên Windows (cần `PYTHONUTF8=1` để in tiếng Việt)

**Xong khi:** gọi được `env.call(...)` từ code trong `src/`. ✅

## Bước 1 · Bộ chấm điểm và dữ liệu — 27/10 (CPU) ✅

- [x] **[Claude]** `data.py`: đọc mẫu, catalog, tham số fuzzy, import `zaic_tools` đúng split, `open_env`
- [x] **[Claude]** `scorer.py`: hash gate, F1, token-F1 > 0,6 cho tham số `x-match: fuzzy` (lowercase + NFC), luật mẫu ngoài phạm vi, U tính cả lời gọi bị từ chối, ghép cặp 1–1 không xét thứ tự
- [x] **[Claude]** Kiểm tra scorer (`tests/test_scorer.py`, 7 test qua):
  - [x] Replay đáp án gold → **100 điểm**
  - [x] Nộp toàn rỗng → chỉ ăn điểm ở 111 mẫu ngoài phạm vi (≈ 7,18 điểm)
  - [x] Thêm 1 lời gọi **đọc** thừa vào `train_0001` (state không đổi) → mẫu đó ≈ 0,91
- [x] **[Claude]** `make_splits.py`: `train_fit` 1.101 · `dev` 300 (exec 232 / ask 44 / oos 24) · `unseen_apps` 144 (door_lock, medication, bike_rental, library, podcast_radio)
- [x] **[Claude]** `evaluate.py`: in Final score + tỷ lệ khớp hash + F1 + điểm theo 3 kiểu + số lời gọi bị từ chối

**Xong khi:** `python scripts/evaluate.py --pred <file> --ids splits/dev.txt` in ra bảng điểm đúng. ✅

> Giả định của scorer khi trang đề không nói rõ: tham số rỗng (None, "", [], {}) coi như không có; hash dùng để chấm là hash khi replay lời gọi đã nộp. Xem đầu file `src/scorer.py`.

## Bước 2 · Agent với LLM giả lập — 27/10 (CPU) ✅

- [x] **[Claude]** `tools.py`: lọc tool theo `installed_apps` (+ `sys`), function spec kiểu OpenAI cho chat template, bản text gọn (`compact_listing`, ≈ ½ số token của JSON), ước lượng token khi chưa có tokenizer
- [x] **[Claude]** `llm.py`: giao diện `LLM.generate(Prompt) -> Reply` + `count_tokens`, `MockLLM` phát lại gold, `build_llm` để đăng ký backend
- [x] **[Claude]** `agent.py`: tối đa 10 bước, `validate` trước `call` (lời gọi sai schema báo lại cho LLM, không chạy), bỏ lời gọi **đọc** lặp lại (lời gọi **ghi** lặp thì giữ: gold có đổi thưởng 2 lần), dừng sau `ask_missing_info`, giới hạn 25 s, cắt history cũ khi vượt context
- [x] **[Claude]** `predict.py`: ghi `submission.jsonl` + `*_trace.jsonl` (từng bước, lý do dừng, thời gian), tự chạy `--validate` của zaic_tools; transcript lấy từ `audio_text` (`--transcripts gold`) hoặc file cache ASR
- [x] **[Claude]** Chạy end-to-end với `MockLLM`: dev **100,00**, toàn bộ train **100** (test `tests/test_agent.py`, 19 test qua); 0 lỗi schema

**Xong khi:** đổi `MockLLM` sang model thật là chạy được, không phải sửa code khác. ✅ (backend mới chỉ cần cài `generate` + `count_tokens` và đăng ký trong `build_llm`)

> Prompt đo bằng tokenizer Qwen3.5 trên 200 mẫu train: p50 4.555 · p95 6.909 · max 7.718 token khi đưa tool dạng JSON (native), ít hơn ~40% ở `tool_mode: text`; heuristic 3 ký tự/token lệch 2–11%. Chưa mẫu nào phải cắt history.

## Bước 3 · Chuẩn bị thuê GPU — 27/10 (chưa tốn tiền)

- [x] **[Claude]** `requirements.txt` (CPU) + `requirements-gpu.txt`: **vllm 0.31.0 · torch 2.13.0 (CUDA 13.0 → driver ≥ 580) · transformers 5.17.0** (đã đối chiếu ràng buộc phụ thuộc trên PyPI)
- [x] **[Claude]** `setup.sh`: venv Python 3.12 bằng `uv`, cài thư viện, nhận dữ liệu (đã copy sẵn hoặc `DATA_URL`), tải model về `models/hf`, chạy pytest
- [x] **[Claude]** Repo nhóm là **private** → không `git clone` trên máy thuê; `scripts/sync_vast.sh push-data | push | pull` gửi code + dữ liệu bằng tar qua ssh và kéo `outputs/` về
- [x] **[Claude]** `src/asr.py` + `scripts/transcribe.py`: Whisper/PhoWhisper và Qwen3-ASR, chạy theo batch, cache `.jsonl` chạy tiếp được, in WER (tách lượt cuối / history) và thời gian mỗi clip. Audio: 16 kHz mono, dài nhất 22,3 s (vừa 1 cửa sổ Whisper), tổng 9,6 giờ
- [x] **[Claude]** Backend thật `ChatTemplateLLM` trong `llm.py`: chat template của HF + engine `vllm` (GPU, greedy, prefix caching) hoặc `hf` (transformers, test CPU); đọc được tool call dạng JSON (Qwen3) và XML (Qwen3.5); `tool_mode: text` cho template không hỗ trợ tool. Cấu hình ở `configs/*.json`, chạy bằng `predict.py --llm configs/<x>.json`
- [x] **[Claude]** Smoke test CPU với transformers 5.17: template Qwen3.5 render đúng cả 2 chế độ, tool call do template sinh ra parse ngược lại đúng; agent chạy thật với Qwen3.5-0.8B (engine `hf`, ~5 phút/bước trên CPU) → phát hiện và sửa lỗi **không dừng ở `<|im_end|>`** (repo Qwen3.5 không có `generation_config.json`; nay truyền stop token tường minh cho cả vLLM lẫn transformers). `transcribe.py` chạy thật với whisper-tiny (chỉ để test pipeline)
- [x] **[Claude]** `scripts/session1.sh`: phần chạy không cần người (so WER ASR, so LLM trên dev) trong tmux
- [x] **[Claude]** Bảng model ứng viên (ngày tạo repo HF + license + số tham số lấy từ API Hugging Face, 27/10):

| Vai trò | Model | Phát hành | License | Tham số | Ghi chú |
|---|---|---|---|---|---|
| LLM | `Qwen/Qwen3.5-4B` | 27/02/2026 | Apache-2.0 | 4,66B (gồm vision encoder) | ứng viên chính; tắt thinking; tool call XML |
| LLM | `Qwen/Qwen3-4B-Instruct-2507` | 05/08/2025 | Apache-2.0 | 4,02B | baseline chắc chắn |
| LLM | `Qwen/Qwen3.5-2B` | 28/02/2026 | Apache-2.0 | 2,27B | dự phòng nếu quá chậm |
| LLM | `ibm-granite/granite-4.2-3b` | 07/08/2026 | Apache-2.0 | 3,66B | chưa rõ tiếng Việt, để Bước 5 |
| ASR | `openai/whisper-large-v3-turbo` | 01/10/2024 | MIT | 0,81B | |
| ASR | `vinai/PhoWhisper-medium` | 18/02/2024 | BSD-3-Clause | ~0,77B | Whisper fine-tune tiếng Việt |
| ASR | `Qwen/Qwen3-ASR-0.6B-hf` | 26/06/2026 | Apache-2.0 | 0,78B | có prompt hotword (tên riêng) |

  Tổ hợp lớn nhất: Qwen3.5-4B + ASR ~0,8B ≈ **5,45B < 6B**. Loại: `gemma-4-E4B-it` (tổng 7,99B), `gemma-4-E2B-it` (5,12B > 5B), `Llama-3.2-3B` (gated, license riêng), `whisper-large-v3` / `PhoWhisper-large` (1,55B → vượt 6B khi đi cùng Qwen3.5-4B), `Qwen3-ASR-1.7B` (2,04B).
- [ ] **[Bạn]** Tạo SSH key: `ssh-keygen -t ed25519`, thêm nội dung `~/.ssh/id_ed25519.pub` vào Vast (Account → SSH Keys)
- [ ] **[Bạn]** Nạp tiền Vast vừa phải (đó là mức trần chi tiêu)
- [ ] ~~**[Bạn]** Đặt file zip dữ liệu ở kho riêng tư~~ → không cần: dữ liệu gửi thẳng từ máy local bằng `sync_vast.sh push-data` (~1,1 GB, phụ thuộc tốc độ upload)
- [x] **[Bạn + Claude]** Danh sách việc cho buổi thuê đầu tiên: xem Bước 4

**Xong khi:** mọi script đã chạy được với MockLLM; trên máy GPU chỉ cần `sync_vast.sh push-data && sync_vast.sh push && bash setup.sh`. ✅

> Rủi ro cần nhớ: torch 2.13 build cho CUDA 13 cần driver ≥ 580. Trên Vast lọc máy có **CUDA ≥ 13.0**; với Docker nộp BTC phải đối chiếu driver của máy chấm khi có hướng dẫn (nếu thấp hơn thì đổi sang bản build CUDA 12).

## Bước 4 · Buổi thuê Vast đầu tiên — 28/10 → 02/11 (M1)

Chọn máy: **RTX 4090 hoặc 3090 24 GB**, **Max CUDA ≥ 13.0**, ổ **≥ 80 GB**, mạng tải ≥ 500 Mbps, reliability > 98%, Verified; image có Python (vd. `vastai/base-image` hoặc PyTorch bất kỳ, venv tự cài torch riêng). Xem cả giá lưu trữ và băng thông.

- [ ] **[Bạn]** Thuê máy, gửi Claude lệnh SSH Vast hiển thị (`ssh -p <port> root@<ip>`)
- [ ] **[Claude]** Thêm alias `vast` vào `~/.ssh/config`; `sync_vast.sh push-data`, `sync_vast.sh push`; `bash setup.sh` (~10–15 phút: thư viện + ~25 GB model)
- [ ] **[Claude]** `tmux`: `scripts/session1.sh` — (A) WER của 3 ASR trên audio dev, (B) zero-shot Qwen3.5-4B và Qwen3-4B-2507 trên dev với transcript gold → điểm trần + thời gian/mẫu
- [ ] **[Claude]** Chọn ASR tốt nhất → `transcribe.py` toàn bộ train + public_test → kéo cache về local
- [ ] **[Claude]** LLM tốt nhất + transcript ASR trên dev → điểm thật (so với điểm transcript gold để thấy ASR làm mất bao nhiêu)
- [ ] **[Claude]** Kéo trace về, đọc lỗi ở local (máy vẫn chạy thử `tool_mode: text` song song), sửa prompt 1–2 vòng
- [ ] **[Claude]** Chạy **public test** → `submission.jsonl` → `--validate`
- [x] **[Bạn]** Nộp lên portal → **23,62** (27/10 17:32)
- [ ] **[Bạn]** Sau khi Claude `sync_vast.sh pull` xong: **Stop** (nghỉ ngắn) hoặc **Destroy** (nghỉ nhiều ngày)

**Xong khi (M1):** có điểm trên leaderboard public, điểm dev, thời gian trung bình mỗi mẫu.

## Bước 5 · Cải tiến có đo lường — 03/11 → 12/11 (M2)

Mỗi thay đổi: giả thuyết → chạy dev + app ẩn → chấm → đọc 20–30 mẫu sai → giữ nếu điểm dev tăng.

- [x] **[Claude]** Phân tích lỗi theo nhóm: ASR sai · chọn sai tool · sai tham số · thiếu bước đọc · nhầm 3 nhánh (29/10, trên 300 mẫu train và trên bài nộp public; kết quả ở [docs/RESULTS.md](docs/RESULTS.md))
- [x] **[Claude]** Bộ lọc tham số tùy chọn (`src/optfilter.py`, `--opt-filter 0.2`): bỏ tham số mà đáp án hiếm khi truyền, +4,9 điểm trên 300 mẫu train (đo ở pipeline Kaggle)
- [x] **[Claude]** Prompt tiếng Anh + bảng ngày 23 dòng có nhãn tuần + gợi ý ngày (`src/prompts.py`, `src/dates.py`); `ask_missing_info` không còn kết thúc mẫu; guard chống lặp (`--guards`)
- [x] **[Claude]** Đo lại cấu hình mới trên vLLM với `dev` và `unseen_apps` (31/10, pipeline `run/` đã chứng minh trùng `src/`): model gốc dev 56,66 · unseen_apps 58,51; LoRA v1 78,78 · 72,03; hệ số 0,75: 78,15 · 71,56
- [ ] **[Claude]** Ví dụ cho 34 tool mới của public: hạ ưu tiên, đo trên `unseen_apps` cho thấy tool mới chỉ mất 0,83 điểm (xem [docs/RESULTS.md](docs/RESULTS.md))
- [x] **[Claude]** Dữ liệu fine-tune từ train (sinh `tool_results` thật bằng `ToolEnv`): 1.061 mẫu, đúng prompt lúc chạy, loss chỉ trên lượt assistant (`run/sft/build_data.py`, chưa port vào repo)
- [ ] **[Claude]** Dữ liệu tổng hợp cho app chưa có trong train (dịch vụ ngoài chỉ dùng lúc phát triển)
- [x] **[Claude]** Fine-tune LoRA cho LLM: r16, alpha 32, mọi lớp tuyến tính của phần ngôn ngữ, 2 epoch, ~6 giờ trên H100 (`run/sft/train_lora.py`, chưa port); gộp vào trọng số bằng `scripts/merge_lora.py` (`--lam 0.75` mặc định), cấu hình `configs/qwen3.5-4b-sft.json`
- [ ] **[Claude]** Cải thiện ASR hoặc sửa tên riêng nghe sai
- [ ] **[Claude]** Tối ưu tốc độ: lượng tử hoá, cache prefix, rút gọn prompt → p95 < 20 s
- [ ] **[Bạn]** Nộp public 1–2 lần/ngày, chỉ phiên bản tốt nhất (quota 5 lần/ngày)
- [ ] **[Bạn + Claude]** 12/11: chốt model, adapter, prompt

## Bước 6 · Đóng gói Docker — 10/11 → 15/11 (M3)

- [ ] **[Claude]** Dockerfile offline, trọng số model nằm trong image
- [ ] **[Claude]** Entry point đọc `/data`, ghi `result/submission.jsonl`
- [ ] **[Claude]** Chạy 2 lần → so khớp từng dòng (tái lập)
- [ ] **[Claude]** Đo thời gian trên GPU lớp A30 (thuê theo giờ), ghi p50/p95
- [ ] **[Claude]** Đóng gói code train + inference + dữ liệu; tính checksum
- [ ] **[Bạn]** Theo dõi hướng dẫn Docker riêng của BTC (CUDA, cách chạy GPU)
- [ ] **[Bạn]** Upload image lên Google Drive công khai, nộp form Solution Submission **trước 15/11**

## Bước 7 · Đóng băng và private test — 17/11 → 23/11 (M4)

- [ ] 17–19/11: **không sửa giải pháp**; viết sẵn script chạy private, chạy thử lại trên public
- [ ] **[Bạn]** 20/11 9:00: tải private test
- [ ] **[Claude]** Chạy đúng image đã nộp → `--validate`
- [ ] **[Bạn]** Nộp kết quả private **trước 21/11**; lưu log từng mẫu

---

## Checklist trước khi nộp Docker

- [ ] Tổng tham số < 6B; LLM < 5B; context ≤ 16.384
- [ ] Model phát hành trước 26/10/2026, license hợp lệ
- [ ] Không gọi mạng lúc chạy; trọng số trong image
- [ ] Không đọc / copy / parse `<split>_environment/`
- [ ] Một `ToolEnv` mỗi mẫu; mọi lời gọi có trong bài nộp
- [ ] Seed cố định, giải mã greedy; 2 lần chạy giống nhau
- [ ] p95 < 30 s/mẫu trên GPU lớp A30
- [ ] Đọc `/data`, ghi `result/submission.jsonl`, qua `--validate`
- [ ] Không gán nhãn public / private test
- [ ] Gói nộp: code train, code inference, dữ liệu, link Drive công khai, checksum

## Quy tắc tiết kiệm Vast

1. Việc gì chạy được trên CPU thì làm ở local trước.
2. Chỉ thuê khi đã có danh sách job chạy liền một mạch.
3. Image có sẵn PyTorch/CUDA; cài đặt bằng một lệnh `setup.sh`.
4. Model tải thẳng từ Hugging Face trên máy thuê.
5. Mọi job chạy trong `tmux`, kết quả kéo về local ngay.
6. Phân tích lỗi ở local, không ngồi nghĩ khi máy đang tính tiền.
7. **Stop vẫn tính tiền ổ đĩa** → nghỉ nhiều ngày thì **Destroy**.

## Nhật ký tiến độ

| Ngày | Phiên bản | Thay đổi | Điểm dev | Điểm public | Thời gian/mẫu | Ghi chú |
|---|---|---|---|---|---|---|
| 27/10 | v0 | Zero-shot, Qwen3.5-4B + whisper-large-v3-turbo | 6,39 (dev50) | — | 4,6 s | gọi thừa tham số tuỳ chọn, không bao giờ `ask_missing_info`; không nộp |
| 27/10 | v1 | + 3 ví dụ few-shot BM25 từ `train_fit` + quy tắc prompt mới | 46,85 (dev50, transcript gốc) · **19,18** (dev50, PhoWhisper-medium) | | 4,8 s (p95 8,5 s) | ASR làm mất ~28 điểm: 18/50 mẫu đúng với transcript gốc nhưng sai với ASR |
| 27/10 | v1 public | `outputs/public_v1/submission.jsonl` (sha256 f3b35ad4…), nộp 17:32 | | **23,62** | 4,4 s (p95 8,8 s, max 26,8 s) | **M1 xong**: 634 dòng, 0 lỗi schema, 54 mẫu rỗng |
| 27/10 | v2 | ASR = PhoWhisper-medium **fine-tune** trên 4.094 clip `train_fit` + `unseen_apps` (3 epoch, lr 1e-5, 33 phút trên 3090; `scripts/finetune_asr.py`), LLM giữ nguyên v1 | **44,55** (dev50) | | 4,8 s (p95 7,5 s) | WER dev **28,1% → 9,3%**; gần trần 46,85 của transcript gốc → nút thắt chuyển sang LLM |
| 27/10 | v2 public | `outputs/public_v2/submission.jsonl` (sha256 f7a71198…), nộp 19:55 | | **36,98** | 4,5 s (p95 9,1 s, max 18,4 s) | +13,4 so với v1; thấp hơn dev50 (44,55) — public có ~34 tool không có trong train, few-shot không phủ được |
| 29/10 | v3 (Kaggle) | Qwen3.5-4B + 3 ví dụ BM25 (cả 1.545 mẫu train khi nộp) + bộ lọc tham số tùy chọn 0.2 + bảng ngày 23 dòng có nhãn tuần + ASR fine-tune; prompt tiếng Anh | 51,0 (300 mẫu train ngẫu nhiên, transcript chuẩn, **không phải dev**) | **39,73** | ~30 s trên T4, HF | 45% mẫu public dùng tool mới; 81 mẫu hỏi bằng chữ thay vì `ask_missing_info`, 19 mẫu chạm 8 bước. Chi tiết: [docs/RESULTS.md](docs/RESULTS.md) |
| 29/10 | v4 (code trong `src/`) | v3 + gợi ý ngày tính bằng mã + guard (nhắc một lần khi hỏi bằng chữ, danh sách tool khi gọi tool không có, gợi ý khi tra cứu rỗng, dừng khi kẹt) | train 300 mẫu (Kaggle): 51,21 | **40,36** (29/10 13:03) | | trên public: hỏi bằng chữ 79 → 24 mẫu, chạm 8 bước 19 → 11; điểm thật chờ nộp, xem RESULTS.md |
| 30/10 | v5 (code trong `src/`) | v4 + quy tắc bằng mã (`src/rules.py`: bỏ query liên hệ khi soạn email và sau tra cứu rỗng, bỏ ngày trong `list_events`, gợi ý riêng theo tool khi rỗng, chặn tool sau 2 lần rỗng) | bench 51,75–52,03 (từ 51,21) | **40,89** (30/10 08:22) | | tra cứu rỗng trên public 0,31 → 0,21 mỗi mẫu; gợi ý giờ dời thử và bỏ vì không có lợi; xem RESULTS.md |
| 31/10 | v6 (LoRA SFT) | v5 + LoRA trên Qwen3.5-4B (1.061 mẫu train, 2 epoch, transcript chuẩn), gộp đủ hệ số | **78,78** (dev 300, transcript chuẩn; model gốc 56,66) · unseen_apps 72,03 | **54,04** | | bài rỗng trên public 26 → 74: model từ chối nhiều hơn ở tool mới |
| 31/10 | v7 (LoRA SFT, hệ số 0,75) | v6 gộp với hệ số 0,75 (`scripts/merge_lora.py`) | 78,15 · unseen_apps 71,56 | **54,63** | | bài rỗng 74 → 56; hai bài hơn kém 0,59 điểm nằm trong nhiễu (~1,4); `src/` dựng prompt trùng pipeline đã đo |
| 4–5/11 | C / FULL (LLM học chữ ASR) | LLM huấn luyện trên transcript ASR k-fold có lỗi thật (WER 11,2%); biến thể C giữ 25% chữ chuẩn; rồi học cả 1.545 mẫu (FULL) | dev ASR 68,7 (C) so với 66,1 (v1) | **58,98** (C) · **60,69** (FULL) | | ASR làm mất ~10 điểm trên dev; bản FULL học cả dev nên không còn dev công bằng |
| 9/11 | v6_synth1 + ASR bạn | + 2.524 mẫu tổng hợp (Gemma 4 31B viết, giữ khi hai lời giải cùng trạng thái) → **61,83**; ASR `D_specaug_e8_tta` của bạn → **63,51**; + timeguard và moneyguard → **63,85** | dev ASR 73,19 | **63,85** | | public có app mới; dữ liệu tổng hợp giúp public hơn dev |
| 10/11 | `v8_full_synth12` | + vòng 2 tổng hợp (5.988 mẫu), FULL; thử và bỏ: nhiễu ASR trên mẫu tổng hợp 64,08, nhãn thầy Qwen3.5-27B 63,73, bộ agent v2 của bạn 63,01, ASR `avg_D_M1_tta` 63,98, n-best (không lợi) | | **64,33** | | các bản LLM trong nhiễu ±1,4 |
| 11/11 | v8 + cờ | v8 + `--recheck-new --opt-keep-said` | | **64,38** | | hòa; giữ vì rẻ |
| 11/11 | v8 + cờ + ASR G1F2DM1 | v8 + cờ + ASR `G1F2DM1_optuna_tta7` của bạn | | **65,54** | chưa đo (Docker) | cao nhất; +1,16 so với D_e8_tta chưa tách khỏi nhiễu; chưa có dev của ASR này |
| 12/11 | v17 + cờ + ASR G1F2DM1 | v8 + 630 mẫu augmentation của bạn (FULL, 8.163 mẫu, `training/aug_exp.sh`) | | **66,14** | chưa đo | +0,60 so với v8, hòa |
| 12/11 | **v18 (soup v8 + v17)** + cờ + ASR G1F2DM1 | trung bình trọng số đều của v8 và v17 (`scripts/soup.py`, không huấn luyện) | | **66,60** | chưa đo | cao nhất; +0,46 so với v17, +1,06 so với v8: hòa trong nhiễu; bỏ cùng lúc: app tự bịa (v14: 61,95 so với v6 63,85), prompt JSON 60,32 |
| 11/11 | (bỏ) prompt JSON | cùng công thức v6, context và câu cuối dạng JSON | dev ASR 72,81 (v6 73,19) · unseen_apps 75,25 (v6 71,61) | **60,32** (v6 63,85) | | −3,5: bỏ; unseen_apps (144 mẫu) không dự đoán được public |

WER trên audio dev (942 clip, chưa chuẩn hoá số ↔ chữ): whisper-large-v3-turbo 34,1% (có ảo giác, lặp) · Qwen3-ASR-0.6B 33,4% · **PhoWhisper-medium 28,1%**.

Lưu ý: ASR v2 đã học cả audio của `unseen_apps` → khi chấm LLM trên `unseen_apps`, transcript tốt hơn thực tế một chút; muốn sạch thì fine-tune lại ASR chỉ trên `train_fit`. Lý do chọn ASR (so sánh ứng viên, license, ngân sách tham số): poster https://claude.ai/artifact/1DKuT9ouRUpyg9ZYHw6PPf · slide https://claude.ai/artifact/E399uYcom3K8GVgm6EkQPX.

Bài học buổi 1: máy reliability 96% (Indonesia) rớt mạng giữa chừng → chỉ thuê ≥ 98%; Qwen3.5 trên vLLM cần `max_num_seqs` ≤ số Mamba cache block (đặt 32); để `gpu_memory_utilization` 0,6 cho ASR chạy cùng GPU; tải model từ HF đôi khi treo (xet) → khởi động lại tải.
