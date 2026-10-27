# LifeMate – Lộ trình thực hiện

> Zalo AI Challenge 2026 · Track LifeMate. Lập ngày 27/10/2026.
> Đánh dấu `[x]` khi xong. Ai làm: **[Claude]** = Claude Code làm trong repo, **[Bạn]** = bạn tự làm (tài khoản, thanh toán, nộp bài).
> Kế hoạch trực quan: https://claude.ai/artifact/PsR3c7swuKb4sYhbvJMmJp
> Ghi chú cho Claude Code: [CLAUDE.md](CLAUDE.md)

**Đang làm:** Bước 3 · Chuẩn bị thuê GPU (Bước 0–2 xong ngày 27/10 trên nhánh `dungx`).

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
    │   └── asr.py              # phiên âm audio
    ├── scripts/
    │   ├── make_splits.py      # ✅ tách train_fit / dev / unseen_apps
    │   ├── evaluate.py         # ✅ chấm submission trên train
    │   ├── transcribe.py       # ASR toàn bộ audio → cache
    │   └── predict.py          # ✅ chạy agent → submission.jsonl
    ├── splits/                 # ✅ danh sách id (có commit)
    ├── tests/                  # ✅ pytest
    ├── configs/
    ├── docker/
    ├── outputs/                # transcript, log, submission (KHÔNG commit)
    ├── requirements.txt
    └── setup.sh                # cài đặt một lệnh trên máy GPU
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

> Ước lượng prompt trên train (heuristic 3 ký tự/token, cần đo lại bằng tokenizer thật): p50 ≈ 5.100, p95 ≈ 8.000, max ≈ 9.900 token với tool dạng JSON, chưa mẫu nào phải cắt history.

## Bước 3 · Chuẩn bị thuê GPU — 29/10 (chưa tốn tiền)

- [ ] **[Claude]** `requirements.txt` ghi rõ phiên bản; `setup.sh` cài thư viện + tải model + giải nén dữ liệu
- [ ] **[Claude]** `transcribe.py`: ASR batch, lưu cache transcript, đo WER với `audio_text`
- [ ] **[Claude]** Backend LLM thật trong `llm.py` (inference engine nhanh trên GPU)
- [ ] **[Claude]** Lập bảng model ứng viên + kiểm tra ngày phát hành và license
  - ASR: họ Whisper / PhoWhisper (~0,3–0,8B)
  - LLM: ~3–4B có gọi tool (họ Qwen3-4B, Gemma 3 4B)
- [ ] **[Bạn]** Tạo SSH key: `ssh-keygen -t ed25519`, thêm public key vào tài khoản Vast
- [ ] **[Bạn]** Nạp tiền Vast vừa phải (đó là mức trần chi tiêu)
- [ ] **[Bạn]** Đặt file zip dữ liệu ở kho **riêng tư** tải nhanh (Google Drive cá nhân…) — không công khai
- [ ] **[Bạn + Claude]** Viết sẵn danh sách việc cho buổi thuê đầu tiên (Bước 4)

**Xong khi:** mọi script đã chạy được với MockLLM; trên máy GPU chỉ cần `git clone && bash setup.sh`.

## Bước 4 · Buổi thuê Vast đầu tiên — 30/10 → 02/11 (M1)

Chọn máy: RTX 3090/4090 24 GB, ổ 60–100 GB, mạng tải nhanh, reliability cao, máy Verified; xem cả giá lưu trữ và băng thông.

- [ ] **[Bạn]** Thuê máy, gửi Claude lệnh SSH (`ssh -p <port> root@<ip>`)
- [ ] **[Claude]** Thêm alias `vast` vào `~/.ssh/config`, `git clone`, `bash setup.sh`
- [ ] **[Claude]** Mọi job chạy trong `tmux`, ghi log ra `outputs/`
- [ ] **[Claude]** ASR toàn bộ audio train + public → cache transcript → kéo về local
- [ ] **[Claude]** So WER 2 model ASR, chọn một
- [ ] **[Claude]** Agent zero-shot trên **dev** → điểm local + thời gian/mẫu
- [ ] **[Claude]** Sửa prompt 1–2 vòng dựa trên lỗi
- [ ] **[Claude]** Chạy **public test** → `submission.jsonl` → `--validate`
- [ ] **[Bạn]** Nộp lên portal → ghi điểm vào Nhật ký bên dưới
- [ ] **[Bạn]** Kéo hết kết quả về rồi **Stop** (nghỉ ngắn) hoặc **Destroy** (nghỉ nhiều ngày)

**Xong khi (M1):** có điểm trên leaderboard public, điểm dev, thời gian trung bình mỗi mẫu.

## Bước 5 · Cải tiến có đo lường — 03/11 → 12/11 (M2)

Mỗi thay đổi: giả thuyết → chạy dev + app ẩn → chấm → đọc 20–30 mẫu sai → giữ nếu điểm dev tăng.

- [ ] **[Claude]** Phân tích lỗi theo nhóm: ASR sai · chọn sai tool · sai tham số · thiếu bước đọc · nhầm 3 nhánh
- [ ] **[Claude]** Dữ liệu fine-tune từ train (sinh `tool_results` thật bằng `ToolEnv`)
- [ ] **[Claude]** Dữ liệu tổng hợp cho app chưa có trong train (dịch vụ ngoài chỉ dùng lúc phát triển)
- [ ] **[Claude]** Fine-tune LoRA cho LLM (thuê card lớn hơn nếu cần)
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
| | v0 | Zero-shot | | | | |
