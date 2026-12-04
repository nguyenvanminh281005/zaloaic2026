# LifeMate demo (web)

Trang web để người xem nói (hoặc gõ) một yêu cầu tiếng Việt và thấy toàn bộ luồng: ASR nghe được gì → LLM gọi tool nào, từng bước → app nào trong nhà thay đổi → câu trả lời bằng lời.

```
trình duyệt ──(WAV 16 kHz / text)──> serve/app.py ──> lifemate.pipeline.VoiceAgent
   ▲                                    │               ├─ ASR (PhoWhisper soup)
   └──── SSE: transcript, step, call ───┘               ├─ run_agent (Qwen3.5-4B LoRA, prompt giống hệt lúc train)
         (kèm state các app vừa đổi), done              ├─ World: 18 app mô phỏng (zaic_tools), state giữ qua các lượt
                                                        └─ respond: 1–2 câu trả lời từ kết quả tool
```

## Chạy

```bash
cd lifemate
bash serve/run.sh start          # dựng serve/world.json nếu chưa có, nạp model, tự khởi động lại nếu chết
bash serve/run.sh status | log | stop
# mở http://127.0.0.1:8000
```

- Mặc định: LLM `configs/qwen3.5-4b-sft-demo.json` (vLLM, `gpu_memory_utilization` 0,68 ≈ 10,5 GB) và ASR `models/asr_soup/G1F2D_all_M1old` (fp16 ≈ 1,5 GB) trên cùng GPU 16 GB. GPU đang có việc khác thì thêm `--asr-device cpu` (ASR ~1,3 s/câu trên CPU).
- Thêm model để so sánh trên trang (ô chọn "Model" hiện khi có từ 2 model): `bash serve/run.sh start --llm local=configs/qwen3.5-4b-sft-demo.json api=configs/api-gpt-4.1-mini.json` (đặt `OPENAI_API_KEY` trước). Backend API là mọi endpoint `/chat/completions` kiểu OpenAI (`lifemate/agent/backends/api.py`); sửa `model` / `base_url` trong `configs/api-*.json`.
- Env: `PY` (mặc định env `aime`), `PORT` (8000). Log ở `outputs/serve/server.log`.
- vLLM trong env `aime` được build cho CUDA 13: `run.sh` tự thêm `nvidia/cu13/lib` vào `LD_LIBRARY_PATH` và tắt sampler FlashInfer (`VLLM_USE_FLASHINFER_SAMPLER=0`, sampler này cần biên dịch JIT bằng nvcc mới; giải mã greedy không cần).
- Engine vLLM chết (OOM...) thì server tự thoát để `run.sh` dựng lại sau 10 s.

## Ngôi nhà mô phỏng

`scripts/build_demo_world.py` lấy ngữ cảnh của mẫu `train_0283` (Anh Nam, Đà Nẵng, đồng hồ 25/11/2026 15:10) và state của 18 app (`DEMO_APPS` trong `lifemate/tools/sandbox.py`), mỗi app lấy từ mẫu train có nhiều dữ liệu nhất; số dư ví được nâng lên 3,5 triệu. 18 app ≈ 6k token mô tả tool, cỡ một mẫu thi (mẫu train có tối đa 18 app), nên LoRA chạy đúng phân bố nó đã học. `serve/world.json` sinh từ dữ liệu thi nên không commit.

Mỗi người xem (cookie) có một bản ngôi nhà riêng, tối đa 64 phiên; nút "Làm lại" đưa về ban đầu. Model dùng chung, chạy lần lượt từng yêu cầu.

## Những điểm khác bài thi

- **Hội thoại nhiều lượt**: các lượt trước được đưa lại cho agent dưới dạng `history` đúng như mẫu thi; lời của trợ lý trong history là câu trả lời bằng lời (dữ liệu train cũng vậy), nhờ đó "200 nghìn nhé" sau câu hỏi "chuyển bao nhiêu" được hiểu đúng.
- **Câu trả lời bằng lời** (`VoiceAgent.respond`): LoRA luôn kết thúc bằng "Xong." (điểm thi không tính câu trả lời), nên sau vòng agent có một lượt sinh riêng với prompt khác, điền sẵn "Dạ," để model không lặp thói quen cũ. Lời chào / cảm ơn không gọi tool được đáp bằng câu có sẵn. Bước này không ảnh hưởng lời gọi tool.
- Prompt của agent không đổi: `tests/test_golden.py` kiểm từng prompt trên 300 mẫu dev.

## Đo trên RTX 5060 Ti (vLLM, prefix caching)

| Yêu cầu | Lời gọi | Tổng |
|---|---|---|
| Tắt đèn phòng khách, bật điều hoà 26 độ | get_status, light_set, climate_set | ~4 s |
| Báo thức 5:45 sáng mai + nhắn mẹ về muộn | contacts.search, alarm.create, sms.send | ~4 s |
| Mai trời có mưa không? | weather.get_forecast | ~1,5 s |
| Đặt một tô bún bò Huế đặc biệt | list_restaurants, get_menu, place_order | ~4 s |
| (giọng nói thật, train_0007) "năm giờ nhé, à không, năm rưỡi sáng mai" | alarm.create 05:30 | 3,6 s (ASR 1,3 s) |

Bản HF transformers (`configs/qwen3.5-4b-sft-hf.json`, không cần vLLM) cho cùng lời gọi nhưng chậm 3–6 lần (12–27 s/yêu cầu).

## Đưa ra ngoài

Server chỉ nghe `127.0.0.1`. Để chia sẻ, trỏ một hostname của cloudflared tunnel vào `http://127.0.0.1:8000` (micro trên trình duyệt chỉ chạy qua https hoặc localhost, tunnel cho sẵn https).
