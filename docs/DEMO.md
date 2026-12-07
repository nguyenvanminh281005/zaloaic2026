# LifeMate demo (web)

Trang web để người xem nói (hoặc gõ) một yêu cầu tiếng Việt và thấy toàn bộ luồng: ASR nghe được gì → LLM gọi tool nào, từng bước → app nào trong nhà thay đổi → câu trả lời bằng lời.

```
trình duyệt ──(WAV 16 kHz / text)──> serve/app.py ──> lifemate.pipeline.VoiceAgent
   ▲                                    │               ├─ ASR (PhoWhisper soup)
   └──── SSE: transcript, step, call ───┘               ├─ run_agent (Qwen3.5-4B LoRA, prompt giống hệt lúc train)
         (kèm state các app vừa đổi), done              ├─ World: 18 app mô phỏng (zaic_tools), state giữ qua các lượt
                                                        └─ respond: 1–2 câu trả lời từ kết quả tool
```

## Chạy (Docker, cổng 3636)

Cách ngắn: `bash demo.sh on | off | restart | replay | status | logs | build` (bọc các lệnh `docker compose` dưới đây; `status` in trạng thái container, model và VRAM).

```bash
docker compose up -d --build        # http://127.0.0.1:3636 ; tự khởi động lại khi lỗi hoặc khi máy khởi động lại
docker compose logs -f lifemate
docker compose down
LIFEMATE_ARGS="--replay serve/replay.json" docker compose up -d   # không nạp model nào: phát lại bản ghi
IDLE_MINUTES=30 docker compose up -d                              # đổi thời gian nghỉ trước khi trả VRAM
```

- Image (`docker/Dockerfile`, ~270 MB) chỉ là lớp Ubuntu 24.04 + gcc; env Python `aime` (12 GB: vLLM 0.26, torch 2.11 cu128), code, `data/` (trọng số LLM) và `models/` (ASR) được mount từ `/mnt/data`, vì ổ `/` (chỗ Docker lưu image) gần đầy. `docker/entrypoint.sh` tự thêm runtime CUDA 13 của wheel vLLM vào `LD_LIBRARY_PATH` và dựng `serve/world.json` nếu chưa có.
- **Model tự nhả GPU khi nghỉ** (`serve/gpu_pool.py`): LLM cục bộ và ASR chạy trong một tiến trình worker riêng, nạp ở yêu cầu đầu tiên và bị dừng (giết cả cây tiến trình, gồm EngineCore của vLLM) sau `--idle-minutes` (mặc định 15) không có yêu cầu, nên VRAM về 0 trong khi server và container vẫn chạy, giữ nguyên nhà của từng người xem. Yêu cầu sau đó nạp lại; trang hiện "Model đang nghỉ / đang nạp lại… Ns" và thanh thời gian có đoạn "nạp model". Worker chết (OOM…) thì yêu cầu sau dựng worker mới, server không phải khởi động lại. Backend API (`configs/api-*.json`) chạy trong server, không qua worker. `GET /api/health` cho biết model đang nạp hay nghỉ.
- Mặc định: LLM `configs/qwen3.5-4b-sft-demo.json` (vLLM, `gpu_memory_utilization` 0,68 ≈ 11 GB) và ASR `models/asr_soup/G1F2D_all_M1old` trên cùng GPU 16 GB. GPU đang có job khác chiếm VRAM thì lần nạp sẽ báo lỗi trên trang (thử lại khi GPU rảnh), hoặc chạy chế độ xem lại.

Không dùng Docker: `bash serve/run.sh start [app.py args]` (giữ server sống bằng vòng lặp, log ở `outputs/serve/server.log`), cùng cổng 3636 và cùng cơ chế nghỉ.

- Thêm model để so sánh trên trang (ô chọn "Model" hiện khi có từ 2 model): `--llm local=configs/qwen3.5-4b-sft-demo.json api=configs/api-deepseek-v4.1-flash.json`. Backend API là mọi endpoint `/chat/completions` kiểu OpenAI (`lifemate/agent/backends/api.py`), key đọc từ `.env`.
- vLLM trong env `aime` được build cho CUDA 13: `run.sh` / `entrypoint.sh` thêm `nvidia/cu13/lib` vào `LD_LIBRARY_PATH` và tắt sampler FlashInfer (`VLLM_USE_FLASHINFER_SAMPLER=0`, sampler này cần biên dịch JIT bằng nvcc mới; giải mã greedy không cần).

## Giao diện (`serve/static/`, HTML/JS thuần)

- Cột 1: micro (WAV 16 kHz mã hoá ngay trong trình duyệt) hoặc gõ; câu mẫu chia tab (Nhà, Lịch & nhắc, Liên lạc, Ví & mua sắm, Câu khó).
- Cột 2: ASR → LLM → App → Trả lời; từng lời gọi tool hiện ngay khi chạy (tham số, kết quả, JSON); sau cùng là khung **"Đã thay đổi trong nhà"** (diff dễ đọc của state: "đèn phòng khách · nguồn: bật → tắt", "+ báo thức 05:45 T5 26/11") và thanh thời gian theo tỉ lệ (nạp model / ASR / LLM + app / trả lời).
- Cột 3: 18 app; ô vừa đổi được tô sáng; **bấm một ô để lấy câu gợi ý** cho app đó.
- Thanh trên: trạng thái model và VRAM (đang chạy / đang nghỉ / xem lại), nút **Đọc to**, "Cách hoạt động", "Làm lại".

**Đọc to** (`serve/tts.py`, `POST /api/tts`): Piper TTS trên CPU, không tốn VRAM, ~0,15 s cho một câu trả lời, giữ 256 câu gần nhất trong bộ nhớ. Giọng `vi_VN-vais1000-medium` là giọng Piper tiếng Việt duy nhất đọc đúng thanh điệu với `piper-tts` 1.9 (espeak-ng mới ghi thanh bằng chữ số 1–7; `25hours_single`, `vivos` không có các ký hiệu này nên mất hết dấu). Cài một lần:

```bash
/mnt/data/Application/miniconda3/envs/aime/bin/pip install piper-tts      # thêm onnxruntime, không đổi gói nào có sẵn
mkdir -p models/tts && for e in onnx onnx.json; do curl -fL -o models/tts/vi_VN-vais1000-medium.$e \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.$e; done
```

Không có file giọng (hoặc `--tts none`) thì trang dùng giọng của trình duyệt như trước.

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

## Bộ đo

`bench/demo_cases.py` (117 câu thường ngày), `bench/hard_cases.py` (55 câu khó) và `bench/more_cases.py` (83 câu: nhiều lượt, điều kiện, thiếu thông tin, ngoài phạm vi, tiếng địa phương, các tool còn lại) trên chính ngôi nhà này, `--set all` = 255 câu (sai số 95% khoảng ±4–5 điểm); kết quả và phân tích ở [RESULTS.md](RESULTS.md#bộ-đo-trên-ngôi-nhà-demo-122026).

```bash
PYTHONPATH=. python scripts/bench_demo.py check --set hard                 # mọi đáp án chạy được, đổi trạng thái đúng
PYTHONPATH=. python scripts/bench_demo.py review --set hard                # bench/hard_review.md để duyệt nhãn
PYTHONPATH=. python scripts/bench_demo.py run --set hard --llm configs/qwen3.5-4b-sft-demo.json --name lora --opt-filter 0
PYTHONPATH=. python scripts/bench_demo.py rescore --set hard --name lora   # chấm lại sau khi sửa nhãn, không cần GPU
```

## Chọn model: API miễn phí hay model của dự án trên GPU

`bash demo.sh on` (mặc định `serve/app.py`: `--llm api=configs/api-nemotron-super-free.json gpu=configs/qwen3.5-4b-sft-demo.json`):

- Mặc định trả lời bằng **Nemotron 3.5 Super** (`nvidia/nemotron-3.5-super-vl:free` trên OpenRouter, miễn phí; key `OPEN_ROUTER_API_KEY` trong `.env`). Cùng prompt, ví dụ truy hồi và luật với model 4B.
- Người xem bấm **"Model của dự án"** để chạy Qwen3.5-4B LoRA trên GPU. Nút chỉ mở khi GPU còn đủ chỗ (tính cả ASR nếu nó đang nằm trên GPU): vLLM cần `gpu_memory_utilization` × VRAM trống (0,68 × 16 GB ≈ 11,1 GB, + 256 MB dư); dòng dưới nút ghi GPU đang rảnh hay bận (trống bao nhiêu, cần bao nhiêu), trang hỏi lại mỗi 15 s.
- Nếu GPU bị chiếm giữa lúc kiểm tra và lúc nạp (hoặc nạp lỗi, ví dụ hết bộ nhớ), câu đó tự chạy bằng API và trang hiện "GPU vừa bận… chạy bằng Nemotron qua API".
- ASR (PhoWhisper) chạy trong worker riêng trên **GPU** (≈ 1,8 GB VRAM, ≈ 1,5 s một câu dài, nạp ≈ 8 s), tách khỏi LLM nên nói vào micro không kéo LLM 4B lên GPU. Nếu GPU đầy tới mức không nạp nổi, worker tự nạp lại trên CPU (≈ 6,6 s một câu); lần nạp sau (sau khi nghỉ `IDLE_MINUTES`) lại thử GPU trước. `--asr-device cpu` để luôn chạy trên CPU.
- `bash demo.sh api`: chỉ có API, GPU không bao giờ bị đụng tới. Dùng khi đang huấn luyện dài: ở chế độ `on`, model có thể được nạp vào lúc GPU tạm rảnh rồi chiếm ≈ 11 GB cho tới khi nghỉ đủ `IDLE_MINUTES`, làm job huấn luyện sau đó thiếu bộ nhớ.

Chọn model miễn phí (20 mẫu đầu của `splits/dev.txt`, transcript chuẩn, công thức chấm chính thức, 4 luồng): nemotron-3.5-super-vl 89,4 (23 s), nemotron-3-ultra-550b 85,0 (48 s, `configs/api-nemotron-ultra-free.json`), nemotron-3.5-lightning 53,3. Model miễn phí của OpenRouter có giới hạn lượt gọi theo ngày và theo phút (mỗi câu hỏi tốn 2–4 lượt gọi); prompt có thể bị nhà cung cấp ghi lại, nhưng ngôi nhà ở đây là dữ liệu mô phỏng.

Container cần `SSL_CERT_FILE=/opt/env/ssl/cert.pem` (đặt trong `compose.yaml`): env conda mount ở `/opt/env` nên OpenSSL của nó tìm chứng chỉ ở đường dẫn của máy chủ và mọi lời gọi https đều lỗi `CERTIFICATE_VERIFY_FAILED`.

## Chế độ xem lại (khi GPU tắt)

Để link trên CV lúc nào cũng mở được, trang có chế độ phát lại các lượt chạy thật, không nạp model nào:

```bash
# khi GPU rảnh: chạy model thật trên các câu mẫu của trang + các câu một lượt của bench (≈ 115 câu, vài phút)
PYTHONPATH=. python serve/record.py --llm configs/qwen3.5-4b-sft-demo.json      # -> serve/replay.json
# sau đó, GPU tắt hay bận đều được:
LIFEMATE_ARGS="--replay serve/replay.json" docker compose up -d    # hoặc: bash serve/run.sh start --replay serve/replay.json
```

- Mỗi bản ghi giữ mọi sự kiện kèm thời điểm thật (độ trễ hiển thị là độ trễ thật). Khi phát lại, ngôi nhà của người xem về trạng thái ban đầu và các lời gọi `executed` được chạy lại trên đó, nên các ô app thay đổi đúng như lúc chạy thật.
- Trang hiện dải "Chế độ xem lại", câu mẫu lấy từ bản ghi; micro và ô gõ bị khoá, câu ngoài bản ghi nhận thông báo lỗi.
- Server trực tiếp ghi mọi request vào `outputs/serve/recordings.jsonl` (`--record none` để tắt): `time`, `ip`, `country`, `region`, `city` (từ header Cloudflare `CF-Connecting-IP`, `CF-IPCountry`, `cf-region`, `cf-ipcity`; hai header sau chỉ có khi bật Managed Transform "Add visitor location headers"; request từ máy này không có các trường đó), `turn` (0 = nhà còn nguyên, chỉ những dòng này dùng được cho chế độ xem lại), câu yêu cầu, backend và mọi sự kiện.
- `serve/replay.json` chứa state sinh từ dữ liệu thi nên không commit, như `world.json`.

## Đưa ra ngoài

Server chỉ nghe `127.0.0.1`. Để chia sẻ, trỏ một hostname của cloudflared tunnel vào server (micro trên trình duyệt chỉ chạy qua https hoặc localhost, tunnel cho sẵn https).

Tunnel trên máy này chạy bằng token (`cloudflared.service`), nên hostname thêm trên dashboard chứ không qua file config: Cloudflare Zero Trust → Networks → Tunnels → tunnel đang chạy → Public Hostname → Add: subdomain `lifemate`, domain `nvming.id.vn`, service `HTTP` · `localhost:3636`.

Trang công khai: khách chỉ thấy `serve/static/` và `/api/*` (không có đường đọc file nào khác); mỗi khách một bản nhà riêng, tối đa 64 phiên, yêu cầu tối đa 400 ký tự / 60 s audio, model chạy lần lượt.

**Giới hạn lượt hỏi** (`serve/ratelimit.py`): mặc định mỗi IP 20 câu / 10 phút và 100 câu / ngày (`--limit-ip`), cả trang 600 câu / ngày (`--limit-total`), cửa sổ trượt, giữ trong bộ nhớ (khởi động lại server thì đếm lại). IP lấy từ header `CF-Connecting-IP` do Cloudflare gắn; vì cổng 3636 chỉ mở cho localhost, yêu cầu không có header này là từ chính máy này và không bị giới hạn. `/api/ask` dùng quota này; câu không hợp lệ (rỗng, quá dài) không bị trừ lượt. Hết lượt thì trả 429 kèm `Retry-After` và câu báo tiếng Việt; trang hiện "Còn N lượt hỏi trong 10 phút tới". Đổi qua compose: `LIFEMATE_ARGS="--limit-ip 10/10m,50/1d" docker compose up -d`.

Hai endpoint phụ có quota riêng (dạng `theo IP;cả trang`): tìm nhạc YouTube `--limit-music 10/10m,30/1d;80/1d` (mỗi lần tìm tốn 100 trong 10.000 đơn vị quota/ngày của key; bài đã có trong cache không bị đếm) và đọc to bằng Piper `--limit-tts 40/10m,300/1d;3000/1d`. Hết lượt tìm nhạc thì thanh nhạc báo lỗi; hết lượt đọc to thì trang chuyển sang giọng của trình duyệt.
