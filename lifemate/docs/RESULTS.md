# Kết quả đo và việc nên làm tiếp

Cập nhật 29/10/2026. Điểm ở đây đo bằng pipeline Kaggle của Tân (HF transformers trên T4, thư mục `baseline/` ngoài repo, 2 GPU chạy song song). Thuật toán đã được port vào `src/` của repo này; **điểm chưa được đo lại trên pipeline vLLM của repo** (xem "Kiểm tra port").

## Cách đo

- **Bench:** 300 mẫu train ngẫu nhiên (seed 2026, loại 5 mẫu ví dụ cố định), **không phải `splits/dev.txt`**; có cả 5 app mà `unseen_apps` tách riêng. Kho ví dụ BM25 và thống kê bộ lọc loại 300 mẫu này (còn 1.240 mẫu).
- "Transcript chuẩn" = đưa thẳng `audio_text` cho LLM, bỏ qua ASR. "Đầu-cuối" = qua ASR.
- So hai cấu hình bằng so cặp từng mẫu và khoảng tin cậy bootstrap 95%. Sai số lấy mẫu của một con số 300 mẫu khoảng ±2–2,5 điểm.
- Greedy, tái lập được: các mẫu không bị thay đổi nào tác động cho đúng kết quả từng bit giữa hai lần chạy.

## Bench, transcript chuẩn

| Cấu hình | LLM | Điểm | Hash đúng | Ghi chú |
|---|---|---|---|---|
| Prompt tiếng Việt, 7 luật, 5 ví dụ cố định | Qwen3-4B-Instruct-2507 | 24.82 | 38.4% | mốc đầu |
| Prompt tiếng Anh | Qwen3-4B-Instruct-2507 | 25.66 | 39.8% | +0,85, khoảng tin cậy gồm 0: ngôn ngữ không quan trọng |
| Prompt tiếng Anh v2 (11 luật, nhắc ngày) | Qwen3-4B-Instruct-2507 | 24.52 | 38.0% | thêm luật vào prompt không giúp, model bỏ qua luật |
| + 3 ví dụ BM25 | Qwen3-4B-Instruct-2507 | 36.96 | 49.3% | **+11,3** (khoảng tin cậy [+7,6, +15,2]) |
| + 3 ví dụ BM25 | Qwen-SEA-LION-v4-4B-VL | 37.64 | 50.0% | ngang Qwen3-4B, không đáng đổi |
| + 3 ví dụ BM25 | **Qwen3.5-4B**, tắt thinking | 46.61 | 62.7% | **+9,65** so với Qwen3-4B-Instruct |
| + bộ lọc tham số tùy chọn (0.2) | Qwen3.5-4B | **51.52** | 64.8% | **+4,90** ([+2,76, +7,24]); 66 mẫu bị bỏ ít nhất một tham số |
| + bảng ngày 23 dòng có nhãn tuần | Qwen3.5-4B | 50.99 | 64.4% | −0,52 ([−2,12, +1,07]): trung bình trên train |
| + gợi ý ngày, guard, prompt en4 | Qwen3.5-4B | 51.21 | 64.4% | +0,22 so với bảng 23 dòng ([−1,43, +1,82]), −0,30 so với bộ lọc 0.2: trung tính trên train. Guard nhắm vào lỗi thấy trên public. Nhắc lại (nudge) ở 15 mẫu (5%), dừng vì kẹt 3 mẫu, 10 mẫu có call trùng bị chặn, không mẫu nào chạm 8 bước (bản trước 2) |

Đã loại: Qwen3-4B-Thinking-2507 (sinh ~2.400 token mỗi mẫu, không vừa 30 giây), Qwen3.5-4B bật thinking (468 token mỗi mẫu so với 122, không hơn trên 10 mẫu), Gemma 4 E4B/E2B (8B/5,1B tổng, vượt ngân sách tham số).

## ASR (đầu-cuối)

Trên **64 mẫu** của bench nằm trong `splits/dev.txt` (ASR fine-tune chưa từng nghe), Qwen3.5-4B + BM25:

| ASR | Điểm | Hash đúng |
|---|---|---|
| Transcript chuẩn (trần) | 52.19 | 70.0% |
| PhoWhisper-medium gốc | 31.94 | 40.0% |
| PhoWhisper-medium fine-tune (`models/phowhisper-medium-ft-lifemate`) | 45.20 | 58.3% |

Fine-tune hơn gốc **+13,27** ([+3,0, +23,7]); còn kém trần 6,99 nhưng khoảng tin cậy [−16,0, +1,5] gồm 0. WER thô trên 194 clip chưa từng nghe: 28,7% → 8,6%. Trên 236 mẫu còn lại của bench model đã học thuộc (WER 0,6%): **không đo đầu-cuối trên các mẫu `train_fit` hay `unseen_apps` bằng ASR này**.

## Public

| Bản nộp | Điểm | Ghi chú |
|---|---|---|
| v1 của bạn bạn | 23.62 | |
| v2 của bạn bạn (ASR fine-tune) | 36.98 | |
| v3 (29/10): ASR fine-tune + Qwen3.5-4B + BM25 toàn bộ train + bộ lọc 0.2 + bảng ngày 23 dòng, 634 mẫu | **39.73** | thấp hơn bench 11 điểm |
| v4 (29/10): thêm gợi ý ngày và guard, ASR fine-tune chạy lại, 634 mẫu | **40.36** | +0,63 so với v3, nộp 29/10 13:03; file đã qua `zaic_tools --validate` (0 lỗi) |

Bài nộp không có đáp án nên chỉ có số liệu hành vi (đếm trên đầu ra của model):

| | v3 | v4 |
|---|---|---|
| Mẫu nộp rỗng | 31 (4,9%) | 26 (4,1%) |
| Mẫu có `ask_missing_info` (đáp án train hỏi ở 14%) | 15 (2,4%) | 31 (4,9%) |
| Tổng số call | 1.660 | 1.781 |
| Mẫu kết thúc bằng một câu hỏi chữ | 79 (67 không có lệnh hỏi) | **24** (7 không có lệnh hỏi) |
| Mẫu chạm giới hạn 8 bước | 19 | 11 |
| Call bị từ chối | 24 | 12 |
| Call trùng bị chặn | 81 | 64 |
| Mẫu bị nhắc (nudge) / dừng vì kẹt | 0 / 0 | 56 / 27 |
| Trong 57 mẫu có từ chỉ ngày, số mẫu có call dùng đúng ngày gợi ý | 28 | **39** |
| Mẫu giống hệt v3 (call và `state_hash`) | | 495 trên 634 |

v3 vẫn có **282 trên 634 mẫu (45%) gọi 34 tool mới**. Hai mẫu gọi tool không cài (`public_0087`, `public_0424`) giờ dừng sau 2 bước thay vì bị từ chối 8 lần; `public_0221`, `public_0213` và `public_0665` thoát vòng lặp. Điểm thật là 40.36 (+0,63): hành vi sửa nhiều (22% mẫu đổi) nhưng điểm gần như không đổi, tức phần lớn thay đổi hoặc trung tính, hoặc đúng và sai bù nhau. Số "dùng đúng ngày gợi ý" chỉ là chỉ báo (gợi ý đúng 8/9 và 22/26 trên nhãn train).

## Phân tích lỗi của cấu hình tốt nhất (bench, Qwen3.5-4B, trước bộ lọc)

160,2 trên 300 điểm bị mất. Tỉ lệ điểm mất theo nhóm:

| Nhóm | % điểm mất | Mô tả |
|---|---|---|
| Tham số tùy chọn thừa hoặc thiếu | ~27% | thêm `room`, `label`, `note`, `repeat`...; bộ lọc ở trên sửa phần lớn |
| Sai giá trị tham số | 23% | giờ ngày sai (10 trên 37 mẫu liên quan phép dời giờ "trước 30 phút"), địa điểm bịa thay vì lấy từ kết quả lịch |
| Đáp án hỏi lại, model làm luôn | 16% | theo tham số đáp án hỏi: 17 mẫu hỏi một ID (model chọn bừa ứng viên), 9 mẫu hỏi một giá trị còn thiếu (model tự bịa); model chỉ hỏi 12 lần trong 43 mẫu cần hỏi |
| Thừa hoặc sai call ghi | 18% | điều kiện và ngoại lệ ("trừ", "riêng", "còn không"): làm cả hai nhánh, so giá sai nhánh |
| Dừng sớm, không gọi tool | 9% | |
| Đáp án rỗng nhưng model vẫn làm | 4% | |

Thử nghiệm không thành: ép hỏi lại bằng mã khi `contacts.search` ra từ 2 người (−0,9, vì câu như "chị Mai bên hậu cần" đã phân biệt rõ), bắt cụm đổi ý bằng regex ("à thôi" chỉ có 44% là đáp án rỗng).

## Lỗi quan sát được trên public (cần làm tiếp)

1. **Hỏi bằng chữ thay vì `ask_missing_info`:** 81 mẫu (12,8%) kết thúc bằng một câu hỏi chữ, 69 mẫu không có lệnh hỏi nào. Trên train là 7%.
2. **Kẹt vòng lặp:** gọi tool không cài (`public_0087`, `public_0424`: bị từ chối đủ 8 lần, cho 0 điểm); tra cứu ra rỗng rồi đoán lại (`public_0221` "Thôi chuyển cho Lan đi nha": `contacts.search` rỗng 7 lần; `public_0665` đoán mã cổ phiếu; `public_0536` đoán trạm xe buýt; `public_0213` tìm chuyến bay 4 lần).
3. **Ngày:** 3 trên 10 mẫu có "thứ X tuần sau" vẫn sai dù bảng có nhãn tuần.
4. **ASR trên từ lạ:** nhiều tên riêng và địa danh nghe sai ("Mê Chì", "con rạp da"); chưa đo được WER thật vì public không có chữ đúng.

Mục 1–3 đã có guard và gợi ý ngày trong `src/agent.py` và `src/dates.py` (v4 ở trên: hành vi đổi đúng hướng nhưng điểm chỉ +0,63). Mục 4 và 34 tool mới chưa có giải pháp.

## Việc nên làm tiếp

1. **Ví dụ cho 34 tool mới** (45% mẫu public): sinh bằng LLM ngoài từ catalog + mã simulator (được phép lúc phát triển, **không** dùng câu hay trạng thái của public/private), lọc bằng `ToolEnv`, thêm vào kho BM25. Kiểm chứng trước bằng cách giả vờ 5 app train là chưa thấy (`splits/unseen_apps.txt`). Nên hỏi BTC xem việc dùng catalog public để sinh dữ liệu có ổn không.
2. **Hỏi lại đúng lúc** (nhóm 3 ở phân tích lỗi): hiện kết quả tool trong ví dụ BM25 để model thấy "ra 2 kết quả thì hỏi"; thử K=5; hoặc dữ liệu hỏi lại kiểu AskToAct (xóa tham số khỏi yêu cầu đầy đủ) rồi LoRA.
3. **Giờ suy ra** ("trước 45 phút", "muộn nửa tiếng"): công cụ cộng trừ giờ nội bộ trong vòng lặp, không ghi vào bài nộp.
4. **Điều kiện, ngoại lệ:** thử cho model suy nghĩ chỉ ở câu có "nếu", "trừ", "riêng", "còn không".
5. **Docker và tốc độ:** vLLM với prefix caching trên GPU lớp A30, tải model offline, đo p95 (guard còn giúp giới hạn 30 giây vì cắt vòng lặp 8 bước).
6. Hỏi BTC cách đếm tham số (Qwen3.5-4B là 4,66B gồm vision encoder, dưới 5B).

## Cái giá của bộ lọc tham số

Bộ lọc bỏ cả những tham số mà đáp án đôi khi có thật. Chạy đáp án chuẩn qua bộ lọc 0.2: bench 99.08, **`splits/dev.txt` khoảng 96.5** (27 tham số của đáp án dev bị bỏ ở 20 trên 300 mẫu; nhiều nhất là `calendar.list_events.date_from` và `date_to`, đáp án truyền ở ~17% số call, ngay dưới ngưỡng). Một model hoàn hảo cũng không vượt trần đó. Ngưỡng 0.1 và 0.3 cho lợi ích nhỏ hơn trên bench (+2,8 và +3,1 so với +4,0), nên 0.2 là điểm cân bằng, nhưng nên chọn lại ngưỡng khi đo trên `dev`.

## Kiểm tra port

- Prompt hệ thống và câu yêu cầu cuối của `src/prompts.py` + `src/dates.py` **trùng từng ký tự** với prompt đã đo (cùng ví dụ truy hồi, 300 mẫu, 600 so sánh).
- `run_agent` với `guards=False` phát lại đầu ra thô của lần chạy Kaggle Qwen3.5 (prompt en3, bộ lọc 0.2) cho **đúng cả 300 mẫu**: danh sách call và `state_hash` giống hệt.
- 53 test pytest qua (25 cũ + test mới cho ngày, bộ lọc, guard, prompt).

## Khác biệt giữa pipeline này và pipeline Kaggle (cần biết khi so điểm)

| | Repo này (`src/`) | Pipeline Kaggle |
|---|---|---|
| Truy hồi ví dụ | `ExampleBank`: BM25 một từ, thêm trọng số 0,5 cho lượt user trước | từ và cặp từ, bỏ dấu, không dùng lượt trước (đo ngoại tuyến nhỉnh hơn nhẹ, trong sai số) |
| Engine | vLLM + prefix caching (nhanh) | HF transformers batch 1, ~30 giây/mẫu trên T4 |
| Số bước tối đa | 8 (đổi từ 10) | 8 |
| ASR | `scripts/transcribe.py` | `--language vi`, tối đa 200 token |
| Call trùng | chặn mọi call giống hệt (`--no-block-repeats` để về luật cũ) | như trái |
| `ask_missing_info` | không kết thúc mẫu (`--ask-ends-run` để về luật cũ) | như trái |
