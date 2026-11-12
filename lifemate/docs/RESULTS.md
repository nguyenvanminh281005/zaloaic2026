# Kết quả đo và việc nên làm tiếp

Cập nhật 29/10/2026. Điểm ở đây đo bằng pipeline Kaggle của Tân (HF transformers trên T4, thư mục `baseline/` ngoài repo, 2 GPU chạy song song). Thuật toán đã được port vào `src/` của repo này; **điểm chưa được đo lại trên pipeline vLLM của repo** (xem "Kiểm tra port").

## Cách đo

- **Bench:** 300 mẫu train ngẫu nhiên (seed 2026, loại 5 mẫu ví dụ cố định), **không phải `splits/dev.txt`**; có cả 5 app mà `unseen_apps` tách riêng. Kho ví dụ BM25 và thống kê bộ lọc loại 300 mẫu này (còn 1.240 mẫu).
- "Transcript chuẩn" = đưa thẳng `audio_text` cho LLM, bỏ qua ASR. "Đầu-cuối" = qua ASR.
- So hai cấu hình bằng so cặp từng mẫu và khoảng tin cậy bootstrap 95%. Sai số lấy mẫu của một con số 300 mẫu khoảng ±2–2,5 điểm.
- Greedy, tái lập được: các mẫu không bị thay đổi nào tác động cho đúng kết quả từng bit giữa hai lần chạy.

## Bản tốt nhất (12/11): public 66,60, v18 = trung bình trọng số của v8 và v17

Cấu hình: như mục dưới (11/11) nhưng trọng số LLM là **trung bình đều của hai mô hình đã gộp LoRA hệ số 1,0**: `v8_full_synth12` và `v17_full_aug` (v8 cộng 630 mẫu augmentation của bạn cùng đội, FULL, 8.163 mẫu). Prompt, truy hồi BM25, guard, luật và `src/` **không đổi** (chỉ đổi file trọng số: `configs/qwen3.5-4b-sft-v18.json`, dựng bằng `scripts/build_v18.sh`). Huấn luyện v17: `training/aug_exp.sh` (cần bộ augmentation của bạn ở `training/inputs/augmentation/`, không nằm trong git vì là dữ liệu dẫn xuất từ train); trộn: `training/soup_exp.sh`, `scripts/soup.py` (248 tensor có LoRA được lấy trung bình, 490 tensor còn lại giống nhau và chép nguyên; không đổi số tham số).

| Bản (cùng ASR `G1F2DM1_optuna_tta7`, guard, `--recheck-new --opt-keep-said`) | Public |
|---|---|
| v8 | 65,54 |
| v17 (v8 + 630 mẫu augmentation) | 66,14 |
| **v18 (soup v8 + v17)** | **66,60** |

Đọc: +0,60 (v17 so với v8) và +0,46 (v18 so với v17) đều nhỏ hơn nhiễu ±1,4, nên ba bản hòa nhau. Giữ soup vì không tệ hơn bản cha mẹ nào và vì v8, v17 ra lệnh khác nhau ở 235/634 mẫu public (37%; chỉ khoảng 5% do vLLM không tất định), tập trung ở mẫu gọi tool mới: 50% khác nhau so với 20% ở app quen. Soup khác v17 ở 160/634 mẫu và khác v8 ở 166/634. Cái giá khi nộp Docker: `training_code` phải tái hiện hai lần huấn luyện (khoảng 4 giờ mỗi lần trên một H100) cộng phép trộn. Chưa có dev của bản nào trong số này (v8, v17 học cả dev); chưa thử tỉ lệ trộn khác (thử nhiều tỉ lệ rồi chọn cao nhất là chọn theo nhiễu).

**v17 trên public, theo nhóm mẫu** (số liệu tổng hợp, không nhãn; 634 mẫu):

| Nhóm | Mẫu | Trống | Có hỏi lại | Lời gọi khác v8 |
|---|---|---|---|---|
| Chỉ app có trong train | 224 | 18 | 37 | 20% |
| Gọi tool mới (34 tool, 481 lời gọi) | 271 | 0 | 24 | **50%** |
| Cài app mới nhưng không gọi tool mới | 139 | 27 | 30 | 39% |

Cả 45 bài trống đều là câu "Mình không làm được yêu cầu này"; 27 bài ở nhóm cài app mới mà không gọi tool mới (19% nhóm này, so với 8% ở app quen). Không có lời gọi bị từ chối do sai schema, không bị cắt; 2 bài kẹt. Nghĩa là phần mất điểm còn lại không phải lỗi định dạng mà là quyết định (làm hay hỏi, tool nào, tham số nào), đặc biệt ở tool chưa có ví dụ BM25 cùng app.

**Lỗi có nhãn của bản gần nhất không FULL** (v14, cùng công thức v6, dev và unseen_apps chưa học; điểm mất trên 100 mẫu):

| Kiểu lỗi | `unseen_apps` (73,1) | dev, ASR (75,5) |
|---|---|---|
| Hỏi lại sai lúc (nên hỏi mà làm, hoặc hỏi thừa) | **7,0** | 3,7 |
| Ghi sai thời gian / ngày | 3,5 | 3,0 |
| Ghi sai ID / đối tượng | 3,5 | 1,7 |
| Ghi lệch văn bản tự do | 3,3 | 3,0 |
| Lệnh đọc thừa, thiếu hoặc sai tham số | 3,9 | 3,4 |
| Thiếu, thừa hoặc nhầm lệnh ghi | 4,2 | 3,1 |

Trên `unseen_apps` 80,6% bài đúng trạng thái cuối nhưng điểm 73: phần chênh nằm ở lệnh đọc và văn bản tự do không khớp. Tham số tùy chọn của lệnh đọc (`find_bikes.near`, `library.search.query`, `list_events.date_from`) sai theo cả hai hướng nên không sửa bằng một luật. Tên riêng bị ASR làm hỏng vẫn còn ("Cô giáo Mai" thành "Cô giáo Mưa").

**v17 trên chính các mẫu train** (1.545 mẫu, đã học cả hai bản; `training/train_eval.sh` với `ALL=1`): sai 89 mẫu khi đọc chữ chuẩn và 195 khi đọc transcript ASR k-fold (207 bài sai ở ít nhất một lần chạy). Đây là thứ mô hình không học được dù đã thấy đáp án: nhãn không nhất quán, quy ước dữ liệu không dạy, phép tính giờ và đơn vị (ví dụ ba mẫu ở bảng lỗi của v8 bên dưới). Trang HTML liệt kê từng ca nằm ở `outputs/train_eval_v17_full_aug_all/errors.html` (chứa dữ liệu cuộc thi, giữ cục bộ).

**Đã thử từ 11/11 và bỏ** (public, cùng ASR hoặc so với bản đối chiếu): prompt JSON 60,32 (v6 63,85); dữ liệu app tự bịa `invent_data.sh` 61,95 (v6 63,85; dev và `unseen_apps` tăng +1,5 đến +2,3 trong khoảng tin cậy chứa 0, public ngược hướng; bản FULL chưa huấn luyện vì card thiếu bộ nhớ); n-best ASR bằng beam không lợi; vote nhiều quỹ đạo 0 (đáp án đúng thường nằm ở thiểu số).

**Hướng còn lại, xếp theo chi phí trên lợi ích** (căn cứ bài báo đã đọc 12/11; chưa cái nào thử):
1. Dựng Docker (rủi ro lớn nhất còn lại).
2. ASR vẫn là đòn bẩy duy nhất đã chứng minh; cần dev của `G1F2DM1_optuna_tta7` để có phép đo có nhãn.
3. Demo tool mới lúc suy luận (Play2Prompt, ACL 2025 Findings): gọi thử từng tool không có ví dụ BM25 trên bản sao môi trường, dùng 1–2 lệnh chạy được làm ví dụ, cache theo app. Bài báo ghi +3,7 đến +4,9 cho mô hình 8B chỉ riêng phần demo, nhưng trên benchmark tool tiếng Anh; với mô hình đã SFT mong đợi thực tế khoảng 0 đến +2. Cần hỏi BTC xem có hợp lệ không, và chỉ đo được trên 144 mẫu `unseen_apps` (CI khoảng ±5) bằng mô hình không FULL.
4. Sửa tên theo ngữ âm từ kết quả tool: lợi ích nhỏ (kích hoạt ở 3/300 mẫu dev).
Không nên: quét rank / lr / epoch (4–6 giờ mỗi lần, chỉ đo được ở public nhiễu ±1,4), trộn corpus function-calling công khai (tiếng Anh, khác định dạng; app tự bịa đã ngược), bật thinking hoặc tự phản tư (mô hình nhỏ thường không lợi).

## Bản tốt nhất (11/11): public 65,54

Cấu hình: Qwen3.5-4B + LoRA `v8_full_synth12` (hệ số 1,0; công thức và cách dựng lại ở [../training/README.md](../training/README.md)) + transcript ASR `G1F2DM1_optuna_tta7` của bạn cùng đội + guard và luật bằng mã mặc định bật (`src/agent.py`, `scripts/predict.py` không cần cờ). `src/` phát lại đầu ra thô của hai lần chạy đã ghi (65,54 và 64,38) cho kết quả **trùng 634/634 mẫu public**: văn bản chat của từng bước, danh sách lời gọi và `state_hash`. Kiểm tra cần dữ liệu cuộc thi nên không phải unit test; unit test (`tests/`, 78 test) phủ từng guard.

**Thang điểm của v8** (mỗi bậc là điểm trên tập khác): 93,1 trên chính 1.245 mẫu train đã học (transcript chuẩn; bản FULL học thuộc) → 80,4 dev, transcript chuẩn (v6, dev chưa nằm trong dữ liệu học) → 73,2 dev, ASR của bạn (ASR làm mất khoảng 7 điểm) → 71,6 `unseen_apps`, transcript chuẩn (đứng yên từ v1: 71,56) → khoảng 64–65 public. Chỗ rơi lớn nhất là app model chưa từng thấy và âm thanh thật, không phải chỗ học thuộc.

**Public theo từng bước** (634 mẫu, nhiễu ±1,4; chênh dưới khoảng 1,5 là hòa):

| Bước | Public |
|---|---|
| Model gốc, ví dụ BM25 | 41,09 |
| LoRA trên transcript chuẩn, hệ số 0,75 | 54,63 |
| LoRA trên transcript ASR k-fold có lỗi (WER 11,2%), 25% giữ chữ chuẩn | 58,98 (A: 59,71) |
| + học cả 1.545 mẫu (FULL) | 60,69 |
| + 2.524 mẫu tổng hợp (Gemma 4 31B viết, hai lời giải cùng trạng thái mới giữ) | 61,83 |
| + ASR `D_specaug_e8_tta` của bạn | 63,51 |
| + timeguard và moneyguard | 63,85 |
| v8: vòng 2 tổng hợp (5.988 mẫu), FULL | 64,33 |
| + `--recheck-new --opt-keep-said` | 64,38 |
| + ASR `G1F2DM1_optuna_tta7` | **65,54** |

Hai ASR của bạn khác nhau ở 786 trong 1.933 clip; 174 trong 634 mẫu đổi lời gọi (khoảng 30 mẫu đổi chỉ do vLLM không tất định). +1,16 chưa tách khỏi nhiễu, nhưng cùng hướng với WER dev của `F2DM1_tta7` (7,77% so với 8,31%). Bản `G1F2DM1` chưa có dev riêng, và cỡ model, thời gian TTA, trọng số, code huấn luyện ASR phải xác nhận trước khi chốt cho Docker.

**Các luật mới và số đo của chúng**

| Luật | Làm gì | Đo |
|---|---|---|
| `timeguard` (`src/timeguard.py`) | Câu nêu đúng một giờ ("mười giờ tối", "45 phút nữa") mà lời gọi ghi giờ khác: sửa giờ (và giờ kết thúc của sự kiện) trước khi chạy; "mai" một mình thì chọn ngày mai; không đụng khi có từ làm giờ thành mốc tham chiếu (trước, sau, sớm, muộn...) | phát lại v6 trên dev ASR cùng moneyguard: +2,14 [+0,36; +4,06]; chạy đáp án chuẩn của cả 1.545 mẫu train: 0 lời gọi bị đổi; trên public chỉ chạm 1 mẫu |
| `moneyguard` (`src/moneyguard.py`) | 64 mẫu train (4%) có mẫu câu "không đủ thì lấy tiết kiệm / ngân hàng": tài khoản trả tiền theo số dư model đã đọc | 0 đáp án chuẩn bị đổi; trên public chạm 2 mẫu |
| `--recheck-new` | một nhắc lại ("đọc kỹ danh sách tool, có tool nào làm được thì gọi") khi câu trả lời đầu không gọi tool và có app cài sẵn mà kho ví dụ không có lời gọi nào | có thể chạm 410/634 mẫu public, thực tế 27 lần; cùng cờ dưới: 64,33 → 64,38 |
| `--opt-keep-said` | bộ lọc tham số tùy chọn giữ giá trị người dùng nói nguyên văn (`smart_home.get_status.room` chỉ có ở 7% đáp án nhưng luôn có khi câu nêu phòng) | phát lại v6 dev: 73,19 → 73,53; số đáp án chuẩn bị bộ lọc làm hỏng trên 1.545 mẫu: 61 → 46 |

**Lỗi còn lại của v8 trên chính các mẫu train** (1.245 mẫu, transcript chuẩn, 93,13; 123 mẫu sai: 59 đúng một phần, 64 điểm 0; tất cả do LLM vì không có ASR):

| Kiểu lỗi | Mẫu | Điểm mất |
|---|---|---|
| Lệnh đọc sai tham số (thường ngày) | 30 | 1,31 |
| Ghi sai số / số tiền | 10 | 0,80 |
| Ghi lệch văn bản tự do (nội dung, tiêu đề, địa điểm) | 22 | 0,78 |
| Hỏi lại thừa | 8 | 0,59 |
| Thiếu lệnh ghi | 7 | 0,56 |
| Ghi sai tham số khác / thời gian / ID | 7 / 6 / 5 | 0,48 / 0,48 / 0,40 |
| Đáng lẽ hỏi lại, lại tự làm | 5 | 0,40 |

Ba ví dụ từ tập train (phép tính sau câu tự sửa, model sai dù đã học mẫu này):
- `train_1039`: "một cây số nghìn rưỡi bước, đặt mục tiêu cho chị nhé", đi lẫn về: đáp án `steps: 10800`, model `14400`.
- `train_1056`: nồi cơm "đúng giờ" khi đèn có hẹn: đáp án `delay_minutes: 245`, model `450`.
- `train_1096`: "bốn giờ, à không, bốn rưỡi đến giờ" lúc 17:05: đáp án `minutes: 35`, model `30`.

Cả ba là số học trên giờ và đơn vị sau khi người nói đổi ý, đúng nhóm mà `timeguard` chỉ phủ được một phần (nó chỉ sửa một giờ đồng hồ rõ ràng, không sửa độ dài hay đổi đơn vị). Đây là chỗ còn lại lớn nhất của phía LLM; thêm dữ liệu hỏi lại hay đổi prompt không giúp (v12 thêm dữ liệu agent: hỏi lại tăng 14,0 → 15,5%, điểm giảm).

**Đã thử và không giúp** (public, cùng ASR D_specaug_e8_tta, so với v8 64,33 hoặc v6 63,85): nhiễu ASR trên chữ tổng hợp 64,08; nhãn thầy Qwen3.5-27B 63,73; thêm 2.000 mẫu agent v2 của bạn 63,01 (hỏi lại tăng); thêm 630 mẫu augmentation của bạn 66,14 với ASR `G1F2DM1` (v8 65,54: +0,60, hòa; đã vào v17 và soup v18, xem mục 12/11); ASR n-best trong prompt (dev không lợi); gợi ý tên gần âm từ kết quả tool (kích hoạt 3/300 mẫu); **prompt JSON 60,32** (−3,5 so với v6; dev ASR 72,81 so với 73,19; unseen_apps 75,25 so với 71,61 là nhiễu của 144 mẫu, và khoảng cách dev–public rộng ra 9,3 → 12,5). Bài học: `unseen_apps` không dự đoán được public; chỉ coi một thay đổi là thật khi public lệch quá khoảng 1,5.

**Chưa làm hoặc chưa đo:** Docker offline và độ trễ từng mẫu trên GPU giống A30 (tuần cuối); app tự bịa (dữ liệu tổng hợp trên app chưa có trong train, nhắm vào `unseen_apps` đứng yên ở 71,6): viết xong, chưa chạy; trọng số, mã TTA và mã huấn luyện của ASR bạn.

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
| + quy tắc bằng mã (`src/rules.py`, không gợi ý giờ dời) | Qwen3.5-4B | **51,75–52,03** | 64,4% | +0,54 đến +0,82, 0 mẫu xấu hơn; số cuối chờ chạy lại 5 mẫu (xem mục "Quy tắc bằng mã") |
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
| v5 (30/10): v4 + quy tắc bằng mã (`src/rules.py`), 81 mẫu khác v4 | **40.89** | +0,53 so với v4, nộp 30/10 08:22; khớp mức tăng trên bench (+0,5 đến +0,8); 5 bench + 6 public mẫu còn dùng kết quả có gợi ý giờ dời (chờ chạy lại) |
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

## Tool mới có đắt không? (đo trên `unseen_apps`, 29/10)

144 mẫu `unseen_apps` (5 app: door_lock, medication, bike_rental, library, podcast_radio; 15 tool, 233 call đáp án), transcript chuẩn, cấu hình v4. Hai kho ví dụ và thống kê bộ lọc:

- **A, tool mới:** bỏ 144 mẫu này và 51 mẫu khác chỉ dùng 5 app đó trong history (kiểm tra: 0 mẫu trong kho chạm 5 app, 0 ví dụ lấy ra chạm 5 app, bộ lọc không có thống kê cho tool nào), giống 34 tool mới trên public.
- **B, tool đã thấy:** mọi mẫu train khác, trừ chính mẫu đang chạy (bộ lọc tính cả call của chính mẫu: lệch rất nhỏ).

| | Điểm | Hash đúng |
|---|---|---|
| B, tool đã thấy | 59.67 | 70.1% |
| A, tool mới | 58.84 | 68.1% |
| A − B | **−0,83**, khoảng tin cậy [−5,71, +4,17] | |

- 15 mẫu tốt hơn khi có ví dụ, 12 mẫu tốt hơn khi không, 117 mẫu bằng nhau.
- Mẫu chỉ dùng tool mới (63 mẫu): 75,4 so với 74,4. Mẫu trộn tool mới và cũ (81 mẫu): 47,4 so với 46,7.
- Chọn đúng tên tool mà không cần ví dụ: 226/233 call đáp án (97%) ở A, 225/233 ở B.
- Mẫu có 4 call đáp án trở lên lệch nhiều nhất (42,1 so với 48,6, n = 27); các nhóm còn lại gần như bằng nhau.

**Kết luận:** model đọc schema là chọn đúng tool và tham số, ví dụ cho tool mới không phải nút thắt trên 5 app này. Giới hạn: 5 app đơn giản (khóa, danh sách, đặt chỗ), còn 34 tool public thuộc app khác (công thức nấu ăn, tủ đồ, cổ phiếu, vé sự kiện, dịch...) có thể nhiều tham số văn bản tự do hơn; sai số ±3 điểm với 144 mẫu; đo bằng transcript chuẩn nên không phản ánh ASR. Điểm này cao hơn bench 300 mẫu (51) vì mẫu `unseen_apps` ngắn và rõ hơn.

Phần chênh giữa bench (51) và public (40) chưa giải thích được bằng tool mới. Hai nguồn còn lại: ASR trên âm thanh public (so train, từ ngoài kho từ của train chiếm 2,71% đầu ra ASR public so với 1,23% trên clip train chưa nghe; phần lớn là từ vựng app mới như "bãi", "bột", "salad", nên chưa chứng tỏ ASR hỏng nặng) và độ khó riêng của 34 tool.
Độ nhạy ASR đo trên 64 mẫu **train** mà ASR fine-tune chưa nghe (nhãn là `audio_text` của train, không dùng nhãn public): mỗi điểm WER ≈ 0,66 điểm đầu-cuối (WER 28,7% → 8,6% giúp +13,3). **WER thật trên public chưa biết** vì public không có chữ đúng; áp độ nhạy này cho public là giả định (public có độ khó ASR giống clip train chưa nghe), chưa kiểm chứng được. Tỉ lệ từ ngoài kho từ chỉ là chỉ báo về từ vựng lạ, không phải WER.

## Quy tắc bằng mã (`src/rules.py`, cờ `--rules`, mặc định bật; 30/10)

| Quy tắc | Căn cứ | Tác động trên bench |
|---|---|---|
| `contacts.search` bỏ query khi yêu cầu là soạn email | đáp án làm vậy ở 9/9 mẫu train có `email.create_draft` | 4 mẫu tốt hơn, 0 xấu hơn (+0,42) |
| `calendar.list_events` bỏ `date_from`/`date_to` nếu câu không nêu ngày | đáp án truyền ở 17% số call | 6 mẫu tốt hơn, 0 xấu hơn (+0,35) |
| Sau một lần `contacts.search` rỗng, lần sau bỏ query (liệt kê cả danh bạ); cắt "đồng nghiệp", "bên", "ở", "của" khỏi query | simulator khớp chuỗi con trong *một* trường, nên "Minh đồng nghiệp" không bao giờ khớp; không query đáp án nào bị cắt | 1 mẫu đổi điểm |
| Gợi ý riêng theo tool khi tra cứu rỗng (cổ phiếu: gọi `get_portfolio`; sự kiện: bỏ query; địa điểm: sửa tên một lần; từ khóa: một danh từ) | `required` và mô tả của từng tool trong catalog | cùng nhóm trên |
| Chặn tool sau 2 lần trả rỗng (`blocked` trong kết quả) | public có tới 4 lần đoán liên tiếp | chưa gặp trên bench |

**Gợi ý giờ dời** ("sớm bốn mươi lăm phút" = 45 phút EARLIER, cờ `--offset-hints`) **không có lợi và tắt mặc định:** 17 mẫu bench có gợi ý, 2 mẫu xấu đi (một mẫu bị cộng hai lần ba tiếng, 1,00 → 0,00; một mẫu đổi `pickup` do nhiễu prompt), các mẫu tốt hơn trùng với quy tắc `list_events`.

**Bench 300 mẫu (51,21 trước đó): 51,75 đến 52,03** (+0,54 đến +0,82, khoảng tin cậy [+0,15, +1,04] đến [+0,34, +1,38]; 7 đến 11 mẫu tốt hơn, **0 mẫu xấu hơn**). Hai cận là hai cách điền 5 mẫu bench có cụm giờ dời mà quy tắc khác cũng tác động (kết quả không-gợi-ý chưa chạy được vì hết hạn mức GPU Kaggle tuần; kernel `lifemate-rules-v5b`, 5 mẫu bench + 6 mẫu public, chờ chạy khi hạn mức đặt lại).

**Cách chạy một phần:** greedy cho kết quả xác định, nên phát lại đầu ra thô của lần chạy cũ qua code mới (`lifemate.py affected`) để tìm mẫu mà quy tắc thật sự đổi (bench 34/300, public 103/634); các mẫu còn lại tái tạo đúng từng call (0 lệch) và giữ kết quả cũ. 40 mẫu đối chứng không bị tác động (16 bench, 24 public) chạy lại thật trên Kaggle cho kết quả giống hệt từng bit, kể cả đầu ra thô.

**Public (bản v5, 634 mẫu, 81 mẫu khác v4; chưa có điểm):**

| | v4 | v5 |
|---|---|---|
| Lời gọi tra cứu rỗng | 198 (0,31 mỗi mẫu) | **133 (0,21)** |
| `contacts.search` rỗng | 36/142 | 24/126 |
| Mẫu dừng vì kẹt | 27 | 17 |
| `ask_missing_info` | 31 | 47 |
| Tổng call | 1.781 | 1.743 |
| Call bị chặn (tool đã rỗng hai lần) | 0 | 34 |

Số mẫu có ít nhất một tra cứu rỗng gần như không đổi (103 → 100): lần tìm rỗng đầu tiên vẫn xảy ra, quy tắc chỉ cắt các lần đoán lặp. Nguyên nhân gốc (tên riêng nghe sai) chưa được giải quyết.

## Chẩn đoán lại với v4 (29/10)

**Bench 300 mẫu, transcript chuẩn, 51,21 (mất 146,4 trên 300 điểm):**

| Nhóm | Mẫu | % điểm mất | Dạng lỗi chính |
|---|---|---|---|
| Đúng tool ghi, sai tham số | 28 | 19% | giờ suy ra ("đón trước nửa tiếng", `reminders.create.time` 5, `calendar.create_event.end` 4, `tasks.add.due` 3), ID chọn sai (`bike_id`) |
| Đáp án hỏi lại, model làm luôn | 28 | 19% | tự bịa số tiền, chọn bừa một người trong danh bạ |
| Thừa call ghi | 24 | 16% | ngoại lệ "trừ", "riêng": làm cả phần bị loại |
| Đúng trạng thái nhưng không call nào khớp (M = 0 nên 0 điểm) | 19 | 13% | một tham số lệch: bỏ `location`, 300 đô thành 300000, chọn sai email, thừa `time`, `contacts.search` có query |
| Thiếu call ghi | 12 | 8% | điều kiện nhiều bước "nếu vàng trên X thì nhắc, không thì chuyển": dừng sau bước đọc |
| Đúng trạng thái, lệch call đọc hoặc ghi nhẹ | 49 | 12% | |
| Sai tool ghi | 7 | 5% | |
| Đáp án rỗng nhưng model vẫn làm | 7 | 5% | |

Mẫu có đáp án hỏi lại (43) đạt 24,3 so với 55,7 của mẫu còn lại. Mẫu điều kiện (16) đạt 52,5, ngang trung bình. 30 mẫu có cụm dời giờ ("trước", "muộn", "nửa tiếng"...) đạt 44,0 so với 52,0 và mất 16,8 điểm (11% tổng mất). Tham số thừa còn sót: `calendar.list_events.date_from/date_to` (6 lần), `contacts.search.query` (7), `food_delivery.order_history.limit` (4). Quy ước đáp án chưa được mã hoá: trong 9 trên 9 mẫu train có `email.create_draft`, `contacts.search` gọi không kèm query.

**Public v4 (40,36), dò không dùng nhãn bằng cách phát lại các call đã nộp qua `ToolEnv` (`baseline/public_probe.py`):**

| | Bench (chuẩn) | 64 mẫu sạch qua ASR | Public |
|---|---|---|---|
| Lời gọi tra cứu rỗng mỗi mẫu | 0,09 | 0,09 | **0,31** |
| Mẫu có ít nhất một tra cứu rỗng | 8,0% | 7,8% | **16,2%** |
| `contacts.search` rỗng | 4/60 | | 36/142 (25%) |

- Rỗng ở tool cũ 3,5% → 7,0% số call, ở tool mới 18,9% (117/620; nhiều nhất `public_transit.next_departures`, `grocery.search`, `train_bus_tickets.search`, `event_tickets.search`, `stocks.get_quote`).
- Nguyên nhân quan sát được: tên riêng nghe sai ("Sử Dũng", "Phincompác", "Mê Chì", "thếp đại Hưng", "hộ sách") rồi model đoán (mã cổ phiếu HDX, HST, VHM; 4 chuyến bay SGN/HAN/Đà Nẵng); model tự thêm họ hoặc vai trò vào query ("Lê Minh", "Bác Mai", "Minh đồng nghiệp") rồi thử lại tên ngắn. Mỗi call rỗng đã chạy đều tính vào U.
- ID bịa chỉ 7 trên 632 (1,1%), không có call nào bị tool trả lỗi: không phải nút thắt.
- ASR public không có dấu hiệu hỏng: 0 transcript rỗng, 0 vòng lặp, độ dài giống train (trung vị 23 so với 22 từ). WER thật vẫn chưa biết.
- 289 trên 634 mẫu (46%) dùng tool mới; 11 mẫu chạm 8 bước, 27 dừng vì kẹt, `ask` 4,9% so với 14% ở train.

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

1. **Ví dụ cho 34 tool mới** (45% mẫu public): **hạ ưu tiên.** Đã kiểm chứng bằng cách giả vờ 5 app train là chưa thấy: không có ví dụ chỉ mất 0,83 điểm (xem mục trên). Chỉ cân nhắc lại nếu có bằng chứng 34 tool public khó hơn, vì sinh dữ liệu từ catalog public còn nằm vùng xám cần hỏi BTC.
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
- 53 test pytest qua (25 cũ + test mới cho ngày, bộ lọc, guard, prompt); 11/11: 78 test (thêm timeguard, moneyguard, recheck, opt-keep-said), và phát lại 634 mẫu public của hai lần chạy tốt nhất cho kết quả trùng 100% (xem mục đầu).

## Khác biệt giữa pipeline này và pipeline Kaggle (cần biết khi so điểm)

| | Repo này (`src/`) | Pipeline Kaggle |
|---|---|---|
| Truy hồi ví dụ | `ExampleBank`: BM25 một từ, thêm trọng số 0,5 cho lượt user trước | từ và cặp từ, bỏ dấu, không dùng lượt trước (đo ngoại tuyến nhỉnh hơn nhẹ, trong sai số) |
| Engine | vLLM + prefix caching (nhanh) | HF transformers batch 1, ~30 giây/mẫu trên T4 |
| Số bước tối đa | 8 (đổi từ 10) | 8 |
| ASR | `scripts/transcribe.py` | `--language vi`, tối đa 200 token |
| Call trùng | chặn mọi call giống hệt (`--no-block-repeats` để về luật cũ) | như trái |
| `ask_missing_info` | không kết thúc mẫu (`--ask-ends-run` để về luật cũ) | như trái |
