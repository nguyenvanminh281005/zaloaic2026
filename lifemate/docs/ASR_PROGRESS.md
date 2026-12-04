# ASR fine-tune: tiến độ & cách chạy (LifeMate, Zalo AI 2026)

File tóm tắt để mở phiên mới chỉ cần @ file này. Report chi tiết (biểu đồ, CI): `outputs/asr_report/asr_runs.html` (cũng ở `gdrive:zaloai_asr/asr_runs.html`). Cập nhật: 12/11/2026.

## Trạng thái hiện tại

- **Bản tốt nhất:** soup `G1F2DM1_optuna` (trọng số G1 0,403 · F2 0,218 · D 0,078 · M1 0,301) + TTA 7 tốc độ → **dev WER chuẩn hoá 6,19%** (thô 6,93%). Không TTA: 6,35%.
- Dùng transcript này (12/11), điểm nộp lên **65,54** (trước đó public tốt nhất 54,63 với ASR cũ) → ASR vẫn ảnh hưởng mạnh tới điểm.
- **Đang chạy (12/11):**
  - Colab v6: G3 (0,50) và G4 (1,00) đã xong 12/11, không hơn G1 (xem bảng).
  - Bạn trong nhóm đang chạy tiếp Optuna dò trọng số soup.
  - 5060 Ti (bắt đầu 12/11 01:20): `outputs/asr_all/run_all.sh` train lại G1_all → F2_all → D_all → M1_all trên train+dev (5.036 clip, `--eval-ids none`), model ở `models/asr_all/`, log `outputs/asr_all/*.log` + `run_all.log`. Cuối cùng soup `models/asr_soup/G1F2DM1_all` (trọng số Optuna #20) → `outputs/transcripts/public_test__G1F2DM1_all[_tta7].jsonl` và so với transcript public cũ. Chạy lại script thì các model đã xong được bỏ qua. Đổi tỉ lệ smart-home bằng `EXTRA_WEIGHT=0.5 bash ...` (phải xoá `models/asr_all/G1_all` trước).
  - Colab (12/11): `outputs/colab/lifemate_asr_v7_optuna_colab.ipynb` + `lifemate_v7_code.zip` (đã lên Drive) chạy Optuna model đơn bằng `experiments/asr/asr_optuna_single.py --mirror`; sau mỗi trial chép study.db, summary.json, top 3 checkpoint vào `gdrive:zaloai_asr/optuna_single/`; rớt phiên thì Run all là chạy tiếp; cuối notebook tạo dev TTA7 cache cho top 2 trong thư mục trial trên Drive.
  - mmlab: 12/11 cả 3 GPU đã có người dùng nên **chưa chạy** (code đã đẩy sẵn ở `/disk01/lucdq_zaloai/work/lifemate`). Optuna cho model đơn trên train gốc, `experiments/asr/asr_optuna_mmlab.sh` → `experiments/asr/asr_optuna_single.py`. Tune lr (3e-6–3e-5, log), mask-prob (0,02–0,15), noise-prob (0–0,5), speed (không / 3 / 5 tốc độ), freeze-encoder (0/8/16); cố định adamw8bit, SpecAugment, batch 16, 8 epoch, seed 0. D và F2 được nạp sẵn từ log `outputs/asr_exp/{D_specaug_e8,F2_aug}.log`; PercentilePruner 66% từ epoch 3; chỉ giữ trọng số của top 3; kết quả ở `outputs/asr_optuna/summary.json`, `trials/trial_NNN/`. **Kế hoạch dùng kết quả:** không train lại cả soup bằng một bộ param (mất đa dạng, trọng số soup cũ hết đúng, model train+dev không chấm dev được). Lấy checkpoint top 1–2 (đã train trên train) để thử *thêm* làm thành phần thứ 5 hoặc *thay* F2 trong soup, chấm trên dev (không TTA rồi TTA7) và bootstrap so với G1+F2+D+M1. Chỉ khi thắng rõ mới train lại cấu hình đó trên train+dev (~2,5 giờ trên 5060 Ti) rồi soup với G1_all/D_all/M1_all. Optuna nên dừng trước trưa 14/11.
  - 12/11 11:27 M1_all (MWER) lỗi `CUDA error: launch timed out` ở epoch 1 (không có checkpoint giữa epoch). Bản tạm `outputs/asr_all/run_quick.sh`: soup `models/asr_soup/G1F2D_all_M1old` (G1_all, F2_all, D_all + M1 cũ, trọng số #20) → `outputs/transcripts/public_test__G1F2D_all_M1old[_tta7].jsonl` (đã lên Drive `asr_outputs/`). So với transcript đã nộp: 28,6% clip khác, WER giữa hai bản 3,32% (để so: hai soup tốt khác nhau trên dev chỉ lệch 1,83%); xem mẫu thấy sửa được nhiều lỗi (tiếng, vặn, giỏ, bản) nhưng cũng có lỗi mới (chuyển→chế độ, tên riêng). Không chấm được trên dev vì dev đã nằm trong train. M1_all đang chạy lại (log `outputs/asr_all/run_quick_then_all.log`).
  - `outputs/asr_all/poll_colab.sh`: kiểm tra Drive mỗi 10 phút cho run Colab mới (sửa danh sách run trong script).
- Hạn nộp: 16/11/2026 23:59.

## Ràng buộc liên quan ASR

- Tổng tham số < 6B. LLM Qwen3.5-4B = 4,66B (tính cả vision) + PhoWhisper-medium 0,77B = 5,43B → **không đủ chỗ cho PhoWhisper-large** (1,55B). Soup không thêm tham số; vote nhiều model ASR cùng lúc thì có.
- ≤ 30 s/mẫu trên A30, offline, greedy. Trên 5060 Ti: không TTA 0,09 s/clip, TTA 7 tốc độ 0,65 s/clip.
- TTS/LLM ngoài chỉ được dùng sinh dữ liệu lúc phát triển. Không gán nhãn public/private test.

## Dữ liệu

- LifeMate train: `../data/lifemate/train` (đi từ `lifemate/`). Mỗi mẫu = lượt cuối + các lượt user trong `history` (mỗi lượt có `audio`, `audio_text`).
- Split: `train_fit` 1.101 + `unseen_apps` 144 mẫu = **4.094 clip** để train; `dev` 300 mẫu = **942 clip** để đo (chưa từng train).
- Dữ liệu ngoài (`../data/extra/`, Drive `extra/`), manifest jsonl `{audio, text}` đã chỉnh văn phong LifeMate bằng `experiments/asr/prepare_extra_asr.py`:
  - `drive_set/` smart-home: 17.317 clip, 20,9 giờ, người thật → **có ích** (qua soup).
  - `fosd/` FPT Open Speech: 25.896 clip, 30 giờ, CC BY 4.0 → **không có ích**.

## Các công thức đã chạy

Base: `vinai/PhoWhisper-medium`, `experiments/asr/finetune_asr.py`, batch 16, lr 1e-5, `--optim adamw8bit`. WER = WER chuẩn hoá trên dev (số → chữ, ngàn/nghìn, vị trí dấu).

| Run | Cờ thêm | Dev | Ghi chú |
|---|---|---|---|
| A_base_e3 | (3 epoch) | | mốc |
| B / C | `--spec-augment`, 3 / 5 epoch | | |
| **D_specaug_e8** | `--spec-augment --epochs 8` | 7,40 | công thức gốc; seed 1 = 7,49 |
| E2 / E5 | D + `--sgd-from-epoch 5/7` | kém D 0,33 | SGD không giúp khi đã có SpecAugment |
| S1_swats | F2 + `--swats` (SWATS, Keskar & Socher 2017; 13/11) | 7,71 | tự chuyển Adam→SGD ở bước 907 (đầu epoch 4), lr SGD 3,2e-2; dev nhảy 8,06→8,95→9,75 rồi hồi về 7,78. Bootstrap so F2: +0,46, CI [+0,09; +0,84] → **kém rõ**. Chậm ~2,5× (đo γ mỗi bước). S2 (ép chuyển epoch 5) bị huỷ |
| F1 | D + `--error-weight 1.5` | 7,55 | weight token không giúp |
| **F2_aug** | D + `--speed-perturb 0.9 1.0 1.1 --noise-prob 0.3 --noise-snr 10 30` | 7,25 | seed 1 = 7,51 (dao động seed ~0,25) |
| F3 | F2 + weight token | 7,17 | ngang F2 |
| F4 | nhiễu mạnh: 7 tốc độ, 50% clip, SNR 5–30, mask 0,08 | 7,19 | |
| **M1** | MWER trên D (`experiments/asr_branch_b/train_mwer.py`, N-best 4, lr 1e-6, CE 0,1, 2 epoch) | 7,29 | chỉ có ích khi soup; M4 (input có nhiễu), M5 (trên F2) kém hơn |
| K0–K4 | F2, 5-fold (`--folds 5 --fold k`) | 7,58–8,01 | soup K5 = 6,99 |
| **G1_smarthome** | F2 + `--extra drive_set/manifest.jsonl --extra-weight 0.25` | 7,25 | đơn lẻ = F2, nhưng soup tốt hơn hẳn |
| G2 | F2 + smart-home + FOSD, weight 0,12 | 7,44 | không có ích |
| G3_smarthome_w05 | như G1, weight 0,50 | 7,36 | không hơn G1 (+0,11, CI [−0,30; +0,51]); soup G3+D+M1 6,61 so với G1+D+M1 6,46 → giữ 0,25. Model: `models/asr_exp/G3_smarthome_w05`, soup `models/asr_soup/G3DM1` |
| G4_smarthome_w10 | như G1, weight 1,00 | 7,31 | TTA 7 chỉ 7,18; soup G4+D+M1 6,57 (+0,12 so với G1+D+M1). Gộp G1+G3+G4 vào soup cũng không lợi (6,54 / 6,37) → **smart-home giữ 0,25** |

`--extra-weight` là tỉ lệ clip ngoài rút ngẫu nhiên mỗi epoch; 100% clip LifeMate vẫn được thấy mỗi epoch.

### Soup (lấy trung bình trọng số, `experiments/asr/asr_soup.py --models ... [--weights ...]`)

| Soup | Không TTA | TTA 7 |
|---|---|---|
| F2+D+M1 | 6,82 | 6,58 |
| K5b+F2+D+M1 (4 nhánh đều) | 6,76 | 6,54 |
| G1+D+M1 (đều) | 6,46 | 6,35 |
| G1+F2+D+M1 (đều) | 6,61 | |
| **G1+F2+D+M1 Optuna** (`experiments/asr/asr_optuna_soup.py`) | **6,35** (CV 2-fold 6,46) | **6,19** |

### TTA (`scripts/asr/tta.py cache|tune`, `transcribe.py --tta`)

Decode ở nhiều tốc độ, giữ câu giống các câu còn lại nhất. 7 tốc độ = 1,0 0,85 0,9 0,95 1,05 1,1 1,15; giúp khoảng 0,15–0,25 trên soup. Optuna trọng số từng tốc độ và ROVER không hơn vote đều. Trần (chọn đúng câu tốt nhất cho từng clip) 4,58%.

## Bài học

- Soup là bước có lợi nhất; nhánh càng khác nhau (dữ liệu ngoài, K-fold) thì soup càng lợi.
- Dao động do seed (~0,25) lớn hơn tác dụng của nhiều thay đổi nhỏ → luôn đọc CI bootstrap (`experiments/asr/asr_bootstrap.py --base ... --other ...`).
- Không có ích: SGD cuối (cả LR tự ước lượng kiểu SWATS: một LR toàn cục từ phép chiếu bước Adam quá lớn cho transformer), weight token, MWER thêm trên model đã tốt (lỗi kỳ vọng/câu ~0,01), FOSD, Optuna trọng số TTA.
- Lỗi còn lại trên dev (phân tích 12/11): chủ yếu là từ đệm/khẩu ngữ (`dùm/giùm`, `nha/nhé/nghe`, `hông/không`, `tui/tôi`, `em/anh`), ít ảnh hưởng tool call. Chỉ ~22% từ sai có trong context/câu trả lời trước của assistant → đưa ngữ cảnh vào prompt Whisper ít lợi.
- Public có 34 tool thuộc app mới (nấu ăn, tủ đồ, cổ phiếu, vé, dịch...): từ ngoài kho từ 2,71% (so 1,23% trên clip train chưa nghe) → dev đánh giá thấp phần lỗi ASR trên public.

## Ý tưởng tiếp theo

1. **Model nộp cuối train trên train+dev**: thêm 942 clip (+23%). K-fold cho thấy 80% → 100% dữ liệu giúp ~0,5. Train lại các nhánh soup với `--ids splits/train_fit.txt splits/unseen_apps.txt splits/dev.txt --eval-ids none`, soup theo trọng số Optuna đã dò. Không còn dev để đo → so transcript public với bản cũ (tỉ lệ câu khác nhau, vòng lặp, câu rỗng).
2. **TTS cho từ vựng app mới của public**: LLM viết câu lệnh theo catalog tool public (được đọc catalog, cấm đọc `*_environment/`) → TTS tiếng Việt clone giọng từ train → `--extra`. Kiểm chứng trước bằng `unseen_apps`: sinh TTS cho 5 app đó, train không có clip thật của chúng, đo WER trên audio thật `unseen_apps`.
3. Thêm nhánh đa dạng cho soup (G1 seed khác, G3/G4) nếu Colab cho kết quả tốt.

## Vị trí file

**Local** (`lifemate/`):
- Model: `models/asr_exp/<run>/`, soup `models/asr_soup/<tên>/` (tốt nhất `G1F2DM1_optuna`, `G1DM1`), K-fold `models/asr_kfold/`, MWER `outputs/asr_mwer/M1_D_mwer_n4/checkpoint-mwer-002/` (= Drive `models/M1_D_mwer_n4_ep2`).
- Log: `outputs/asr_exp/*.log` (+ `run.sh`), `outputs/asr_kfold/`, `outputs/asr_mwer/run_*.sh|log`.
- Cache TTA dev & kết quả Optuna: `outputs/asr_tta/`.
- Transcript: `outputs/transcripts/<split>__<model>[_tta7].jsonl`. Tốt nhất: `public_test__G1F2DM1_optuna_tta7.jsonl`, `dev__G1F2DM1_optuna_tta7.jsonl`.
- Colab: `outputs/colab/*.ipynb`, kết quả v6 kéo về `outputs/colab/v6_results/`.
- Python: `/mnt/data/Application/miniconda3/envs/aime/bin/python`, chạy với `PYTHONPATH=. PYTHONUTF8=1`.

**Google Drive** (rclone remote `gdrive:`, thư mục `gdrive:zaloai_asr/`; bọc lệnh list bằng `timeout 60`):
- Gốc: notebook Colab, `lifemate_asr.zip` (dữ liệu), `lifemate_v6_code.zip` (code mới nhất), `public_test.zip`, `asr_runs.html`.
- `extra/`: `smarthome.zip`, `fosd.zip`, `*_manifest.jsonl`.
- `models/`: `D_specaug_e8.zip`, `M1_D_mwer_n4_ep2/`, `G1F2DM1_optuna/`, `G1F2D_all_M1old/` (soup của `public_test__G1F2D_all_M1old_tta7`), `G1F2DM1_all/` (bản đủ 4 nhánh train+dev, soup của `public_test__G1F2DM1_all_tta7`).
- `runs/`: D_seed1, E2, E5, F2_aug, F2_seed1, F3, F4, G1_smarthome, G2_smarthome_fosd, G3_smarthome_w05 (đang chạy), G4.
- `runs_soup/`: transcript dev của các soup, `optuna_soup/`.
- `asr_outputs/`: transcript public/dev/train (`public_test__G1F2DM1_optuna_tta7.jsonl`, ...).
- Cập nhật code cho Colab: zip `lifemate/` (scripts, src, splits, asr_branch_b) → `rclone copy lifemate_vX_code.zip gdrive:zaloai_asr/`.

## Lệnh mẫu

```bash
cd lifemate; PY=/mnt/data/Application/miniconda3/envs/aime/bin/python; export PYTHONPATH=. PYTHONUTF8=1
# train G1 trên 5060 Ti (~43 phút cho F2; G1 khoảng 1,5 giờ)
$PY experiments/asr/finetune_asr.py --optim adamw8bit --spec-augment --epochs 8 --speed-perturb 0.9 1.0 1.1 --noise-prob 0.3 --noise-snr 10 30 \
  --extra ../data/extra/drive_set/manifest.jsonl --extra-weight 0.25 --out models/asr_exp/G1_smarthome
# soup
$PY experiments/asr/asr_soup.py --models models/asr_exp/G1_smarthome models/asr_exp/F2_aug models/asr_exp/D_specaug_e8 outputs/asr_mwer/M1_D_mwer_n4/checkpoint-mwer-002 --weights 0.403 0.218 0.078 0.301 --out models/asr_soup/X
# transcribe (+ TTA 7)
$PY scripts/transcribe.py --split public_test --model models/asr_soup/X --batch-size 32 --tta 0.85 0.9 0.95 1.05 1.1 1.15 --out outputs/transcripts/public_test__X_tta7.jsonl
# so sánh 2 transcript dev (bootstrap ghép cặp)
$PY experiments/asr/asr_bootstrap.py --base outputs/transcripts/dev__A.jsonl --other outputs/transcripts/dev__B.jsonl
```

### 2026-11-12 18:40 status
- M1_all (MWER on train+dev) finished 16:55. Full soup `models/asr_soup/G1F2DM1_all` (weights 0.403/0.218/0.078/0.301).
  Public transcripts `public_test__G1F2DM1_all[_tta7].jsonl` (uploaded to Drive asr_outputs/).
  TTA7 vs submitted best (65.54): 661/1933 clips differ, WER between them 4.04%. Vs interim G1F2D_all_M1old: 20.6% differ, 2.17%.
  No labels, so only a submission can tell; dev is in training for all *_all models.
- Colab Optuna (trials 2-18): trial 17 = 7.02 dev WER (lr 1.33e-5, mask 0.046, noise 0.49, speed 3, freeze 0), still falling at epoch 8.
  Beats F2 (7.23) by 0.21, inside seed noise (~0.25). Next best: trial 10 7.33 (lr 2.1e-5, noise 0.04). freeze 16 and lr >= 2.5e-5 are bad.
- Optuna stopped (19 new trials: 4 complete, 13 pruned). Top: T17 7.02, F2 7.23, T10 7.33, D 7.39, T3 7.44. Trials 10/17 (+dev TTA caches) in `outputs/asr_optuna/`.
- Soup test (`outputs/asr_optuna/run_soup5.sh`, log `run_soup5.log`): 5-way G1+F2+D+M1+T17, 30 weight trials on dev.
  Best = old 4-way weights with T17=0 (6.34%). F2->T17 6.48, +T17 0.218 6.50, equal5 6.61; CV 6.51.
  **T17 does not help the soup** (better single model, but too close to F2/D). Not retrained on train+dev. Submission stays G1F2DM1(_all).

### 2026-11-13 22:50: speech enhancement BSRNN-Flow (URGENT 2026 baseline, 103M, MIT) trước TTA
- Code: `experiments/asr/enhance_audio.py` (chạy bằng venv `/mnt/data/KHTN2023/Research/third_party/se_venv`, repo + ckpt ở `third_party/`), `asr_tta.py cache --audio-root`. Kết quả: `outputs/asr_enh/` (run.sh, cache, transcript từng tổ hợp). Audio dev enhance (5 bước Euler): `../data/lifemate_enh/flow_n5[_mix50|_mix30]`.
- Chậm: RTF 0,38 (5 bước) / 1,14 (15 bước) trên 5060 Ti. BSRNN thường (không flow) = 43% WER, hỏng.
- Soup G1F2DM1_optuna, dev chuẩn hoá: gốc@1 6,38 · flow@1 **11,71** (bịa âm vị: mai→thứ, ví→ít, xoá đoạn nói) · mix 0,5 enh + 0,5 gốc @1 6,33.
- TTA: gốc 7 tốc độ 6,19 · **4 flow + 3 gốc 9,38** (CI [+2,1; +4,4]) · 4 mix50 + 3 gốc 6,15 · gốc7 + flow@1 6,09 (CI [−0,21; −0,01]) nhưng gốc7 + nhân đôi gốc@1 cũng 6,13 → phần lớn lợi là phá hoà phiếu.
- Theo SNR ước lượng: clip nhiễu nhất (SNR < 25 dB, 282 clip) gốc 7,49 / flow 10,18 / mix50 7,19; clip sạch không lợi. Public có phân bố SNR giống dev.
- Kết luận: enhance làm input chính thì hại; làm phiếu phụ chỉ ±0,1 (ngang nhiễu), thêm ~5 s/mẫu + phụ thuộc espnet trong Docker → **không đưa vào bài nộp**.
- 14/11: transcript public của bản "TTA7 + flow@1" (dev 6,09): `outputs/transcripts/public_test__G1F2DM1_optuna_tta7_flow1.jsonl` (Drive `asr_outputs/`), soup G1F2DM1_optuna, script `outputs/asr_enh/run_public.sh`. Dựng lại TTA7 từ cache trùng 100% bản đã nộp (65,54); bản flow1 khác 123/1933 clip (WER giữa hai bản 0,62%). Thời gian public (634 mẫu, 9.943 s audio, 5060 Ti): enhance 3.863 s (6,1 s/mẫu) + TTA7 1.281 s (2,0 s/mẫu) + flow@1 191 s (0,3 s/mẫu) → **8,4 s/mẫu so với 2,0 s/mẫu** (chậm ~4×).
- 14/11: **TTA hard vote, hoà thì soft vote** (`outputs/asr_tta/softtie.py`): câu hoà điểm vote → chọn câu có log-prob teacher-forced (trung bình 7 tốc độ, chia độ dài) cao nhất dưới chính soup. Dev (G1F2DM1_optuna): 27/942 clip hoà, 6,19 → **6,16** (CI [−0,08; −0,01], 4 tốt hơn / 0 kém hơn; trần 6,11). Public G1F2DM1_all: cache 7 tốc độ `outputs/asr_tta/public_test__G1F2DM1_all.jsonl` (hard dựng lại trùng 100% `_all_tta7`), 71 clip hoà, 39 clip đổi → `outputs/transcripts/public_test__G1F2DM1_all_tta7_softtie.jsonl` (Drive `asr_outputs/`). Chưa đưa vào `transcribe.py`.
  - Public: G1F2DM1_all + softtie **68,38**; bản tốt nhất hiện tại là **G1F2D_all_M1old_tta7 = 68,43** (khác soup nên không tách được tác dụng của softtie; chênh 0,05 < 1 mẫu = 0,158 điểm → ngang nhau).
  - Softtie trên G1F2D_all_M1old (bản 68,43): cache `outputs/asr_tta/public_test__G1F2D_all_M1old.jsonl` → `outputs/transcripts/public_test__G1F2D_all_M1old_tta7_softtie.jsonl` (Drive `asr_outputs/`), chờ điểm public.
  - Train/dev với G1F2D_all_M1old (14/11): `outputs/transcripts/{train,dev}__G1F2D_all_M1old_tta7[_softtie].jsonl` (Drive `asr_outputs/`). Soup đã học các clip này nên gần như thuộc lòng: train WER 0,02%, dev 0,83% (chuẩn hoá 0,65%), 0 clip hoà → bản softtie trùng hệt bản tta7. Không dùng để đo ASR; nếu cần transcript train có lỗi giống public thì dùng `train__G1F2DM1_optuna_tta7` hoặc OOF K-fold.

### 2026-11-14: Gipformer 1.5 68M (RNN-T, 5-fold, gói của bạn trong nhóm)
- Gói ở `../data/gipformer1.5_5fold/` (weights `weights/fold_k/best.pt`, code gốc `asr_gipformer_kfold_full/`, venv `.venv-gipformer` torch 2.8 + k2 + kaldifeat). Inference: `gip_predict.py` (= `predict.py` gốc, greedy, batch 1), `run_all.sh`.
- Transcript (Drive `asr_outputs/gipformer/`): `train__gipformer5_oof`, `dev__gipformer5_oof` (mỗi clip do fold không thấy nó giải mã), `public_test__gipformer_fold{0..4}`. Output chữ thường, không dấu câu, số đọc thành chữ.
- OOF chuẩn hoá: train 8,91%, dev **8,28%** (PhoWhisper soup G1F2DM1_optuna không TTA trên cùng dev: 6,35%). Chưa thử kết hợp.

### 2026-11-14 tối: blend PhoWhisper + Gipformer theo log-prob (không vote), dev 6,19 → **5,06**
- Code + kết quả: `outputs/asr_blend/` (`analyze.py`, `candidates.py`, `score_whisper.py`, `score_gip.py` (chạy bằng venv Gipformer), `fuse.py`, `run_public.sh`). Report: `outputs/asr_blend/asr_blend.html` (claude.ai/artifact/MURgK6QPmd2McV3Us8NTLB).
- Phân tích dev (soup G1F2DM1_optuna_tta7 so với Gipformer OOF, không dùng M1old vì đã học dev): số viết bằng chữ số Gipformer sai 39%, PhoWhisper gần 0 → đúng là "số dở". Từ thường: 284 từ chỉ PhoWhisper sai, 424 từ chỉ Gipformer sai. "Mất chữ" thực ra là lỗi của Gipformer (xoá 252 từ, PhoWhisper 85). 451 clip hai bản trùng nhau, WER 1,62%. Trần chọn từng clip 4,76, chọn từng đoạn 4,16.
- Luật cứng (lấp chỗ PhoWhisper bỏ trống, lấy chữ Gipformer trừ số) đều kém hơn gốc (6,30 / 6,78).
- Cách được chọn: mỗi đoạn bất đồng là một ứng viên (W với đúng đoạn đó thay bằng chữ của G). Thay khi ΔlogP_Whisper + β·ΔlogP_Gipformer > τ (Whisper: teacher-forced trên soup ở tốc độ 1,0; Gipformer: `k2.rnnt_loss` toàn lưới, BPE viết HOA, dev dùng fold OOF). β = 1, τ = 2: **5,06** (CV 2-fold 5,24; vùng β 0,75–1,5 đều 5,06–5,2), bootstrap −1,13 CI [−1,44; −0,86], 126 tốt / 17 kém. `--keep-numbers` (không đổi đoạn có số): 5,14, CI [−1,32; −0,80]. Chỉ chấm bằng Whisper (β = 0, τ = −2) cũng được 5,81.
- Public (nền G1F2D_all_M1old_tta7, Whisper = soup M1old, Gipformer = trung bình 5 fold, ứng viên từ cả 5 fold): `public_test__G1F2D_all_M1old_tta7_gipblend_keepnum.jsonl` (495/1933 clip đổi, WER so với bản nộp 3,11%) và `_gipblend.jsonl` (539, 3,47%), đã lên Drive `asr_outputs/`.
- **Public: `gipblend_keepnum` = 69,79** (bản cũ G1F2D_all_M1old_tta7 = 68,43, +1,36 điểm ≈ 8–9 mẫu).
- Nếu đưa vào bài nộp: tham số 4,66 + 0,77 + 0,34 (5 fold) = 5,77B < 6B; Docker cần k2/kaldifeat/icefall; thêm ~0,7 s/mẫu + giải mã Gipformer.

### 2026-11-14 23h: blend v2 = thêm ứng viên TTA + Qwen LM, dev **4,63**
- `candidates.py` nhận `--gip` (các fold) và `--tta` (cache 7 tốc độ của soup); mỗi ứng viên có `src`. `--keep-numbers` chỉ chặn đoạn có số từ Gipformer (số của chính PhoWhisper ở tốc độ khác vẫn được thay). `fuse.py --scores w g [l] --gamma`: điểm = ΔW + β·ΔG + γ·ΔLM.
- `score_lm.py`: Qwen3.5-4B (bản gốc, chưa SFT) chấm log P(" " + câu + "\n" | ngữ cảnh), ngữ cảnh = tên người dùng + app đã cài + các lượt trước (lượt user = transcript W, lượt trợ lý = text). Local 16 GB bị OOM → chạy Colab (`outputs/colab/lifemate_asr_v8_blend_lm.ipynb` + `lifemate_blend_lm.zip`, batch 16), kết quả ở Drive `asr_blend/`.
- Dev (giữ số), so với soup 6,19: Gip 5,14 · Gip + TTA 4,95 (β 1, τ 2; CV 5,19; chấm Whisper ở 7 tốc độ 4,93, không đáng ×7 thời gian) · chỉ TTA 5,72 · **Gip + TTA + LM 4,63** (β 1,5, τ 2, γ 1; CV 4,71; γ 0,75–1,5 đều 4,63–4,72). LM không ngữ cảnh 4,72. Bootstrap LM so với bản 69,79: −0,51, CI [−0,72; −0,30], 76 tốt / 26 kém. LM hơi chuẩn hoá khẩu ngữ (hen 3→1, hông 13→12); số không đổi.
- Public (nền G1F2D_all_M1old_tta7): `..._blend_gip_tta.jsonl` (121 clip khác bản 69,79, WER giữa hai bản 0,61%), `..._blend_gip_tta_lm.jsonl` (399 clip khác, 2,2%). Đã lên Drive `asr_outputs/`. Mẫu public: LM sửa "chốt đơn", "vỉ trứng", "Willo Brook" nhưng làm hỏng tên riêng "Ethan Ward" → "ethon word".
- Nếu đưa LM vào bài nộp: dùng model SFT (đang có trong Docker, không thêm tham số) thay cho Qwen gốc; hành vi có thể khác, nên đo lại dev bằng model SFT trước.

### 2026-11-14 23h30: code blend + Gipformer lên GitHub (để đóng Docker)
- Commit `552df30`, `2e40f0f` trên `main`: `gipformer/` (inference, chỉ cần torch + sentencepiece; fbank/RNN-T log-prob viết lại bằng torch trong `gipformer/features.py`, dev OOF 8,26 so với 8,28 bản k2), `lifemate/asr/blend.py`, `scripts/asr_blend*.py`, `scripts/asr/gipformer_transcribe.py`, `tests/test_asr_blend.py`. Hướng dẫn pipeline: `docs/ASR_BLEND.md`. Code mới cho ra đúng từng byte bản public `_blend_gip_tta_lm`.
- Image nộp của nhóm (Drive file 1k7SZ2…, `docker save` 16,7 GB) tải về `../data/qwen_drive_1k7S/`, đã tách `/code` ra `image_code/code/` (torch 2.13 + CUDA 13, vLLM 0.28, transformers 5.15). LLM SFT (`saved_models/llm`, trung bình 2 LoRA đã gộp, 8,8 GB) đẩy lên Drive `zaloai_asr/models/llm_sft_image/`.
- Notebook v8 ghi đè: chấm LM bằng model SFT đó, ra `asr_blend/{dev_cands2_l_sft,dev_cands2_l0_sft,public_cands2_l_sft}.jsonl`. Sau đó dò lại γ: `scripts/asr/blend.py tune --scores dev_cands2_w dev_cands2_g dev_cands2_l_sft --w dev__G1F2DM1_optuna_tta7 --gammas 0 0.5 1 1.5`.

### 2026-11-14 23h45: chấm LM bằng model SFT (bản nộp), dev **4,63**, như Qwen gốc
- Colab v8 chấm bằng `llm_sft_image`. Dev, giữ số: trọng số mặc định (β 1,5, τ 2, γ 1) cho **4,63**, tốt nhất 4,61 (β 1, τ 1, γ 0,75), CV 2-fold 4,70 (Qwen gốc 4,71). Vùng phẳng giống trước nên giữ `DEFAULT_WEIGHTS`. Bootstrap SFT so với Qwen gốc: +0,00, CI [−0,06; +0,06], 9 tốt / 9 kém. SFT không ngữ cảnh 4,68 (CV 4,83) → giữ ngữ cảnh.
- Public: `public_test__G1F2D_all_M1old_tta7_blend_gip_tta_lmsft.jsonl` (Drive `asr_outputs/`), khác bản Qwen gốc 100 clip (WER giữa hai bản 0,42%), khác bản 69,79 420 clip (2,34%). **Đây là bản khớp với Docker** (LM = model SFT trong image).
- Vẫn còn lỗi Gipformer phá tên tiếng Anh ("Ethan Ward" → "ethon word"). Đã thử chặn swap Gipformer khi vùng W có chữ ngoài bảng chữ cái tiếng Việt (f, j, w, z) và số từ không giảm ≥ 2 (vẫn cho Gipformer xoá đoạn Whisper bịa). Dev giữ nguyên 4,63; public đổi 13 clip, khoảng 7 tốt (pizza, Johnson, Ethan Ward, Copper Kettle Café, confirm…), 5 kém (st 25 → SJC/HT 25, se → SJ). Không có bằng chứng nên chưa đưa vào code; bản thử: `..._lmsft_en.jsonl`.
- Chặn mọi tên riêng (chữ hoa giữa câu) thì dev xấu đi, 4,71.

### 2026-11-15: dọn ổ đĩa (291G → 62G)
- Đã xoá: các soup thử nghiệm (chỉ giữ `G1F2D_all_M1old`, `G1F2DM1_optuna`, `G1F2DM1_all`), các run `asr_exp` ngoài `G1_smarthome`/`F2_aug`/`D_specaug_e8`, `asr_kfold`, `asr_kaggle_ce_epoch2`, `phowhisper-medium-ft-lifemate`, mọi `mwer_state.pt`, MWER M4/M5/avg_D_M1, `outputs/asr_all/M1_all_mwer` (trùng `models/asr_all/M1_all`), `asr_branch_b` checkpoint, trọng số Optuna trial_010/017, `kaggle_outputs/`, và các file nén đã giải nén (image Docker .tar.gz, fosd/smarthome/drive_set/gipformer zip). Các run cũ và zip vẫn còn trên Drive (`runs/`, `extra/`, `models/`). Bảng kết quả bên trên vẫn đúng, nhưng thư mục model của các run đã xoá không còn ở local.

### 2026-11-15: MWER cho Gipformer (5 fold): model đứng riêng tốt hơn rõ, blend gần như không đổi
- Code: `experiments/asr/gipformer_mwer.py`, `gipformer/beam.py` (modified beam search, N-best), `rnnt_log_prob_batch` trong `gipformer/features.py` (log P toàn lưới RNN-T, có đạo hàm), Swoosh trong `gipformer/scaling.py` dùng công thức torch (train không cần k2). Chạy: `outputs/gip_mwer/run_train.sh`, `run_eval.sh`. Trọng số: `models/gipformer_mwer/fold_{0..4}/` (không commit).
- Cách làm: N-best = beam 4 (chế độ eval), loss = Σ stopgrad(P_i(E_i − Ē))·logP_i + 0,1·CE(ref)/U. Lỗi đếm trên tham chiếu "đọc thành lời": số đọc như số đếm; chuỗi có số 0 đầu hoặc từ 5 chữ số trở lên đọc từng chữ số; số có dấu phân cách nghìn luôn đọc như số đếm. Nhãn gốc của Gipformer đọc từng chữ số ("NĂM KHÔNG NGHÌN"), đây là lý do Gipformer đọc số kém. lr 5e-6, AdamW, batch 8×4, 3 epoch, mỗi fold train trên train split của fold đó, chọn checkpoint theo WER valid của fold (~11 phút/fold trên 5060 Ti, đỉnh 5 GB).
- WER valid từng fold (trước → sau): 8,75→8,34 · 8,82→7,78 · 9,17→8,26 · 8,78→8,10 · 8,43→7,74. Phần lớn đạt tốt nhất ở epoch 0,5–1; WER trên clip có số vẫn giảm tới epoch 3.
- **Dev OOF Gipformer: 8,28 → 7,48** (−0,80, CI [−1,11; −0,51], 134 clip tốt / 62 kém). Clip có số (111): 9,48 → 6,47, PhoWhisper 3,81, nên vẫn giữ `--keep-numbers`. Clip không có số: 8,08 → 7,65.
- Blend không LM (cùng W, cùng ứng viên TTA): β 1, τ 2: 4,95 → 4,97 (CI [−0,06; +0,12]). Dò lại: 4,91 (β 0,75, τ 0; CV 5,04, bản cũ CV 5,19). `--no-keep-numbers` 4,88 → 4,81 (CV 5,03 → 4,99). Gipformer đứng riêng tốt hơn rõ, nhưng phần nó sửa được chủ yếu là chỗ PhoWhisper đã đúng sẵn (số, lỗi đọc từng chữ số).
- LM: ứng viên mới dev 168 / public 856 (còn lại lấy lại điểm `_sft` cũ). Notebook v8 ghi đè (`outputs/gip_mwer/make_colab.py`), kết quả ra Drive `asr_blend/gip_mwer/{dev,public}_cands_l.jsonl`.
- **Có LM (SFT, chấm trên Colab v8):** trọng số mặc định (β 1,5, τ 2, γ 1): 4,63 → 4,61 (CI [−0,13; +0,08], 24 clip tốt / 23 kém). Trọng số tốt nhất của cả hai bản là β 1, τ 1, γ 0,75: bản gốc 4,61 (CV 4,70), **MWER 4,54** (CV 4,64), chênh −0,07 với CI [−0,18; +0,04]. `--no-keep-numbers` 4,49 (CV 4,59). So với bản đang dùng (4,63): −0,09, CI [−0,23; +0,03]. Hướng có cải thiện nhưng mọi CI đều chứa 0; chưa đổi code mặc định.
- Public (nền G1F2D_all_M1old_tta7, Gipformer MWER 5 fold, LM SFT): `..._blend_gipmwer_lmsft.jsonl` (β 1, τ 1, γ 0,75; khác bản `_lmsft` hiện tại 163 clip, WER giữa hai bản 0,89%) và `..._blend_gipmwer_lmsft_def.jsonl` (trọng số mặc định; khác 147 clip). Đã lên Drive `asr_outputs/`. Mẫu: sửa được pizza, Johnson, "tiền nước", "chuyến sáng"; làm hỏng "nhớ mang" → "nhóm mang".
- Nếu public tốt hơn: thay `models/gipformer/` bằng `models/gipformer_mwer/` (cùng định dạng, cùng 5 × 68M tham số) và đặt `DEFAULT_WEIGHTS` = β 1, τ 1, γ 0,75.

### 2026-11-15: transcript Gipformer MWER 5 fold đủ bộ (Drive `asr_outputs/gipformer_mwer_5fold/`)
- `train__gipformer5mwer_oof` (4.094 clip, OOF, `outputs/gip_mwer/run_train_oof.sh`), `dev__gipformer5mwer_oof` (942), `public_test__gipformer_mwer_fold{0..4}`, và bản gộp `public_test__gipformer_mwer_5fold`.
- WER OOF (gold đọc thành lời, không chuẩn hoá thêm): train 9,04 → **8,30**, dev 8,45 → **7,65** (Gipformer cũ → MWER). Chạy lại dev cho ra đúng hệt bản cũ (942/942 clip).
- Bản gộp (`experiments/asr/gipformer_combine.py`): mỗi clip lấy các câu khác nhau của 5 fold, chọn câu có log P RNN-T trung bình 5 model cao nhất (944 clip cả 5 fold giống nhau, 989 clip phải chấm lại). Public không có nhãn; so với soup PhoWhisper làm nhãn giả: từng fold 9,14–9,35, bản gộp **8,71**, bỏ phiếu (`consensus`) 8,85.
- **Public: `public_test__G1F2D_all_M1old_tta7_blend_gipmwer_lmsft` = 71,26** (bản trước 69,79 → +1,47 ≈ 9 mẫu). Đã đổi mặc định của code: `DEFAULT_WEIGHTS` = β 1, τ 1, γ 0,75; `asr_blend_score_gip.py --weights` mặc định `models/gipformer_mwer`; `docs/ASR_BLEND.md` cập nhật. Dựng lại bằng `asr_blend.py apply` từ `outputs/gip_mwer/public_cands_{w,g,l}` ra đúng từng byte file đã nộp.

### 2026-11-15 tối: khâu chọn ứng viên của blend đã bão hoà (dev, bộ ứng viên MWER + TTA + LM SFT)
- Script: `outputs/gip_mwer/select_feats.py` (trần + bộ chọn học được), `select_clip.py` (biến thể điểm), `select_errors.py`, `select_examples.py`.
- Trần (áp mọi ứng viên làm giảm lỗi): **3,54** giữ số, 3,37 không giữ số; luật hiện tại 4,54 (CV 2-fold lặp 5 lần: 4,64 ± 0,03).
- Không cách chọn nào hơn luật tuyến tính ngoài nhiễu: logistic 3 điểm 4,61; thêm số tốc độ TTA đề xuất / loại sửa / độ dài 4,65–4,67; GBM 4,71–4,85; chặn dưới ΔW 4,63; giảm trọng số W 4,60; cộng vote TTA 4,62.
- Phần bỏ sót (0,87 điểm, 110 ứng viên): 85% là từ nội dung, không phải từ đệm; 90% bị Whisper chấm âm (ΔW trung bình −7,2), 25 ứng viên cả ba model đều chấm âm. Hay nằm trong clip khó mà W sai nhiều chỗ ("Báo động trống tròn mát"). Áp nhầm: 0,32 điểm.
- Kết luận: muốn xuống dưới ~4,5 cần thêm một nguồn chấm độc lập hoặc model âm học tốt hơn, không phải thêm ứng viên (N-best) hay đổi công thức ghép.

### 2026-11-15 đêm: Gipformer + smart-home (fold 0): không có ích
- `experiments/asr/gipformer_mwer.py` thêm `--extra`, `--extra-weight` (rút ngẫu nhiên mỗi epoch, đọc audio khi cần) và `--mode ce`. Lệnh: `outputs/gip_sh/run_fold.sh A|B <fold>`, log `outputs/gip_sh/*.log`.
- WER valid fold 0 (gốc 8,75; MWER cũ 8,37 / **8,34** / 8,51 ở epoch 0,5 / 1 / 1,5):
  - A, MWER + smart-home 0,25: 8,40 / 8,43 / 8,51. Ngang bản cũ; chỉ clip có số tốt hơn (6,47 so với 7,48 ở epoch 1). Dừng ở epoch 1,5.
  - B, CE + smart-home 0,25, lr 2e-5 (cách train fold gốc): 9,41 / 9,58 / 8,79 / 8,92 / 8,93 / 9,13, không lần nào dưới 8,75 → bỏ, không chạy bước MWER.
- Không chạy 5 fold. FOSD không thử (đã không có ích với PhoWhisper).

### 2026-11-15 đêm: ứng viên theo "đoạn bất đồng chung" (`asr_blend_candidates.py --slots`)
- Định nghĩa (đề xuất của nhóm): đoạn đồng nhất = chuỗi từ chung của mọi câu (W + các fold Gipformer + 7 tốc độ TTA), khớp ở vị trí sớm nhất; phần còn lại là đoạn bất đồng, mỗi phương án của một đoạn là một ứng viên (`slot_candidates` trong `lifemate/asr/blend.py`). Cách cũ: gióng W với từng câu một (`regions`). Chấm và ghép giữ nguyên. Code chạy: `outputs/gip_slots/run.sh` (LM SFT chấm local bằng `--max-tokens 1500`, dùng lại điểm cũ khi trùng câu).
- Trần trên dev (`outputs/gip_mwer/slots_oracle.py`): 3,22 cả hai cách. Dev, trọng số mặc định (β 1, τ 1, γ 0,75): 4,57 (cách cũ 4,54); tốt nhất 4,55, CV 4,65 (cách cũ CV 4,64) → ngang nhau.
- Public: `public_test__G1F2D_all_M1old_tta7_blend_gipmwer_lmsft_slots.jsonl` (Drive `asr_outputs/`), khác bản 71,26 ở 109 clip (WER giữa hai bản 0,54%). Mẫu: sửa được "triển lãm", "bãi chở hàng", "không mưa"; làm hỏng vài câu do đoạn dài bị thay cả cụm ("Bà Huế cô Ba ví hộ anh", "buổi học chiều buổi học bồn"). Public có 13 câu mỗi clip (5 fold) nên đoạn dài hơn dev (9 câu). Chờ điểm public.

### 2026-11-15 đêm: Gipformer MWER + TTA3 (tốc độ 0,9 / 1,0 / 1,1) làm thêm ứng viên cho blend
- `scripts/asr/gipformer_transcribe.py --speed`; chạy `outputs/gip_tta/run_decode.sh`, `run_blend.sh` (cách ghép cũ, chấm local, LM SFT).
- Gipformer đứng riêng (dev OOF): 1,0 → 7,65 · 0,9 → 8,08 · 1,1 → 8,17 · vote TTA3 7,50.
- Blend dev, trọng số mặc định: 4,54 (= bản 71,26; CI [−0,10; +0,11], 13 tốt / 8 kém). Dò lại 4,51 (β 1, τ 1, γ 1), CV 4,59 (bản cũ CV 4,64); bootstrap −0,03, CI [−0,16; +0,11] → không khác.
- Public: `public_test__G1F2D_all_M1old_tta7_blend_gipmwer_tta3_lmsft.jsonl` (Drive `asr_outputs/`), trọng số mặc định; khác bản 71,26 ở 73 clip (WER giữa hai bản 0,45%). Mẫu phần lớn là chính tả nhỏ: suất, nhỏ, hỏng, tên tiếng Anh.
- **Public: 71,22** (bản 71,26 không TTA3; chênh −0,04 < 1 mẫu = 0,158 điểm → ngang nhau). Không đưa TTA3 vào bài nộp (thêm 2 lần giải mã Gipformer × 5 fold mà không lợi).

### 2026-11-15: lọc trước bằng LM (Qwen chấm trước, dưới ngưỡng thì loại): không có ích
- Script: `outputs/gip_mwer/lmgate.py` trên bộ ứng viên dev của bản 71,26. Hai cách: (a) bỏ ứng viên có ΔLM < ngưỡng rồi ghép như cũ; (b) bỏ cả câu giả thuyết (7 tốc độ TTA, Gipformer) có tổng ΔLM < ngưỡng, giữ ít nhất 1 câu.
- Dev (đã dò lại β, τ, γ cho từng ngưỡng): không lọc 4,54 · (a) ngưỡng −10 / −5 / 0: 4,56 / 4,57 / 4,62 · (b) −10 / −5 / 0: 4,64 / 4,63 / 4,73. Lọc càng chặt càng kém: lọc chỉ bỏ được ứng viên (phần áp nhầm 0,32 điểm), không cứu được phần bỏ sót (0,87), và ngưỡng cứng bỏ mất việc bù trừ giữa ba điểm. Cũng không nhanh hơn (public 3,2 ứng viên/clip, ít hơn 12 câu giả thuyết).

### 2026-11-15: ngưỡng riêng cho đoạn có động từ (ý "spaCy, vote riêng động từ"): không có ích
- Script: `outputs/gip_mwer/pos_verb.py` (cần `underthesea`; spaCy không có model từ loại tiếng Việt, `spacy.blank("vi")` chỉ tách từ). Gán từ loại trên chữ gốc của câu (token chuẩn hoá dấu thanh làm tagger đọc sai). Tagger nhiễu trên câu ASR, ví dụ "giùm" bị gán V.
- Dev, bộ ứng viên bản 71,26: đoạn có V (W hoặc ứng viên) 903/1.583 ứng viên, trần 1,90 điểm, bỏ sót 0,51, áp nhầm 0,24; đoạn còn lại trần 1,21, bỏ sót 0,36, áp nhầm 0,08.
- τ riêng cho đoạn động từ (các đoạn khác giữ τ 1): tốt nhất τ_V 1,5, dev 4,50; CV 2-fold lặp 5 lần 4,52 so với 4,54 (≈ 3 từ, trong nhiễu). Chỉ xét V phía W: CV 4,55. Không đưa vào code.

### 2026-11-15 tối: Gipformer + augment fold gốc; soup Gipformer theo fold (đang chạy)
- Kiểm tra loss: `rnnt_log_prob_batch` khớp `k2.rnnt_loss` (log P và gradient, sai số float32). Fold gốc train bằng pruned RNN-T (`0.5·simple + pruned`) **có augment** (tốc độ 0,9/1/1,1, gain ±6 dB, nhiễu SNR 15–30 50%, đệm 0,2 s, SpecAugment p 0,8); `gipformer_mwer.py --mode ce` trước đây không có augment → lần B cũ overfit.
- `gipformer_mwer.py --augment` (đúng augment fold gốc) và `--init` (bắt đầu từ checkpoint khác, vd model HF gốc `models/gipformer_base/best.pt` do `experiments/asr/gipformer_base_ckpt.py` tạo).
- Fold 0, CE + augment + smart-home 0,25, lr 2e-5 (`models/gip_sh_Bce_aug`): valid 8,80 / 8,66 / 8,98 / 8,73 / 8,50 / **8,33** (epoch 0,5 → 3; gốc 8,75, MWER 8,35, B cũ không augment 8,79).
- Kế hoạch soup (bài học PhoWhisper: soup là bước lợi nhất): mỗi fold soup {gốc, MWER, Gs, GsM, R, RM, P}, trọng số Optuna trên phần valid **không thuộc dev** (`experiments/asr/gipformer_soup.py`), dev giữ OOF để đo blend.
  - Local `outputs/gip_soup/run_local.sh train` (log `outputs/gip_soup/*.log`): Gs fold 1–4 (4 epoch), rồi GsM = MWER trên Gs.
  - Colab `outputs/colab/lifemate_asr_v9_gip_branches.ipynb` (+ `lifemate_v9_gip_code.zip`, đã lên Drive; tạo bằng `outputs/gip_soup/make_colab.py`): R = model HF gốc → CE + augment + smart-home 4 epoch seed 1, RM = MWER trên R, P = HF gốc → CE + augment chỉ LifeMate seed 2. Kết quả ở Drive `gip_branches/`.
  - Sau đó `run_local.sh soup` (kéo nhánh Colab về `models/gip_colab/`) → `run_blend.sh models/gip_soup soup [public]` (dev OOF → ứng viên → chấm W/G/LM, so với bản 71,26 bằng bootstrap).
- Thử soup 2 nhánh fold 0 (gốc + MWER): phần valid ngoài dev 8,27 (MWER 8,35, gốc 8,72).
- `asr_blend_score_{lm,whisper}.py` chỉ nạp model khi còn ứng viên cần chấm.
- 15/11 ~21h: **dừng**, giữ bản nộp 71,26. Đã có Gs fold 0–2 (best valid 8,33 / 7,73 / 8,21, ngang MWER 8,34 / 7,78 / 8,26), fold 3 bị dừng giữa chừng; GsM, nhánh Colab, soup và đo blend chưa chạy.

## Private test (20/11)

- Dữ liệu: `../data/lifemate/private_test/` (625 mẫu, 3.647 clip user, 4,62 giờ; release v3.2.0 build 16/11, README/VERSION của bản phát hành ở `private_test/RELEASE_*`).
- Chạy đúng pipeline bản 71,26 bằng `outputs/private/run_private.sh` (soup G1F2D_all_M1old TTA7 → Gipformer MWER 5 fold → chấm W/G/LM SFT `../data/qwen_drive_1k7S/image_code/code/saved_models/llm` → `apply` trọng số mặc định), toàn bộ trên 5060 Ti: TTA7 38 phút, Gipformer 5 fold 7 phút, chấm W 10 phút, G 14 phút, LM 15 phút (13.915 ứng viên, không OOM với `--batch 16`). Tổng 1 giờ 24 phút (~1,4 s/clip).
- Kết quả: `outputs/transcripts/private_test__G1F2D_all_M1old_tta7_blend_gipmwer_lmsft.jsonl` (W: `private_test__G1F2D_all_M1old_tta7.jsonl`). 0 câu rỗng, 0 vòng lặp. Blend sửa 1.152/3.647 clip (31,6%, public 35,1%); 1.477 ứng viên được dùng (Gipformer 1.198, TTA 279); 7 tốc độ TTA đồng ý hoàn toàn ở 46% clip (public 45%).
- Drive: `asr_outputs/private_test__G1F2D_all_M1old_tta7[_blend_gipmwer_lmsft].jsonl`, Gipformer từng fold ở `asr_outputs/gipformer_mwer_5fold/private_test__gipformer_mwer_fold{0..4}.jsonl`.
- Viewer: `outputs/private/asr_viewer.html` (mở local, audio theo đường dẫn tương đối; dựng bằng `outputs/private/build_viz.py` + `viz_template.html`).
