# ASR fine-tune: tiến độ & cách chạy (LifeMate, Zalo AI 2026)

File tóm tắt để mở phiên mới chỉ cần @ file này. Report chi tiết (biểu đồ, CI): `outputs/asr_report/asr_runs.html` (cũng ở `gdrive:zaloai_asr/asr_runs.html`). Cập nhật: 12/11/2026.

## Trạng thái hiện tại

- **Bản tốt nhất:** soup `G1F2DM1_optuna` (trọng số G1 0,403 · F2 0,218 · D 0,078 · M1 0,301) + TTA 7 tốc độ → **dev WER chuẩn hoá 6,19%** (thô 6,93%). Không TTA: 6,35%.
- Dùng transcript này (12/11), điểm nộp lên **65,54** (trước đó public tốt nhất 54,63 với ASR cũ) → ASR vẫn ảnh hưởng mạnh tới điểm.
- **Đang chạy (12/11):**
  - Colab v6: G3 (0,50) và G4 (1,00) đã xong 12/11, không hơn G1 (xem bảng).
  - Bạn trong nhóm đang chạy tiếp Optuna dò trọng số soup.
  - 5060 Ti (bắt đầu 12/11 01:20): `outputs/asr_all/run_all.sh` train lại G1_all → F2_all → D_all → M1_all trên train+dev (5.036 clip, `--eval-ids none`), model ở `models/asr_all/`, log `outputs/asr_all/*.log` + `run_all.log`. Cuối cùng soup `models/asr_soup/G1F2DM1_all` (trọng số Optuna #20) → `outputs/transcripts/public_test__G1F2DM1_all[_tta7].jsonl` và so với transcript public cũ. Chạy lại script thì các model đã xong được bỏ qua. Đổi tỉ lệ smart-home bằng `EXTRA_WEIGHT=0.5 bash ...` (phải xoá `models/asr_all/G1_all` trước).
  - Colab (12/11): `outputs/colab/lifemate_asr_v7_optuna_colab.ipynb` + `lifemate_v7_code.zip` (đã lên Drive) chạy Optuna model đơn bằng `scripts/asr_optuna_single.py --mirror`; sau mỗi trial chép study.db, summary.json, top 3 checkpoint vào `gdrive:zaloai_asr/optuna_single/`; rớt phiên thì Run all là chạy tiếp; cuối notebook tạo dev TTA7 cache cho top 2 trong thư mục trial trên Drive.
  - mmlab: 12/11 cả 3 GPU đã có người dùng nên **chưa chạy** (code đã đẩy sẵn ở `/disk01/lucdq_zaloai/work/lifemate`). Optuna cho model đơn trên train gốc, `scripts/asr_optuna_mmlab.sh` → `scripts/asr_optuna_single.py`. Tune lr (3e-6–3e-5, log), mask-prob (0,02–0,15), noise-prob (0–0,5), speed (không / 3 / 5 tốc độ), freeze-encoder (0/8/16); cố định adamw8bit, SpecAugment, batch 16, 8 epoch, seed 0. D và F2 được nạp sẵn từ log `outputs/asr_exp/{D_specaug_e8,F2_aug}.log`; PercentilePruner 66% từ epoch 3; chỉ giữ trọng số của top 3; kết quả ở `outputs/asr_optuna/summary.json`, `trials/trial_NNN/`. **Kế hoạch dùng kết quả:** không train lại cả soup bằng một bộ param (mất đa dạng, trọng số soup cũ hết đúng, model train+dev không chấm dev được). Lấy checkpoint top 1–2 (đã train trên train) để thử *thêm* làm thành phần thứ 5 hoặc *thay* F2 trong soup, chấm trên dev (không TTA rồi TTA7) và bootstrap so với G1+F2+D+M1. Chỉ khi thắng rõ mới train lại cấu hình đó trên train+dev (~2,5 giờ trên 5060 Ti) rồi soup với G1_all/D_all/M1_all. Optuna nên dừng trước trưa 14/11.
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
- Dữ liệu ngoài (`../data/extra/`, Drive `extra/`), manifest jsonl `{audio, text}` đã chỉnh văn phong LifeMate bằng `scripts/prepare_extra_asr.py`:
  - `drive_set/` smart-home: 17.317 clip, 20,9 giờ, người thật → **có ích** (qua soup).
  - `fosd/` FPT Open Speech: 25.896 clip, 30 giờ, CC BY 4.0 → **không có ích**.

## Các công thức đã chạy

Base: `vinai/PhoWhisper-medium`, `scripts/finetune_asr.py`, batch 16, lr 1e-5, `--optim adamw8bit`. WER = WER chuẩn hoá trên dev (số → chữ, ngàn/nghìn, vị trí dấu).

| Run | Cờ thêm | Dev | Ghi chú |
|---|---|---|---|
| A_base_e3 | (3 epoch) | | mốc |
| B / C | `--spec-augment`, 3 / 5 epoch | | |
| **D_specaug_e8** | `--spec-augment --epochs 8` | 7,40 | công thức gốc; seed 1 = 7,49 |
| E2 / E5 | D + `--sgd-from-epoch 5/7` | kém D 0,33 | SGD không giúp khi đã có SpecAugment |
| F1 | D + `--error-weight 1.5` | 7,55 | weight token không giúp |
| **F2_aug** | D + `--speed-perturb 0.9 1.0 1.1 --noise-prob 0.3 --noise-snr 10 30` | 7,25 | seed 1 = 7,51 (dao động seed ~0,25) |
| F3 | F2 + weight token | 7,17 | ngang F2 |
| F4 | nhiễu mạnh: 7 tốc độ, 50% clip, SNR 5–30, mask 0,08 | 7,19 | |
| **M1** | MWER trên D (`asr_branch_b/train_mwer.py`, N-best 4, lr 1e-6, CE 0,1, 2 epoch) | 7,29 | chỉ có ích khi soup; M4 (input có nhiễu), M5 (trên F2) kém hơn |
| K0–K4 | F2, 5-fold (`--folds 5 --fold k`) | 7,58–8,01 | soup K5 = 6,99 |
| **G1_smarthome** | F2 + `--extra drive_set/manifest.jsonl --extra-weight 0.25` | 7,25 | đơn lẻ = F2, nhưng soup tốt hơn hẳn |
| G2 | F2 + smart-home + FOSD, weight 0,12 | 7,44 | không có ích |
| G3_smarthome_w05 | như G1, weight 0,50 | 7,36 | không hơn G1 (+0,11, CI [−0,30; +0,51]); soup G3+D+M1 6,61 so với G1+D+M1 6,46 → giữ 0,25. Model: `models/asr_exp/G3_smarthome_w05`, soup `models/asr_soup/G3DM1` |
| G4_smarthome_w10 | như G1, weight 1,00 | 7,31 | TTA 7 chỉ 7,18; soup G4+D+M1 6,57 (+0,12 so với G1+D+M1). Gộp G1+G3+G4 vào soup cũng không lợi (6,54 / 6,37) → **smart-home giữ 0,25** |

`--extra-weight` là tỉ lệ clip ngoài rút ngẫu nhiên mỗi epoch; 100% clip LifeMate vẫn được thấy mỗi epoch.

### Soup (lấy trung bình trọng số, `scripts/asr_soup.py --models ... [--weights ...]`)

| Soup | Không TTA | TTA 7 |
|---|---|---|
| F2+D+M1 | 6,82 | 6,58 |
| K5b+F2+D+M1 (4 nhánh đều) | 6,76 | 6,54 |
| G1+D+M1 (đều) | 6,46 | 6,35 |
| G1+F2+D+M1 (đều) | 6,61 | |
| **G1+F2+D+M1 Optuna** (`scripts/asr_optuna_soup.py`) | **6,35** (CV 2-fold 6,46) | **6,19** |

### TTA (`scripts/asr_tta.py cache|tune`, `transcribe.py --tta`)

Decode ở nhiều tốc độ, giữ câu giống các câu còn lại nhất. 7 tốc độ = 1,0 0,85 0,9 0,95 1,05 1,1 1,15; giúp khoảng 0,15–0,25 trên soup. Optuna trọng số từng tốc độ và ROVER không hơn vote đều. Trần (chọn đúng câu tốt nhất cho từng clip) 4,58%.

## Bài học

- Soup là bước có lợi nhất; nhánh càng khác nhau (dữ liệu ngoài, K-fold) thì soup càng lợi.
- Dao động do seed (~0,25) lớn hơn tác dụng của nhiều thay đổi nhỏ → luôn đọc CI bootstrap (`scripts/asr_bootstrap.py --base ... --other ...`).
- Không có ích: SGD cuối, weight token, MWER thêm trên model đã tốt (lỗi kỳ vọng/câu ~0,01), FOSD, Optuna trọng số TTA.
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
- `models/`: `D_specaug_e8.zip`, `M1_D_mwer_n4_ep2/`, `G1F2DM1_optuna/`.
- `runs/`: D_seed1, E2, E5, F2_aug, F2_seed1, F3, F4, G1_smarthome, G2_smarthome_fosd, G3_smarthome_w05 (đang chạy), G4.
- `runs_soup/`: transcript dev của các soup, `optuna_soup/`.
- `asr_outputs/`: transcript public/dev/train (`public_test__G1F2DM1_optuna_tta7.jsonl`, ...).
- Cập nhật code cho Colab: zip `lifemate/` (scripts, src, splits, asr_branch_b) → `rclone copy lifemate_vX_code.zip gdrive:zaloai_asr/`.

## Lệnh mẫu

```bash
cd lifemate; PY=/mnt/data/Application/miniconda3/envs/aime/bin/python; export PYTHONPATH=. PYTHONUTF8=1
# train G1 trên 5060 Ti (~43 phút cho F2; G1 khoảng 1,5 giờ)
$PY scripts/finetune_asr.py --optim adamw8bit --spec-augment --epochs 8 --speed-perturb 0.9 1.0 1.1 --noise-prob 0.3 --noise-snr 10 30 \
  --extra ../data/extra/drive_set/manifest.jsonl --extra-weight 0.25 --out models/asr_exp/G1_smarthome
# soup
$PY scripts/asr_soup.py --models models/asr_exp/G1_smarthome models/asr_exp/F2_aug models/asr_exp/D_specaug_e8 outputs/asr_mwer/M1_D_mwer_n4/checkpoint-mwer-002 --weights 0.403 0.218 0.078 0.301 --out models/asr_soup/X
# transcribe (+ TTA 7)
$PY scripts/transcribe.py --split public_test --model models/asr_soup/X --batch-size 32 --tta 0.85 0.9 0.95 1.05 1.1 1.15 --out outputs/transcripts/public_test__X_tta7.jsonl
# so sánh 2 transcript dev (bootstrap ghép cặp)
$PY scripts/asr_bootstrap.py --base outputs/transcripts/dev__A.jsonl --other outputs/transcripts/dev__B.jsonl
```
