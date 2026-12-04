# ASR blend: PhoWhisper soup + Gipformer + LM (để đóng Docker)

Bản nộp tốt nhất về ASR: Gipformer MWER + TTA + LM SFT, dev WER 4,54%, **public 71,26** (file `public_test__G1F2D_all_M1old_tta7_blend_gipmwer_lmsft.jsonl`). Ý tưởng và số đo: `docs/ASR_PROGRESS.md`. Code: `lifemate/asr/blend.py`, `scripts/asr/blend*.py`, package `lifemate/asr/gipformer/`.

## Thành phần

| Thành phần | Tham số | Ghi chú |
|---|---|---|
| PhoWhisper soup `G1F2D_all_M1old` | 0,77B | Drive `zaloai_asr/models/G1F2D_all_M1old/` |
| Gipformer 1.5 + MWER, 5 fold | 5 × 68M | `models/gipformer_mwer/fold_{0..4}/{best.pt,bpe.model}` (Drive `zaloai_asr/models/gipformer_mwer/`) |
| LLM của agent (đã có) | 4,66B | dùng lại để chấm LM, không thêm tham số |

Tổng 5,77B < 6B. Trọng số không commit; Gipformer lấy từ gói `data/gipformer1.5_5fold/weights/`.

## Môi trường Gipformer

`gipformer/` là phần inference của icefall zipformer (revision f8c8578, Apache-2.0, `gipformer/LICENSE.icefall`), import theo package. **Chỉ cần `torch` + `sentencepiece`**: fbank kiểu Kaldi và log-prob RNN-T viết lại bằng torch trong `gipformer/features.py`, hàm kích hoạt Swoosh dùng công thức torch. Không cần k2, kaldifeat, lhotse, icefall, nên cài thẳng vào môi trường của image (torch 2.13 + CUDA 13), chỉ thêm `sentencepiece`.

Đối chiếu với code gốc (k2 + kaldifeat, torch 2.8): fbank lệch ≤ 3e-4; dev OOF WER 8,26% so với 8,28%, 925/942 clip trùng hệt (khác biệt do làm tròn bf16); log-prob lệch ≤ 0,05 (ngưỡng blend τ = 2). Tốc độ trên 5060 Ti: giải mã ~25 ms/clip/fold, chấm ~13 ms/ứng viên/fold (public 5 fold ~9 phút ≈ 0,9 s/mẫu).

Trọng số: `models/gipformer_mwer/fold_{0..4}/{best.pt,bpe.model}` (MWER từ `data/gipformer1.5_5fold/weights/`, `experiments/asr/gipformer_mwer.py`; cùng định dạng, cùng số tham số).

## Pipeline (chạy trong `lifemate/`, `PYTHONPATH=.`)

```bash
S=public_test; T=outputs/transcripts; B=outputs/asr_blend
# 1. PhoWhisper soup, 7 tốc độ (greedy) -> cache; W = vote TTA7 dựng từ cache
python scripts/asr/tta.py cache --split $S --model models/asr_soup/G1F2D_all_M1old --out outputs/asr_tta/$S.jsonl
# 2. Gipformer, từng fold
for f in 0 1 2 3 4; do python scripts/asr/gipformer_transcribe.py --split $S --checkpoint models/gipformer_mwer/fold_$f/best.pt --out $T/${S}__gipformer_fold$f.jsonl; done
# 3. Ứng viên (+ ghi W)
python scripts/asr/blend_candidates.py --tta outputs/asr_tta/$S.jsonl --w-out $T/${S}__W_tta7.jsonl --gip $T/${S}__gipformer_fold{0,1,2,3,4}.jsonl --out $B/cands.jsonl
# 4. Chấm điểm
python scripts/asr/blend_score_whisper.py --split $S --cands $B/cands.jsonl --model models/asr_soup/G1F2D_all_M1old --out $B/cands_w.jsonl
python scripts/asr/blend_score_gip.py --split $S --cands $B/cands.jsonl --weights models/gipformer_mwer --out $B/cands_g.jsonl
python scripts/asr/blend_score_lm.py --split $S --cands $B/cands.jsonl --w $T/${S}__W_tta7.jsonl --model <LLM> --out $B/cands_l.jsonl
# 5. Ghép (mặc định beta 1, tau 1, gamma 0.75, giữ số của PhoWhisper)
python scripts/asr/blend.py apply --scores $B/cands_w.jsonl $B/cands_g.jsonl $B/cands_l.jsonl --w $T/${S}__W_tta7.jsonl --out $T/${S}__blend.jsonl
```

`$T/${S}__blend.jsonl` là transcript cache đưa vào `predict.py --transcripts`. Không có LM: bỏ bước chấm LM, `apply --scores cands_w cands_g --beta 1 --tau 2 --gamma 0` (dev 4,95%).

## Lưu ý

- `--keep-numbers` bật mặc định: không lấy đoạn có số từ Gipformer (Gipformer đọc số rất kém); số của PhoWhisper ở tốc độ khác vẫn được dùng.
- LM: trọng số cũ (β 1,5, τ 2, γ 1) đo bằng `Qwen/Qwen3.5-4B` gốc và đo lại bằng model SFT của image (`saved_models/llm`): dev 4,63 cả hai, giữ mặc định. Script dùng transformers; trên A30 nên chấm bằng chính instance vLLM của agent (`prompt_logprobs`) thay vì nạp thêm một bản model, cùng prefix: `lm_contexts()` + `" " + câu + "\n"`.
- Thời gian (5060 Ti, 634 mẫu public): TTA7 ~2,0 s/mẫu, chấm Whisper ~0,4 s/mẫu, chấm 5 fold Gipformer ~0,3 s/mẫu, giải mã Gipformer nhỏ. Xa giới hạn 30 s/mẫu.
- Tune lại trên dev: candidates từ `dev__G1F2DM1_optuna` (soup chưa học dev) + `dev__gipformer5_oof`, `asr_blend_score_gip.py --fold-map` (mỗi clip chấm bằng fold chưa thấy nó).
