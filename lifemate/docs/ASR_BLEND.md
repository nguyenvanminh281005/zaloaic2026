# ASR blend: PhoWhisper soup + Gipformer + LM (để đóng Docker)

Bản nộp tốt nhất về ASR (dev WER 4,63%, public 69,79 với bản chưa có TTA/LM). Ý tưởng và số đo: `docs/ASR_PROGRESS.md`. Code: `src/asr_blend.py`, `scripts/asr_blend*.py`, package `gipformer/`.

## Thành phần

| Thành phần | Tham số | Ghi chú |
|---|---|---|
| PhoWhisper soup `G1F2D_all_M1old` | 0,77B | Drive `zaloai_asr/models/G1F2D_all_M1old/` |
| Gipformer 1.5, 5 fold | 5 × 68M | `models/gipformer/fold_{0..4}/{best.pt,bpe.model}` |
| LLM của agent (đã có) | 4,66B | dùng lại để chấm LM, không thêm tham số |

Tổng 5,77B < 6B. Trọng số không commit; Gipformer lấy từ gói `data/gipformer1.5_5fold/weights/`.

## Môi trường Gipformer

`gipformer/` là phần inference của icefall zipformer (revision f8c8578, Apache-2.0, `gipformer/LICENSE.icefall`), import theo package, không cần lhotse/icefall. Cần `torch`, `k2`, `kaldifeat`, `sentencepiece`. k2/kaldifeat có wheel riêng cho từng bản torch; bản đã kiểm tra:

```
torch==2.8.0+cu128
k2==1.24.4.dev20250807+cuda12.8.torch2.8.0
kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0
sentencepiece==0.2.1
```

Nếu torch của vLLM khác bản này thì cài Gipformer vào một venv riêng trong image và chạy hai script Gipformer bằng venv đó (chúng chỉ đọc/ghi jsonl). Kiểm tra: kết quả giải mã và log-prob trùng 100% với code gốc trên 25 clip dev.

## Pipeline (chạy trong `lifemate/`, `PYTHONPATH=.`)

```bash
S=public_test; T=outputs/transcripts; B=outputs/asr_blend
# 1. PhoWhisper soup, 7 tốc độ (greedy) -> cache; W = vote TTA7 dựng từ cache
python scripts/asr_tta.py cache --split $S --model models/asr_soup/G1F2D_all_M1old --out outputs/asr_tta/$S.jsonl
# 2. Gipformer, từng fold (venv Gipformer)
for f in 0 1 2 3 4; do python scripts/gipformer_transcribe.py --split $S --checkpoint models/gipformer/fold_$f/best.pt --out $T/${S}__gipformer_fold$f.jsonl; done
# 3. Ứng viên (+ ghi W)
python scripts/asr_blend_candidates.py --tta outputs/asr_tta/$S.jsonl --w-out $T/${S}__W_tta7.jsonl --gip $T/${S}__gipformer_fold{0,1,2,3,4}.jsonl --out $B/cands.jsonl
# 4. Chấm điểm
python scripts/asr_blend_score_whisper.py --split $S --cands $B/cands.jsonl --model models/asr_soup/G1F2D_all_M1old --out $B/cands_w.jsonl
python scripts/asr_blend_score_gip.py --split $S --cands $B/cands.jsonl --weights models/gipformer --out $B/cands_g.jsonl      # venv Gipformer
python scripts/asr_blend_score_lm.py --split $S --cands $B/cands.jsonl --w $T/${S}__W_tta7.jsonl --model <LLM> --out $B/cands_l.jsonl
# 5. Ghép (mặc định beta 1.5, tau 2, gamma 1, giữ số của PhoWhisper)
python scripts/asr_blend.py apply --scores $B/cands_w.jsonl $B/cands_g.jsonl $B/cands_l.jsonl --w $T/${S}__W_tta7.jsonl --out $T/${S}__blend.jsonl
```

`$T/${S}__blend.jsonl` là transcript cache đưa vào `predict.py --transcripts`. Không có LM: bỏ bước chấm LM, `apply --scores cands_w cands_g --beta 1 --tau 2 --gamma 0` (dev 4,95%).

## Lưu ý

- `--keep-numbers` bật mặc định: không lấy đoạn có số từ Gipformer (Gipformer đọc số rất kém); số của PhoWhisper ở tốc độ khác vẫn được dùng.
- LM: trọng số γ = 1 đo bằng `Qwen/Qwen3.5-4B` gốc. Model nộp là bản SFT, cần đo lại trên dev (`asr_blend.py tune ... --gammas 0 0.5 1 1.5`). Script dùng transformers; trên A30 nên chấm bằng chính instance vLLM của agent (`prompt_logprobs`) thay vì nạp thêm một bản model, cùng prefix: `lm_contexts()` + `" " + câu + "\n"`.
- Thời gian (5060 Ti, 634 mẫu public): TTA7 ~2,0 s/mẫu, chấm Whisper ~0,4 s/mẫu, chấm 5 fold Gipformer ~0,3 s/mẫu, giải mã Gipformer nhỏ. Xa giới hạn 30 s/mẫu.
- Tune lại trên dev: candidates từ `dev__G1F2DM1_optuna` (soup chưa học dev) + `dev__gipformer5_oof`, `asr_blend_score_gip.py --fold-map` (mỗi clip chấm bằng fold chưa thấy nó).
