# Training code of the best LifeMate model (v18 = soup of v8_full_synth12 and v17_full_aug)

This folder is the code that produced the shipped LLM and its measurements. It is the experiment harness that ran on the H100 server, copied
unchanged from the team member's `run/` folder; the inference path of the final system is the clean re-implementation in `../src/`
(`../scripts/predict.py`). The two were compared on the 634 public samples (replaying the recorded raw model outputs of the 65.54 run through
both): the chat messages of every step, the final tool calls and the `state_hash` are identical in 634 of 634 samples, for two different ASR transcript sets.

Not here (competition data or too large): `data/`, `outputs/`, the ASR transcripts of public_test and dev (`inputs/asr_*.json`), the friend's
synthetic sets (`synthetic_agent_v2_2000`: tested, did not help; `augmentation`, the 630 rows v17 adds: derived from train, give it to `inputs/augmentation/`;
`augmentation_r2v2`, round 2, 700 rows, run but not measured when this was written), model weights.

## What v18 is

The shipped LLM is the equal weight average of two models of the recipe below: **v8** (the table that follows) and **v17** (v8's recipe with the friend's 630 augmentation
rows of the failed train cases added: 8,163 samples = 1,545 real + 6,618 synthetic; `aug_exp.sh`, about 4.5 h on one H100). Both are merged at strength 1.0 and averaged
tensor by tensor (`sft/soup.py`: the 248 tensors with a LoRA are averaged, the 490 others are identical; the parameter count stays that of the base). Public (same ASR, guards):
v8 65.54, v17 66.14, **v18 66.60** (differences inside the +-1.4 noise). Build it with `../scripts/build_v18.sh <v8 lora_final.pt> <v17 lora_final.pt>`.

## What v8 is

Qwen3.5-4B (4.66B parameters, vision and MTP heads included) with a LoRA (r 16, alpha 32, lr 1e-4, 2 epochs, 8 samples per step, 248 linear layers,
32.5M trainable parameters) merged at strength 1.0, trained on:

| Part | Rows | Text the model reads |
|---|---|---|
| all train rows (dev and unseen_apps included) | 1,545 | final request and history from the **k-fold ASR** (real recognition errors, WER 11.2%); a quarter of the rows (364, chosen by id) keep the gold text |
| synthetic rows, rounds 1 and 2 (`synth12`) | 5,988 kept (round 1 re-selected with the strict rule, plus round 2 made from every train row as a source) | their own clean text |

Each training sample is exactly the prompt the agent builds at inference (English rules, date table, BM25 few-shot examples of the other train rows,
tool schemas, history); only the final assistant turn (the tool calls) is learned. Synthetic rows are train requests rewritten or invented by
Gemma 4 31B and kept only when two independent solvers (Gemma and the tuned 4B) reach the same final state on the same `ToolEnv`; their labels
come from the 4B (new requests) or the original gold (paraphrases). No public_test or private_test sample is used anywhere.

Measured effect of each piece (public, 634 samples, noise about +-1.4; details in `../docs/RESULTS.md`): base model 41.09; LoRA on gold text 54.04;
LoRA on ASR-noisy text 58.98-59.71; + all 1,545 rows 60.69; + synthetic rows 61.83; ASR D_specaug_e8_tta of the friend 63.51; + time/money guards 63.85;
v8 (round 2 added, FULL) 64.33; + `--recheck_new --opt_keep_said` 64.38; ASR G1F2DM1_optuna_tta7 **65.54**.

## Rebuild order

Everything is driven by shell scripts that read `env.sh` (server paths and conda environments: edit the first lines for another machine). Each stage
skips what already exists, so a failed run continues with the same command. Heavy steps need a GPU with at least 50 GB free (training) or a whole
80 GB card (Gemma 4 31B).

1. **Recognition errors for the train clips** (`asr_kfold.sh`, `sft/asr_kfold.py`, `sft/asr_finetune.py`): 3-fold PhoWhisper-medium fine-tuning; each
   clip is transcribed by a model that never heard it -> `outputs/asr_kfold/asr_train_kfold.json`. Needs the train audio.
2. **Synthetic rows, round 1** (`synth_data.sh`): `NAME=synth1 bash synth_data.sh all` (generate with Gemma 4 31B, build a data root with environments,
   label with Gemma and with the 4B tuned on ASR-noisy text (variant C), select rows both solvers agree on).
3. **Round 2 and merge** (`plan_v8_v9.sh a`): re-selects synth1 with `RULE=strict`, builds synth2 from every train row as a source (labelled by Gemma and by
   `v7_full_synth1`, the 4B trained on round 1: `FULL=1 SYNTH=synth1 SFT_NAME=v7_full_synth1 bash noisy_sft.sh all`), merges them into `synth12`, then trains and measures v8.
4. **Train the LLM** (`noisy_sft.sh`): `FULL=1 SYNTH=synth12 SFT_NAME=v8_full_synth12 GOLD_SHARE=0.25 LAMS=1.0 bash noisy_sft.sh all`
   -> `outputs/sft/v8_full_synth12/{lora_final.pt,merged/}`; `sft/build_data.py` writes the samples, `sft/train_lora.py` trains (use an environment
   with flash-linear-attention and causal-conv1d: about 8x faster, 7,500 tokens/s; a 7,500-sample run takes 3.5 to 4 h on one H100).
5. **v17** (`aug_exp.sh`): `GPU_ID=<card> bash aug_exp.sh all` imports the augmentation (`tools/synth_import.py`: every row replayed through `ToolEnv` must give the friend's
   results; `src` = "ext:aug_v8", `src_real` = its train source so BM25 never offers a row its own answer) into `synth12` -> `synth12aug`, trains `v17_full_aug`
   (`FULL=1 SYNTH=synth12aug GOLD_SHARE=0.25`), runs the public set. Needs `inputs/augmentation/` (the friend's output folder).
6. **Soup** (`soup_exp.sh`, `sft/soup.py`): `GPU_ID=<card> bash soup_exp.sh all` averages the two merged models into `v18_soup_v8_v17` and runs the public set (about 25 minutes, no training).
7. **Merge for inference**: `../scripts/merge_lora.py --lora lora_final.pt --lam 1.0 --out models/lifemate-v8` (same result as `sft/merge_lora.py`),
   then run `../scripts/predict.py --llm ../configs/qwen3.5-4b-sft-v8.json ...` (see `../README.md`). For the soup, `../scripts/build_v18.sh` does both merges and the average
   (`--llm ../configs/qwen3.5-4b-sft-v18.json`).

Reproducibility notes: training and the synthetic labelling use a fixed seed but vLLM batching makes two labelling runs differ on about 5% of
samples; the selection rule makes the final set stable to a few rows, not byte-identical. The prompt format is frozen: changing the system
prompt, the tool descriptions, the few-shot retrieval or the tool-result format requires training again (the JSON-prompt variant lost 3.5 points).

## Other files

| File | Use |
|---|---|
| `lifemate.py` | the experiment harness: prompt builder, BM25 example bank, episode state machine with all guards, vLLM/HF backends, scorer, `llm` / `asr` / `submission` commands |
| `timeguard.py`, `moneyguard.py` | the code guards (also in `../src/`) |
| `run.sh` | dev / unseen_apps / public / train-set runs of a served model (`bash run.sh public NAME`, `bash run.sh eval LABEL`) |
| `asr_friend_pub.sh` | one LLM on other ASR transcript sets (tags: D_e8, D_e8_tta, avg_tta, g1f2_tta7) |
| `train_eval.sh` | the best model on the train rows: `ALL=1 MODEL_NAME=v17_full_aug bash train_eval.sh` lists every failed case (gold and ASR text) -> `errors.html`, `errors_gold.html`, `failed_ids.txt` (competition data: keep local) |
| `aug2_exp.sh`, `aug2_cont.sh` | the friend's round-2 augmentation (700 rows): trained from scratch (`v19_full_aug2`, ~5.5 h) or by continuing v17's LoRA (`sft/train_lora.py --init_lora`, ~1.5 h); not measured when this was written |
| `tools/dev_error_report.py`, `tools/synth_import.py` | HTML report of failed cases by error type and cause; import of an external synthetic set with its own environments |
| `tools/compare.py`, `public_diff.py`, `stats.py`, `asr_gap.py` | paired comparison (bootstrap CI), public run differences without labels, run statistics, ASR cost |
| `tools/replay_eval.py`, `timeguard_eval.py`, `moneyguard_eval.py` | replay recorded raw outputs through the current guards; check a guard against every gold call of train |
| `inputs/splits/*.txt` | id lists (sft_train 1,061, dev 300, unseen_apps 144, hold lists for the held-out example pools) |

Experiments that did not help (kept in the team member's notes, not copied): ASR n-best in the prompt, renamed tools, JSON prompt (60.32), 27B teacher
labels, ASR-like noise on the synthetic text, the agent-v2 set of the friend (63.01), hand-written rows, a name hint from tool results, invented-app synthetic data
(`invent_data.sh`, run: public 61.95 against 63.85 for v6, dropped), majority vote over sampled trajectories. The 630-row augmentation was a tie on its own (+0.60) and is kept
because it feeds the soup.
