# DataMate — Offline Vietnamese Tabular QA Agent

Offline agent for **Zalo AI Challenge 2026 — DataMate**, designed to maximize **Penalized Accuracy ($\text{PA} = \frac{\text{Correct} - \text{Wrong}}{N}$)** under strict 15B parameter, offline (`--network none`), and reproducibility ($\lvert \text{PA}_{\text{uploaded}} - \text{PA}_{\text{re-run}} \rvert \le 0.03$) constraints.

## 1. Model Declaration (Rule 2 Compliance)

| Component | Model ID | Official Parameters | Release Date | License |
|---|---|---|---|---|
| **Primary Data & Reasoning LLM** | `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` *(or `Qwen/Qwen2.5-14B-Instruct-AWQ`)* | **14,770,003,072 (14.77B)** | Before 2026-10-01 | Apache-2.0 |
| **Entity / Value Linker** | `RapidFuzz` + Unicode Normalization | **0 (Deterministic)** | — | MIT |
| **Total Inference Parameters** | — | **14.77B $\le$ 15.00B** | — | — |

## 2. Dual-Hardware Profile (Local RTX 5060 Ti 16GB $\leftrightarrow$ Server 2×RTX 5090 64GB)

At startup, [`detect_hardware_profile`](src/llm.py) automatically inspects available GPU count and VRAM:
- **`local_16gb` (1 × RTX 5060 Ti 16GB VRAM):** `tensor_parallel_size=1`, `gpu_memory_utilization=0.88`, `max_model_len=8192`, `max_num_seqs=8`.
- **`server_64gb` (2 × RTX 5090 64GB VRAM):** `tensor_parallel_size=1` (preserving 100% floating-point parity with local AWQ inference), `gpu_memory_utilization=0.90`, `max_model_len=16384`, `max_num_seqs=64`.

## 3. Quick Start

Linux/SSH setup and inference on `List_distinct_query.txt`: [SSH_INFERENCE.md](SSH_INFERENCE.md).

```bash
# 1. Run unit tests (Evaluator, Temporal/Lunar Calendar, In-Memory DuckDB Ingestion, SQL Guard)
PYTHONPATH=. pytest -v

# 2. Download <=15B AWQ model weights into models/
python3 scripts/download_models.py --repo-id Qwen/Qwen2.5-Coder-14B-Instruct-AWQ

# 3. Run local evaluation on training split
PYTHONPATH=. python3 scripts/evaluate_train.py --limit 100

# 3b. Hard-case list (../data/datamate/list_distinct_query.txt, train ids with gold answers)
PYTHONPATH=. python3 scripts/eval_hard.py --mode llm                     # full run (GPU)
PYTHONPATH=. python3 scripts/eval_hard.py --mode replay \
    --replay-logs outputs/train_eval/logs                                # no GPU: old LLM outputs through current code
PYTHONPATH=. python3 scripts/eval_hard.py --mode score --submission outputs/hard_eval/submission.jsonl

# 4. Official Docker entrypoint (/data -> /result/submission.jsonl)
./predict.sh /data /result
```

## 4. ReAct Data Tool Contract

The planner operates only through the dedicated data tools in [`src/tools.py`](src/tools.py):
document/table inspection, row previews and value search, filtering, column selection, distinct keys,
aggregation/counting, derived columns, sorting, and slicing. Transformations return a question-scoped
`ref_id` for subsequent operations; the final answer is formatted from a result reference, not generated
as an unsupported free-form value. The LLM infers time intent from the original question; no date
phrases or ranges are extracted or precomputed. `as_of_date` is provided only as the question's current-time
anchor. The exact argument names and operator rules are defined in
[`src/planner.py`](src/planner.py).
