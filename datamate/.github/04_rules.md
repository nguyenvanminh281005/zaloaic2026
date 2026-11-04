# DataMate — Competition Rules

## 1. Competition Rounds

The competition consists of **two leaderboard rounds**, followed by final evaluation through the organizers' Docker re-run.

| Stage | Description | Evaluation |
|---|---|---|
| **Round 1 — Public Test** | Teams develop their solutions, run inference on the public test set, and upload `submission.jsonl`. | Scores appear on the public leaderboard and serve as references during development. |
| **Final Solution Submission** | Teams submit their finalized solution as a Docker image before the solution deadline, following the organizers' separate Docker guidelines. | The organizers mount the test set at `/data` and collect predictions from `/result/submission.jsonl`. |
| **Round 2 — Private Test** | After solutions are submitted and frozen, the organizers release the private test set. Teams run their frozen solutions and upload `submission.jsonl`. | Final rankings are determined by the organizers' Docker re-run (Rule 8). |

### Important Notes

- **Public leaderboard scores are for reference only** and do not determine the final ranking.
- Solutions must be **frozen before the private test phase**.
- The final score is determined by the organizers' execution of the submitted Docker image.
- The Docker image must follow the separate official Docker guidelines.

---

## 2. Technical Requirements

Every solution must satisfy all the following requirements.

### Rule 1 — Team Eligibility

Teams and eligibility must comply with the general regulations of **Zalo AI Challenge 2026**.

### Rule 2 — Models and Parameter Limits

Teams may use any model whose weights were publicly released **before 1 October 2026**, provided its license permits such use.

Fine-tuning is allowed.

**Model requirements:**

| Requirement | Specification |
|---|---|
| Model release date | Before **1 October 2026** |
| Model license | Must permit the intended use |
| Fine-tuning | Allowed |
| Maximum total parameters | **15 billion (15B)** |
| Quantization | Any quantization method is allowed |
| Model declaration | All models used must be declared in the solution `README.md` |

The **15B parameter limit applies to the combined total of all models used during inference**, including:

- Language models (LLMs).
- Embedding models.
- Rerankers.
- Classifiers.
- Other models used during inference.

**Important constraints:**

- The parameter limit applies regardless of whether the models are loaded simultaneously or sequentially.
- For Mixture-of-Experts (MoE) models, **all parameters are counted**, not only the activated parameters.
- Quantization reduces memory usage but does not reduce the number of parameters counted toward the 15B limit.

### Rule 3 — No External Services

All inference must run **fully offline inside the submitted Docker image**.

The following are prohibited:

- Commercial LLM API calls.
- Downloading models or other resources during inference.
- External network requests of any kind.

The organizers will run the Docker image with **networking disabled**.

Therefore, all required models, dependencies, and resources must be available locally inside the container.

### Rule 4 — No Human in the Loop

All answers must be generated automatically by the submitted system.

The following are prohibited:

- Manual intervention during inference.
- Hard-coding answers.
- Implementing logic keyed on question identifiers.
- Implementing logic keyed on business identifiers.

The system must generalize to unseen questions and businesses.

### Rule 5 — Code Execution

The agent is allowed to generate and execute code inside the Docker container.

Code execution is **expected but not mandatory**.

**Filesystem constraints:**

| Path | Access | Purpose |
|---|---|---|
| `/data` | Read-only | Mounted competition dataset |
| Other writable locations | Subject to container configuration | Temporary files and intermediate results |
| `/result` | Output | Submission files and execution logs |

The system must not attempt to modify the mounted `/data` directory.

### Rule 6 — Data Usage

**Allowed data sources:**

- Official training data provided by the organizers.
- Self-generated synthetic data.
- Publicly available datasets.
- Publicly available models, subject to Rule 2.

**Prohibited activities:**

- Training on public test data.
- Training on private test data.
- Collecting answers to test questions by any means.

All training and development must comply with these restrictions.

---

## 3. Compute and Runtime Requirements

### Rule 7 — Compute Reference

The organizers will verify submitted solutions using the following hardware:

| Component | Specification |
|---|---|
| GPU | **2 × NVIDIA RTX 5090** |
| GPU VRAM | 32 GB per GPU |
| Total GPU VRAM | **64 GB** |
| System RAM | **512 GB** |
| Maximum inference time | **6 hours** |
| Runtime scope | Entire private test set |
| Model loading time | Included in the 6-hour limit |
| CUDA requirement | CUDA ≥ 12.8 |
| Framework compatibility | Matching PyTorch/vLLM build for Blackwell GPUs |

**Important:** The separate Docker guidelines specify the required base image.

### Runtime Constraints

The submitted solution must process the entire private test set within:

\[
T_{\text{total}} \leq 6 \text{ hours}
\]

where:

\[
T_{\text{total}}
=
T_{\text{model loading}}
+
T_{\text{inference}}
+
T_{\text{other processing}}
\]

For approximately 500 private test questions, the 6-hour limit corresponds to an average budget of:

\[
\frac{6 \times 3600}{500}
=
43.2 \text{ seconds/question}
\]

**Note:** This is an illustrative average based on the approximate private test size, not an official per-question time limit. The actual constraint applies to the total execution time.

---

## 4. Final Scoring and Reproducibility

### Rule 8 — Final Score and Reproducibility

The **final competition score** is determined by the organizers' re-run of the submitted Docker image on the private test set.

The `submission.jsonl` uploaded during the private test phase determines only:

1. The provisional private leaderboard.
2. Which teams are selected for re-run.

The organizers' re-run score is the official final score.

### 4.1. Reproducibility Requirement

Solutions must produce sufficiently consistent results between the team's uploaded predictions and the organizers' re-run.

A solution is considered reproducible when:

\[
\boxed{
\left|
PA_{\text{uploaded}}
-
PA_{\text{re-run}}
\right|
\leq 0.03
}
\]

where:

- \(PA_{\text{uploaded}}\): Penalized Accuracy of the team's uploaded submission.
- \(PA_{\text{re-run}}\): Penalized Accuracy obtained from the organizers' Docker re-run.

The maximum permitted absolute difference is **0.03**.

### 4.2. Reproducibility Violations

If:

\[
\left|
PA_{\text{uploaded}}
-
PA_{\text{re-run}}
\right|
> 0.03
\]

the organizers may:

1. Examine the execution logs produced by the Docker image.
2. Run the Docker image one additional time.
3. Request additional information from the team.

**If the difference cannot be explained, the entry will be disqualified.**

### 4.3. Timeout and Early Termination

If the organizers' re-run:

- Exceeds the 6-hour time limit specified in Rule 7, or
- Terminates before processing the entire test set,

only the answers already written to:

```text
/result/submission.jsonl
```

before termination will be scored.

All remaining unanswered questions will be treated as **abstain**.

---

## 5. Key Constraints Summary

| Category | Requirement |
|---|---|
| Competition | Zalo AI Challenge 2026 — DataMate |
| Evaluation rounds | Public test and private test |
| Final submission | Docker image |
| Final ranking | Organizers' private-test Docker re-run |
| Model release cutoff | Before 1 October 2026 |
| Maximum model parameters | 15B total across all inference models |
| MoE parameter counting | All parameters, including inactive experts |
| Quantization | Allowed |
| Fine-tuning | Allowed |
| External APIs | Prohibited |
| Internet access during inference | Disabled |
| Human intervention | Prohibited |
| Hard-coded answers | Prohibited |
| Code generation and execution | Allowed |
| Test data for training | Prohibited |
| Reference hardware | 2 × RTX 5090, 512 GB RAM |
| Maximum runtime | 6 hours, including model loading |
| Reproducibility tolerance | \(\lvert PA_{\text{uploaded}}-PA_{\text{re-run}}\rvert \leq 0.03\) |
| Timeout behavior | Completed answers are scored; remaining questions count as abstain |

---

## 6. Related Documentation

- [Description](01_description.md) — Task overview, inputs, and outputs.
- [Evaluation](02_evaluation.md) — Scoring metric and answer matching.
- [Data](03_data.md) — Dataset structure, splits, and business rules.
- [Submission Guidance](05_submission_guidance.md) — Docker packaging and submission instructions.

> **Note:** This document is a reformatted version of the official competition rules. The official rules and separate Docker guidelines remain authoritative.