# Verification evidence

## Server scripts update

Added an isolated data-agent installer, a 209-ID prediction launcher, a CPU-only
prepare/score path and a server config with no legacy LoRA by default. The old
launcher no longer overwrites CUDA_VISIBLE_DEVICES. New runner checks every
selected ID before GPU work, keeps source/selection/config manifests, refuses
submission overwrite and concurrent writers, requires a real vLLM backend and
scores the entire requested ID set after prediction only.

Actual dataset preparation succeeded: 209 unique IDs across 28 businesses.
`test_server_209.py`: 13 passed, including shell syntax/help, no-answer preparation,
selection/smoke dispatch, duplicate/unknown IDs, locks, missing-prediction scoring
and execution diagnostics. Five shell dependencies are LF and pass Bash syntax
checks. The full relevant local set now has 76 passed and the same 2 dependency
skips. See [server runbook](DATA_AGENT_SERVER.md).

No Linux dependency installation, model download or actual GPU inference has
been performed from this Windows workspace. Server preflight and a 3-question
smoke run are provided before the full selected set. There is no new PA claim.

## Prompt/input update (same date)

The current inference prompt is separated from source business definitions and
on-demand references. `test_data_prompting.py` adds 11 passing checks for typed
inputs without labels, null context, fixed output contract, source scopes,
reference retrieval through inspect_source, the optional execution-note envelope,
trace retention, repeated-failure prevention, malformed-envelope recovery and all
three synthetic traces replayed using newly generated result IDs.

Current combined result: **63 passed, 2 skipped** across prompt/input (11),
engine (37 including 2 skips), existing contract (13) and prompt budget (4).
Compile checks and targeted `git diff --check` pass. The same DuckDB/jsonschema
dependency skips and lack of a real-model evaluation still apply.

The examples execute 13, 19 and 18 actions respectively. Independently checked
fixture outputs are 2 qualifying out of 4 (50%), before/after 8 and 16 with delta
8, and buckets negative=(1,-5), zero=(1,0), positive=(2,163). These are synthetic
fixture results, not real-data predictions. The first fixture includes duplicate
event rows and an entity outside the denominator population; the second keeps
history before the requested period and a measure outside the chosen window;
the third includes two multi-row branches, future flows and a no-flow entity.

The `ecc:agent-self-evaluation` review remains 4/5 for accuracy/completeness:
executable fixtures and protocol checks pass, but native dependency integrations
and real-model plan selection are unverified. The main review improvement was
removing duplicate tool/flow content from the system prompt and moving synthetic
fixture execution to artifact generation rather than inference startup.

## Original engine verification

Date: 2026-11-03. Commands ran from `datamate/` using the available Codex runtime:

```powershell
$py = 'C:/Users/phuoc/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
& $py -m unittest discover -s tests -p test_data_engine.py -v
& $py -m unittest discover -s tests -p test_code_contract.py -v
& $py -m unittest discover -s tests -p test_prompt_budget.py -v
& $py -m compileall -q src scripts tests/test_data_engine.py
& $py -m scripts.export_data_contract
& $py -m scripts.audit_data_questions --questions train/train/questions.jsonl --review-list 209_cau_hoi.txt --output docs/data-agent-question-inventory.json
```

| Check | Observed result |
|---|---|
| New engine, schema validation, structured replay loop and adapters | 37 tests run: 35 passed, 2 skipped |
| Existing formatter/code contract regression suite | 13 passed |
| Existing prompt-budget regression suite | 4 passed |
| Total | 52 passed; 2 explicitly skipped |
| Compile source and scripts | Exit 0 |
| Export schema/descriptions/prompt | Exit 0; export drift test passed |
| Question inventory | 3,000 unique questions, 30 businesses; all have as_of_date |
| Supplied review list | 209 entries, all IDs found in questions; no answer file read |
| Calendar source smoke check | 1,461 records, 7 columns |
| git diff --check | Exit 0; unrelated existing line-ending warnings |

The skipped tests require native DuckDB and jsonschema. Those dependencies are
declared in requirements but unavailable in the readable Python runtime. The
normal venv executables and WSL were inaccessible, and package installation
could not obtain packages. The runtime engine validator has no jsonschema
dependency; actual JSON Schema interoperability and native DuckDB loading
remain checks to run in the normal project environment. A separate cursor
fixture verified the source adapter's conversions and allowlist logic.

No GPU/model run, full legacy test suite, or measured answer accuracy is claimed.
The actual model presentation classifier and structured decoder need a model
smoke test. Native source ingestion, full pipeline and Linux preflight should be
run with the project dependencies installed. The model adapter and submission
formatter were preserved; fixture tests exercised their public formatting
contract, plus a replay implementation of the existing generation interface.

## Question expressivity review

The 209 supplied review entries were read to check which general compositions
the new API needs. The complete 3,000-question JSONL was inventoried separately;
this is not a claim that every question was solved or classified automatically.
No question IDs, entity names, thresholds or training answers enter the engine,
schemas, prompt, or reference workflows.

| Pattern observed in the review set | General composition | Required evidence/definition |
|---|---|---|
| Period totals, filtered quantities, event counts | get_list → group_by | Valid-record rule, grain, period, unit |
| Count groups after an aggregate threshold | group_by → get_list → group_by | Group key, aggregate operation, question threshold |
| Group share, qualifying-group percentage, before/after percentage | Independent aggregate branches → one_to_one match → derive | Denominator population, formula, zero-denominator rule |
| Objects without qualifying activity | Scope previous/catalog population → anti match | Complete eligible population and activity definition |
| Ranked objects and top K with associated measures | group_by → sort_of_list → take_records → adjust_list → answer | Ranking metric, tie-breaking rule from rulebook |
| Period-by-period values and continuous trend | Aggregate periods → explicit calendar → window lag → derive/valid_list | Missing-period policy and exact expected periods |
| Balance at historical cutoff, age buckets | Filter each flow to cutoff → aggregate independently → match → derive | Opening balance, all flows, business balance/age definitions |
| Compare two event sources or select via one event and measure another | Independent branches, semi/anti or cardinality-checked match | Common grain, event-specific periods, conversion rules |
| Weighted averages and unit decomposition | Derive products/sums/division/modulo explicitly | Source-defined weights and per-object conversion factors |
| Date/holiday queries | inspect/load supplied calendar → get_list/date expressions | Supplied calendar and rulebook period definition |
| Unsupported subjective attributes or absent costs/history | answer unanswerable/ambiguous as evidence warrants | Actual attribute/cost/history data, never inferred definitions |

Generic transition and event-window flows are also included as forward-looking
compositions; fixtures prove the operations on small neutral data, without
claiming that every pattern occurs in the selected questions. Corrupted or
ambiguous question text remains a model interpretation issue; no question-specific
normalization or canned answer path was added.

## Self-evaluation

Applied skill: `ecc:agent-self-evaluation`. The implementation and tests support
the engine behavior; environment-dependent integration remains explicitly open.

| Axis | Score / 5 | Evidence and improvement |
|---|---|---|
| Accuracy | 4 | 52 passing checks; native DuckDB and external schema oracle still need execution |
| Completeness | 4 | All 15 tools, schema, prompt, 11 flows and default loop delivered; no real model/data run |
| Clarity | 4 | Operator semantics and submission mapping are explicit; reference guide is long |
| Actionability | 4 | Reproduction commands and exports provided; normal project dependencies/model are required for full inference |
| Conciseness | 4 | Final user summary can remain short; complete operator/reference documentation is necessarily larger |

Overall: 4.0/5. Next checks by impact: run the two skipped integrations; run a
small real-model batch with reference answers and inspect traces; benchmark
large range joins and define production memory/time limits. The assessment
should match a user's expectation that working fixture coverage is useful but
does not establish competition accuracy or production performance.
