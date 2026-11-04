"""Predict exactly the selected questions; references are read only for post-run scoring.

Use python -m scripts.predict_209 --prepare-only before spending GPU time.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
QID = r"q_[0-9a-f]{12}"


def read_selected_ids(path, expected_count=209):
    ids = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"): continue
        bracket = re.match(rf"^(?:\d+[.)]\s*)?\[({QID})\](?:\s|$)", line)
        if bracket:
            # Never harvest an ID accidentally embedded in the question text.
            ids.append(bracket.group(1))
        elif re.fullmatch(rf"{QID}(?:[\s,;]+{QID})*", line):
            ids.extend(re.findall(QID, line))
        else:
            raise ValueError(f"Malformed ID entry at {path}:{number}")
    duplicate = [qid for qid, count in Counter(ids).items() if count > 1]
    if duplicate: raise ValueError(f"Duplicate selected IDs: {duplicate[:5]}")
    if not ids: raise ValueError("Selected ID list is empty")
    if len(ids) != expected_count:
        raise ValueError(f"Expected {expected_count} selected IDs, got {len(ids)}; change --expected-count only for an intentional alternate set")
    return ids


def read_records(path):
    records = {}
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip(): continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise ValueError(f"Record without string id at {path}:{number}")
            if row["id"] in records: raise ValueError(f"Duplicate record ID at {path}:{number}: {row['id']}")
            records[row["id"]] = row
    return records


def find_data_dir(explicit=None):
    candidates = [Path(explicit)] if explicit else [ROOT / "train/train", ROOT.parent / "data/datamate/train", ROOT / "train"]
    for candidate in candidates:
        if (candidate / "questions.jsonl").is_file() and (candidate / "data").is_dir(): return candidate.resolve()
    raise ValueError("Dataset not found. Pass --data-dir with questions.jsonl, rulebook.md and data/<business_id>/ (calendar.csv optional).")


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_selection(data_dir, ids_path, *, expected_count=209, limit=None):
    data_dir = find_data_dir(data_dir)
    if not (data_dir / "rulebook.md").is_file(): raise ValueError(f"Missing {data_dir / 'rulebook.md'}")
    ids_path = Path(ids_path).resolve()
    ids = read_selected_ids(ids_path, expected_count)
    records = read_records(data_dir / "questions.jsonl")
    unknown = set(ids) - records.keys()
    if unknown: raise ValueError(f"Unknown selected question IDs: {sorted(unknown)[:10]}")
    if limit is not None and not 1 <= limit <= len(ids): raise ValueError(f"--limit must be within 1..{len(ids)}")
    chosen = ids[:limit] if limit else ids
    questions = []
    for qid in chosen:
        row = records[qid]
        if not isinstance(row.get("question"), str) or not row["question"].strip(): raise ValueError(f"Question text missing: {qid}")
        business = row.get("business_id")
        if not isinstance(business, str) or Path(business).name != business or "/" in business or "\\" in business or business in (".", ".."):
            raise ValueError(f"Invalid business_id: {qid}")
        path = (data_dir / "data" / business).resolve()
        if path.parent != (data_dir / "data").resolve() or not path.is_dir(): raise ValueError(f"Missing/out-of-scope business directory: {business}")
        # Explicit allowlist: no answer/alias/other train-only metadata reaches inference.
        questions.append({name: row.get(name) for name in ("id", "business_id", "question", "as_of_date")})
    return {"data_dir": str(data_dir), "ids_file": str(ids_path), "ids_sha256": digest(ids_path),
            "questions_sha256": digest(data_dir / "questions.jsonl"), "full_selected_count": len(ids),
            "run_count": len(chosen), "question_ids": chosen,
            "business_count": len({q["business_id"] for q in questions}),
            "source_questions": questions, "answers_used_for_inference": False}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def persist_plan(output, selection, config):
    output = Path(output)
    if (output / "submission.jsonl").exists(): raise ValueError(f"Submission already exists: {output}; choose a new --output-dir")
    if not Path(config).is_file(): raise ValueError(f"Config missing: {config}")
    manifest = {k: v for k, v in selection.items() if k != "source_questions"}
    manifest.update(config_path=str(Path(config).resolve()), config_sha256=digest(config), tool_mode="data_agent")
    existing = output / "run_manifest.json"
    if existing.is_file() and json.loads(existing.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing output plan differs from this selection/config; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    write_json(existing, manifest)
    (output / "selected_ids.txt").write_text("\n".join(selection["question_ids"]) + "\n", encoding="utf-8")
    with (output / "selected_questions.jsonl").open("w", encoding="utf-8") as handle:
        for question in selection["source_questions"]: handle.write(json.dumps(question, ensure_ascii=False) + "\n")
    # Snapshot config alone, never the environment/HF_TOKEN.
    (output / "run_config.yaml").write_text(Path(config).read_text(encoding="utf-8"), encoding="utf-8")
    return manifest


@contextmanager
def run_lock(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run.lock"
    try:
        with path.open("x", encoding="utf-8") as handle: handle.write(str(os.getpid()) + "\n")
    except FileExistsError:
        raise ValueError(f"Run directory is locked: {path}; use a different directory or inspect the recorded PID") from None
    try: yield
    finally: path.unlink()


def summarize_submission(submission, wanted):
    predictions = read_records(submission)
    unexpected = predictions.keys() - set(wanted)
    if unexpected: raise ValueError(f"Unexpected submission IDs: {sorted(unexpected)[:5]}")
    missing = set(wanted) - predictions.keys()
    types = Counter(row.get("type", "missing_type") for row in predictions.values())
    return {"requested_count": len(wanted), "prediction_count": len(predictions), "missing_ids": sorted(missing),
            "complete": not missing, "prediction_types": dict(types)}, predictions


def score_selected(submission, references, wanted):
    from src.evaluator import score_single_prediction
    summary, predictions = summarize_submission(submission, wanted)
    gold = read_records(references)
    absent = set(wanted) - gold.keys()
    if absent: raise ValueError(f"Reference answers missing selected IDs: {sorted(absent)[:5]}")
    counts, cases, points = Counter(), [], 0
    for qid in wanted:
        outcome, value = score_single_prediction(predictions.get(qid), gold[qid])
        counts[outcome] += 1; points += value
        cases.append({"id": qid, "outcome": outcome})
    return {**summary, "scored_count": len(wanted), "correct": counts["correct"], "wrong": counts["wrong"],
            "abstain": counts["abstain"], "pa_score": points / len(wanted), "cases": cases}


def execution_diagnostics(output, wanted):
    errors, no_trace, tool_errors = {}, [], 0
    for qid in wanted:
        path = Path(output) / "logs" / f"{qid}.json"
        if not path.is_file(): continue
        log = json.loads(path.read_text(encoding="utf-8"))
        if log.get("error") or log.get("status") in ("missing_biz_dir", "abstain_business_error"):
            errors[qid] = log.get("error") or log["status"]
        turns = log.get("turns") or []
        if not turns: no_trace.append(qid)
        tool_errors += sum(isinstance(t.get("observation"), dict) and t["observation"].get("ok") is False for t in turns)
    return {"execution_errors": errors, "tool_error_count": tool_errors, "no_tool_trace_ids": no_trace}


def run_predictions(selection, output, config_path):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import yaml
    from scripts.inference_preflight import check_environment, check_model, configuration
    from src.llm import LocalLLMEngine
    from src.main import run_pipeline
    cfg, model = configuration(config_path)
    if cfg.get("tool_mode", "data_agent") != "data_agent": raise ValueError("This launcher requires tool_mode: data_agent")
    if os.environ.get("DATAMATE_ALLOW_DRY_RUN", "").lower() in ("1", "true", "yes"):
        raise ValueError("Disable DATAMATE_ALLOW_DRY_RUN for a real prediction run")
    check_environment("data_agent")
    check_model(cfg, model)
    cfg["model_path"] = str(model)
    # Resolve local adapters explicitly; an existing SQL/Python LoRA is never selected by default.
    effective_lora = os.environ.get("DATAMATE_LORA_PATH") or cfg.get("lora_path")
    cfg["lora_path"] = effective_lora
    if effective_lora and not Path(effective_lora).is_dir(): raise ValueError(f"Explicit LoRA directory missing: {effective_lora}")
    engine = LocalLLMEngine(model_path=str(model), lora_path=effective_lora,
                            declared_params=int(cfg.get("declared_params", 14_770_000_000)),
                            override_profile=os.environ.get("DATAMATE_HW_PROFILE") or cfg.get("hardware_profile"), seed=int(cfg.get("seed", 42)))
    if engine.backend != "vllm": raise RuntimeError(f"Expected vLLM, got {engine.backend}; inspect startup failure instead of reporting a fallback/dry run as GPU inference")
    write_json(output / "runtime.json", {"backend": engine.backend, "model_path": str(model), "lora_path": str(effective_lora) if effective_lora else None,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "hardware_profile": vars(engine.hw),
               "started_at_utc": datetime.now(timezone.utc).isoformat()})
    # Write effective config for reproducibility. run_pipeline reads questions only,
    # never answers.jsonl; explicit IDs select precisely this set, including smoke limits.
    effective_config = output / "effective_config.yaml"
    effective_config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return run_pipeline(data_dir=Path(selection["data_dir"]), result_dir=output, config_path=effective_config,
                        question_ids=selection["question_ids"], llm_engine=engine)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ids", type=Path, default=ROOT / "209_cau_hoi.txt")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data-agent-server.yaml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-count", type=int, default=209)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--score-only", action="store_true")
    parser.add_argument("--no-score", action="store_true")
    args = parser.parse_args(argv)
    if args.score_only and (args.output_dir is None or args.no_score): parser.error("--score-only requires --output-dir and cannot use --no-score")
    selection = prepare_selection(args.data_dir, args.ids, expected_count=args.expected_count, limit=args.limit)
    output = (args.output_dir or ROOT / "outputs" / ("data_agent_209_" + datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")).resolve()
    print(f"Selected {selection['run_count']}/{selection['full_selected_count']} IDs across {selection['business_count']} businesses", flush=True)
    print(f"Data: {selection['data_dir']}\nOutput: {output}", flush=True)
    if args.score_only:
        manifest_path = output / "run_manifest.json"
        if not manifest_path.is_file(): raise ValueError("Missing run_manifest.json in --output-dir")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["questions_sha256"] != selection["questions_sha256"] or manifest["data_dir"] != selection["data_dir"]:
            raise ValueError("Scoring dataset differs from the original run manifest")
        # Use exactly the original run selection, also for smoke runs.
        wanted = manifest["question_ids"]
        if not set(wanted) <= set(selection["question_ids"]): raise ValueError("Scoring selection does not contain the original run IDs")
        report = score_selected(output / "submission.jsonl", Path(selection["data_dir"]) / "answers.jsonl", wanted)
        write_json(output / "score.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False), flush=True)
        return 0 if report["complete"] else 1
    with run_lock(output):
        persist_plan(output, selection, args.config)
        if args.prepare_only:
            print("Selection verified. No model loaded; no answers read.", flush=True)
            return 0
        submission = run_predictions(selection, output, args.config)
        summary, _ = summarize_submission(submission, selection["question_ids"])
        summary.update(execution_diagnostics(output, selection["question_ids"]))
        references = Path(selection["data_dir"]) / "answers.jsonl"
        if not args.no_score and references.is_file():
            report = score_selected(submission, references, selection["question_ids"])
            write_json(output / "score.json", report)
            summary.update({k: report[k] for k in ("correct", "wrong", "abstain", "pa_score")})
        else: summary["scoring"] = "disabled" if args.no_score else "no answers.jsonl; predictions preserved"
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if not summary["complete"]: raise ValueError("Incomplete submission; missing IDs are reported, not silently dropped")
        if summary["execution_errors"]: raise RuntimeError("Question execution errors were recorded; see summary.json and per-question logs")
    return 0


if __name__ == "__main__":
    try: raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"predict_209 failed: {exc}") from exc
