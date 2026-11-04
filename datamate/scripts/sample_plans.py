"""Draw several independent agent plans per train question with random decoding settings and classify them.

Question this answers: are wrong / abstained answers a *model* problem (plans that do not even run: bad JSON,
unknown columns, impossible joins, guard rejections) or a *planning* problem (plans that run and pass every
gate but compute the wrong thing)?

    python scripts/sample_plans.py --limit 50 --samples 5 --max-retries 1          # run + analyze
    python scripts/sample_plans.py --analyze-only --out-dir outputs/sample_plans   # re-analyze a finished run

Each (pass, question) gets its own decoding config drawn deterministically from (seed, pass, question id):
temperature in [0.3, 1.0], top_p in [0.8, 1.0], top_k in {20, 50, -1}. Pass `greedy` (temperature 0) is the
reference the pipeline normally submits. Outputs: <out-dir>/<pass>/{submission.jsonl,logs/}, sampling.json,
plans.jsonl (one classified row per plan) and report.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.evaluator import score_single_prediction  # noqa: E402
from src.ingest import ingest_business  # noqa: E402
from src.llm import LocalLLMEngine  # noqa: E402
from src.main import process_business_questions  # noqa: E402
from src.code_agent import process_code_agent_questions  # noqa: E402
from src.rulebook_index import RulebookIndex  # noqa: E402
from src.rules import load_rulebook_text  # noqa: E402
from src.schema import build_schema_profile  # noqa: E402
from src.temporal import SolarLunarCalendar  # noqa: E402

_QID_RE = re.compile(r"ID câu hỏi:\*\* `([^`]+)`")


class SamplingEngine:
    """Wraps LocalLLMEngine: every call samples with the config of the question being answered."""

    def __init__(self, base: LocalLLMEngine, pass_name: str, seed: int) -> None:
        self.base, self.pass_name, self.seed = base, pass_name, seed
        self.hw, self.backend = base.hw, base.backend
        self.configs: Dict[str, Dict[str, Any]] = {}

    def config_for(self, qid: str) -> Dict[str, Any]:
        if qid not in self.configs:
            if self.pass_name == "greedy":
                cfg: Dict[str, Any] = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "seed": self.seed}
            else:
                rng = random.Random(f"{self.seed}|{self.pass_name}|{qid}")
                cfg = {
                    "temperature": round(rng.uniform(0.3, 1.0), 2),
                    "top_p": round(rng.uniform(0.8, 1.0), 2),
                    "top_k": rng.choice([20, 50, -1]),
                    "seed": rng.randrange(1, 2**31 - 1),
                }
            self.configs[qid] = cfg
        return self.configs[qid]

    def generate_structured_batch(self, messages_batch: Sequence[List[Dict[str, str]]], schema_cls: Any, max_tokens: int = 1024):
        cfgs = []
        for msgs in messages_batch:
            m = _QID_RE.search(msgs[1]["content"]) if len(msgs) > 1 else None
            if m is None and len(msgs) > 1:
                m = re.search(r"QUESTION_ID:\s*(\S+)", msgs[1]["content"])
            cfgs.append(self.config_for(m.group(1) if m else "?"))
        return self.base.generate_structured_batch(messages_batch, schema_cls, max_tokens=max_tokens, sampling=cfgs)


# ---------------------------------------------------------------------------------------------- classify
_COLUMN_JOIN = ("không có trong", "cần ghi rõ", "Không tìm được cột khoá", "bị nhân", "không phải bảng hay step", "chưa được định nghĩa")


def _turn_category(turn: Dict[str, Any]) -> Optional[str]:
    """Category of one answering turn, None for a lookup-only turn."""
    if "result" in turn and "tool" in turn:
        result = turn['result']
        if result.get('ok'):
            return 'accepted' if turn['tool'] == 'submit_answer' else None
        return 'result_shape' if turn['tool'] == 'submit_answer' else 'exec_sql' if turn['tool'] == 'execute_sql' else 'exec_other'
    if turn.get('error') and 'errors' not in turn:
        return 'parse_fail'
    errors = turn.get("errors") or []
    if not errors:
        return "accepted" if turn.get("formatted") else None
    if any("Output không phải JSON" in e for e in errors):
        return "parse_fail"
    step_errs = [e for e in errors if e.startswith("step ")]
    if step_errs:
        if any("KHÔNG có trong cột" in e for e in step_errs):
            return "exec_bad_value"
        if any(k in e for e in step_errs for k in _COLUMN_JOIN):
            return "exec_column_join"
        if any("DuckDB lỗi" in e for e in step_errs):
            return "exec_sql"
        return "exec_other"
    if any(e.startswith("Nguồn đáp án") or "answer_source" in e for e in errors):
        return "result_shape"
    if any(e.startswith("Kết quả = 0") for e in errors):
        return "zero_result"
    return "guard_rejected"


def _answer_key(pred: Optional[Dict[str, Any]]) -> Optional[str]:
    if not pred or pred.get("type") in (None, "abstain"):
        return None

    def norm(v: Any) -> Any:
        if isinstance(v, float):
            return round(v, 2)
        if isinstance(v, list):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        if isinstance(v, str):
            return v.strip().lower()
        return v

    return json.dumps([pred.get("type"), norm(pred.get("answer"))], ensure_ascii=False, sort_keys=True)


def analyze(out_dir: Path, refs: Dict[str, Dict[str, Any]], passes: List[str]) -> Dict[str, Any]:
    sampling = json.loads((out_dir / "sampling.json").read_text()) if (out_dir / "sampling.json").exists() else {}
    rows: List[Dict[str, Any]] = []
    for p in passes:
        for qid, ref in refs.items():
            lp = out_dir / p / "logs" / f"{qid}.json"
            if not lp.exists():
                continue
            log = json.loads(lp.read_text(encoding="utf-8"))
            cats = [c for c in (_turn_category(t) for t in (log.get("tool_calls") or log.get("turns", []))) if c]
            pred = log.get("final_answer")
            outcome, _ = score_single_prediction(pred, ref)
            first_ok = cats[:1] == ["accepted"]
            rows.append(
                {
                    "pass": p,
                    "id": qid,
                    "business_id": log.get("business_id"),
                    "ref_type": ref.get("type"),
                    "sampling": sampling.get(p, {}).get(qid),
                    "first_turn": cats[0] if cats else "no_answer_turn",
                    "turn_categories": cats,
                    "status": log.get("status"),
                    "final_outcome": outcome,
                    # a plan that ran and passed every gate on its first try, judged on its own
                    "first_plan_outcome": (outcome if first_ok else "failed"),
                    "answer_key": _answer_key(pred),
                }
            )
    (out_dir / "plans.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    sampled = [r for r in rows if r["pass"] != "greedy"]
    report: Dict[str, Any] = {"questions": len(refs), "plans": len(sampled)}

    def dist(key: str, rs: List[Dict[str, Any]]) -> Dict[str, Any]:
        c = Counter(r[key] for r in rs)
        n = max(len(rs), 1)
        return {k: {"n": v, "pct": round(100 * v / n, 1)} for k, v in c.most_common()}

    report["first_turn_category"] = dist("first_turn", sampled)
    report["first_plan_outcome"] = dist("first_plan_outcome", sampled)
    report["final_outcome"] = dist("final_outcome", sampled)
    accepted = [r for r in sampled if r["first_turn"] == "accepted"]
    report["accepted_first_plans"] = {
        "n": len(accepted),
        "correct": sum(r["final_outcome"] == "correct" for r in accepted),
        "wrong": sum(r["final_outcome"] == "wrong" for r in accepted),
    }

    # Decoding settings vs plan failure
    def bucket(r: Dict[str, Any]) -> Dict[str, str]:
        s = r["sampling"] or {}
        t = s.get("temperature", 0)
        return {
            "temperature": "0.3-0.55" if t < 0.55 else ("0.55-0.8" if t < 0.8 else "0.8-1.0"),
            "top_p": "<0.9" if s.get("top_p", 1) < 0.9 else ">=0.9",
            "top_k": str(s.get("top_k")),
        }

    by_param: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for param in ("temperature", "top_p", "top_k"):
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in sampled:
            groups[bucket(r)[param]].append(r)
        by_param[param] = {
            g: {
                "plans": len(rs),
                "first_turn_failed_pct": round(100 * sum(r["first_turn"] != "accepted" for r in rs) / len(rs), 1),
                "accepted_but_wrong_pct": round(
                    100 * sum(r["first_turn"] == "accepted" and r["final_outcome"] == "wrong" for r in rs) / len(rs), 1
                ),
                "final_correct_pct": round(100 * sum(r["final_outcome"] == "correct" for r in rs) / len(rs), 1),
            }
            for g, rs in sorted(groups.items())
        }
    report["by_sampling_param"] = by_param

    # Per question: pass@k, agreement, majority vote at each threshold
    per_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in sampled:
        per_q[r["id"]].append(r)
    k = max((len(v) for v in per_q.values()), default=0)
    report["pass_at_k"] = {
        "k": k,
        "any_correct": sum(any(r["final_outcome"] == "correct" for r in v) for v in per_q.values()),
        "all_correct": sum(all(r["final_outcome"] == "correct" for r in v) for v in per_q.values()),
        "none_answered": sum(all(r["answer_key"] is None for r in v) for v in per_q.values()),
    }
    votes: Dict[str, Any] = {}
    for thr in range(1, k + 1):
        c = w = a = 0
        for qid, v in per_q.items():
            keys = Counter(r["answer_key"] for r in v if r["answer_key"])
            if not keys or keys.most_common(1)[0][1] < thr:
                a += 1
                continue
            best = keys.most_common(1)[0][0]
            outcome = next(r["final_outcome"] for r in v if r["answer_key"] == best)
            c += outcome == "correct"
            w += outcome == "wrong"
            a += outcome not in ("correct", "wrong")
        votes[f">={thr}/{k}"] = {"correct": c, "wrong": w, "abstain": a, "pa": round((c - w) / max(len(per_q), 1), 4)}
    report["majority_vote"] = votes
    greedy = [r for r in rows if r["pass"] == "greedy"]
    if greedy:
        c = sum(r["final_outcome"] == "correct" for r in greedy)
        w = sum(r["final_outcome"] == "wrong" for r in greedy)
        report["greedy"] = {"correct": c, "wrong": w, "abstain": len(greedy) - c - w, "pa": round((c - w) / len(greedy), 4)}

    report["per_question"] = {
        qid: {
            "ref_type": v[0]["ref_type"],
            "outcomes": [r["final_outcome"] for r in v],
            "first_turns": [r["first_turn"] for r in v],
            "distinct_answers": len({r["answer_key"] for r in v if r["answer_key"]}),
        }
        for qid, v in sorted(per_q.items())
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def print_report(rep: Dict[str, Any]) -> None:
    print("\n================ SAMPLE PLANS REPORT ================")
    print(f"questions={rep['questions']} sampled plans={rep['plans']}")
    for key in ("first_turn_category", "first_plan_outcome", "final_outcome"):
        print(f"\n{key}:")
        for k, v in rep[key].items():
            print(f"  {k:<18} {v['n']:>4}  {v['pct']:>5}%")
    print(f"\naccepted first plans: {rep['accepted_first_plans']}")
    print(f"pass@k: {rep['pass_at_k']}")
    if "greedy" in rep:
        print(f"greedy reference: {rep['greedy']}")
    print("majority vote (answer only if the top answer has >= thr votes):")
    for thr, v in rep["majority_vote"].items():
        print(f"  {thr:<7} {v}")
    print("\nby sampling param:")
    for param, groups in rep["by_sampling_param"].items():
        for g, v in groups.items():
            print(f"  {param:<11} {g:<9} {v}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("../data/datamate/train"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/sample_plans"))
    ap.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-greedy", action="store_true", help="skip the greedy reference pass")
    ap.add_argument("--tool-mode", choices=["code_agent"], default="code_agent", help="Current SQL/Python agent")
    ap.add_argument("--no-lora", action="store_true", help="base model only (the LoRA was trained on the query format)")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    questions = [json.loads(l) for l in (args.data_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = questions[args.offset : args.offset + args.limit]
    all_refs = {
        json.loads(l)["id"]: json.loads(l)
        for l in (args.data_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    refs = {q["id"]: all_refs[q["id"]] for q in questions if q["id"] in all_refs}
    passes = ([] if args.no_greedy else ["greedy"]) + [f"s{i}" for i in range(1, args.samples + 1)]

    if not args.analyze_only:
        cfg = yaml.safe_load(args.config.read_text()) if args.config.exists() else {}
        rulebook_text = load_rulebook_text(args.data_dir / "rulebook.md")
        rule_index = RulebookIndex(rulebook_text) if rulebook_text else None
        cal_path = args.data_dir / "calendar.csv"
        cal = SolarLunarCalendar(cal_path) if cal_path.exists() else None
        engine = LocalLLMEngine(
            model_path=cfg.get("model_path"),
            lora_path=None if args.no_lora else cfg.get("lora_path"),
            declared_params=int(cfg.get("declared_params", 14_770_000_000)),
            override_profile=cfg.get("hardware_profile"),
            seed=args.seed,
        )
        print(f"[sample_plans] backend={engine.backend} profile={engine.hw.profile_name} passes={passes}")
        wrappers = {p: SamplingEngine(engine, p, args.seed) for p in passes}
        by_biz: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for q in questions:
            by_biz[q["business_id"]].append(q)
        fhs = {}
        for p in passes:
            (args.out_dir / p / "logs").mkdir(parents=True, exist_ok=True)
            fhs[p] = (args.out_dir / p / "submission.jsonl").open("w", encoding="utf-8")
        t0 = time.perf_counter()
        try:
            for biz in sorted(by_biz):
                db = ingest_business(args.data_dir / "data" / biz)
                profile = build_schema_profile(db)
                qs = sorted(by_biz[biz], key=lambda x: x["id"])
                for p in passes:
                    process_code_agent_questions(
                        db=db,
                        questions=qs,
                        llm_engine=wrappers[p],
                        submission_fh=fhs[p],
                        logs_dir=args.out_dir / p / "logs",
                        data_dir=args.data_dir,
                        config=cfg,
                    )
                    fhs[p].flush()
                db.close()
                print(f"[sample_plans] {biz}: {len(qs)} questions x {len(passes)} passes ({time.perf_counter() - t0:.0f}s)")
        finally:
            for fh in fhs.values():
                fh.close()
        (args.out_dir / "sampling.json").write_text(
            json.dumps({p: w.configs for p, w in wrappers.items()}, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    print_report(analyze(args.out_dir, refs, passes))


if __name__ == "__main__":
    main()
