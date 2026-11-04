"""Evaluate the agent on a fixed list of train question ids (default: the hard-case list).

Modes
  llm     run the full pipeline with the configured model (needs the GPU)
  replay  no GPU: re-feed the raw LLM outputs saved in an earlier run's logs, turn by turn, through the CURRENT
          code (question normalization, periods, tool compiler, guards, auto-repairs, answer formatting).
          Shows what the code changes alone fix; a question that needs more turns than were logged abstains.
  score   only re-score an existing submission.jsonl

Examples
  PYTHONPATH=. python3 scripts/eval_hard.py --mode llm
  PYTHONPATH=. python3 scripts/eval_hard.py --mode replay --replay-logs outputs/train_eval/logs
  PYTHONPATH=. python3 scripts/eval_hard.py --mode score --submission outputs/train_eval/submission.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

from src.evaluator import score_single_prediction
from src.question_normalizer import fold_question

_ID_RE = re.compile(r"q_[0-9a-f]{12}")
_QID_IN_PROMPT_RE = re.compile(r"ID câu hỏi:\*\*\s*`(q_[0-9a-f]{12})`")

# topic of a question (accent-folded, normalized text) -> used for the per-topic breakdown only
_TOPICS = [
    ("cong_no", r"\bno\b|cong no"),
    ("giao_hang", r"\b(dot|chuyen|luot|lan) (giao|hang)\b|cho giao"),
    ("theo_ngay", r"ngay nao|may ngay|bao nhieu ngay|nhung ngay"),
    ("hang_e", r"\bbi e\b|\be\b|khong ban duoc"),
    ("ton_kho", r"\bton\b|trong kho|het hang"),
    ("nhap_hang", r"\bnhap\b"),
    ("tang_giam", r"tang|giam|so voi|cung ky|thay doi|chenh"),
    ("ti_le", r"%|phan tram|ti le|ty le|ti trong"),
    ("nhom", r"\bnhom\b"),
    ("khach", r"\bkhach\b"),
]


def read_ids(path: Path) -> List[str]:
    """Ids separated by commas / dots / spaces / newlines; an id broken across a line is re-joined."""
    text = re.sub(r"\s+", "", path.read_text(encoding="utf-8"))
    return list(dict.fromkeys(_ID_RE.findall(text)))


def topic_of(question: str) -> str:
    q = fold_question(question)
    for name, pat in _TOPICS:
        if re.search(pat, q):
            return name
    return "khac"


class ReplayEngine:
    """Stand-in for LocalLLMEngine: answers each question's turns with the raw outputs of an earlier run."""

    backend = "replay"

    def __init__(self, logs_dir: Path, ids: Sequence[str]) -> None:
        self.hw = SimpleNamespace(profile_name="replay", gpu_count=0, vram_gb_per_gpu=0.0, max_num_seqs=64)
        self.raws: Dict[str, List[Optional[str]]] = {}
        for qid in ids:
            p = logs_dir / f"{qid}.json"
            if p.exists():
                log = json.loads(p.read_text(encoding="utf-8"))
                records = log.get("tool_calls") or log.get("turns") or []
                self.raws[qid] = [t.get("raw_output") for t in records]
        self.used: Dict[str, int] = defaultdict(int)

    def generate_structured_batch(self, messages_batch: Sequence[Sequence[Dict[str, str]]], *_: Any, **__: Any) -> List[Optional[str]]:
        out: List[Optional[str]] = []
        for msgs in messages_batch:
            m = next((_QID_IN_PROMPT_RE.search(x["content"]) for x in msgs if x["role"] == "user"
                      and _QID_IN_PROMPT_RE.search(x["content"])), None)
            qid = m.group(1) if m else ""
            if not qid:
                for message in msgs:
                    match = re.search(r"QUESTION_ID:\s*(q_[0-9a-f]{12})", message["content"])
                    if match:
                        qid = match.group(1)
                        break
            seq = self.raws.get(qid, [])
            i = self.used[qid]
            self.used[qid] += 1
            # out of logged turns: an empty object ends the question as a failed attempt (-> abstain)
            out.append(seq[i] if i < len(seq) else "{}")
        return out


def score(sub_path: Path, ref_path: Path, questions_path: Path, ids: Sequence[str], show: int) -> None:
    gold = {json.loads(l)["id"]: json.loads(l) for l in ref_path.open(encoding="utf-8") if l.strip()}
    qs = {json.loads(l)["id"]: json.loads(l) for l in questions_path.open(encoding="utf-8") if l.strip()}
    preds = {json.loads(l)["id"]: json.loads(l) for l in sub_path.open(encoding="utf-8") if l.strip()}
    wanted = [i for i in ids if i in preds]
    total = Counter()
    by_topic: Dict[str, Counter] = defaultdict(Counter)
    bad: List[tuple] = []
    for qid in wanted:
        outcome, _ = score_single_prediction(preds[qid], gold[qid])
        total[outcome] += 1
        t = topic_of(qs[qid]["question"])
        by_topic[t][outcome] += 1
        if outcome != "correct":
            bad.append((outcome, qid, t, qs[qid]["question"], preds[qid].get("answer"), gold[qid].get("answer")))
    n = len(wanted)
    pa = (total["correct"] - total["wrong"]) / n if n else 0.0
    print("=" * 72)
    print(f"Câu chấm: {n}/{len(ids)}  correct={total['correct']}  wrong={total['wrong']}  abstain={total['abstain']}  PA={pa:.4f}")
    print("-" * 72)
    for t, c in sorted(by_topic.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {t:<10} n={sum(c.values()):<4} correct={c['correct']:<4} wrong={c['wrong']:<4} abstain={c['abstain']}")
    print("-" * 72)
    for outcome, qid, t, q, p, g in sorted(bad, key=lambda x: (x[0] != "wrong", x[2]))[:show]:
        print(f"[{outcome}] {qid} ({t}) {q}\n    pred={str(p)[:80]}  gold={str(g)[:80]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("llm", "replay", "score"), default="llm")
    ap.add_argument("--ids", type=Path, default=Path("../data/datamate/list_distinct_query.txt"))
    ap.add_argument("--train-dir", type=Path, default=Path("../data/datamate/train"))
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    ap.add_argument("--replay-logs", type=Path, default=Path("outputs/train_eval/logs"))
    ap.add_argument("--submission", type=Path, default=None, help="score mode: submission to score")
    ap.add_argument("--show", type=int, default=60, help="how many wrong / abstained questions to print")
    args = ap.parse_args()

    ids = read_ids(args.ids)
    print(f"[eval_hard] {len(ids)} ids from {args.ids}")
    if args.mode == "score":
        sub = args.submission or Path("outputs/hard_eval/submission.jsonl")
    else:
        from src.main import run_pipeline

        out_dir = args.output_dir or Path("outputs/hard_eval" if args.mode == "llm" else "outputs/hard_replay")
        engine = None
        run_ids: Sequence[str] = ids
        if args.mode == "replay":
            engine = ReplayEngine(args.replay_logs, ids)
            run_ids = [i for i in ids if i in engine.raws]
            print(f"[eval_hard] replaying {len(run_ids)} questions that have logs in {args.replay_logs}")
        sub = run_pipeline(
            data_dir=args.train_dir, result_dir=out_dir, config_path=args.config, question_ids=run_ids, llm_engine=engine
        )
    score(sub, args.train_dir / "answers.jsonl", args.train_dir / "questions.jsonl", ids, args.show)


if __name__ == "__main__":
    main()
