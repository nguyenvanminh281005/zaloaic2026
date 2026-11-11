"""Per-sample agent runs from a review report, replayed call by call on ToolEnv, for the local viewer's agent tab."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts.asr_viewer import diff_segments
from src.data import audio_path, category, load_catalog, load_samples, load_transcripts, open_env, tool_specs, user_audios
from src.scorer import match_pairs, sample_score

SECTIONS = {"2": "dev", "3": "unseen", "4": "asr", "5": "public"}
_SECTION = re.compile(r"^(\d)\. ")
_KIND = re.compile(r"^--- (.+?) \((\d+) mẫu")
_ENTRY = re.compile(r"^\[((?:train|public)_\d+)\]\s*(.*)$")
_FIELD = re.compile(r"^   (lịch sử|nói|nghe|gold|model|chuẩn|ASR|base)\s*:\s?(.*)$")
_SCORE = re.compile(r"điểm (\d\.\d\d)(?: -> (\d\.\d\d))?")
_CALL = re.compile(r"\s*([A-Za-z_][\w.]*)")
_DECODER = json.JSONDecoder()
GOLD_RUN = "Ground truth (đáp án BTC)"
CLEAN_RUN = "Agent · nghe câu chuẩn"
ASR_RUN = "Agent · nghe ASR PhoWhisper-medium FT"
NO_ASR_RUN = {
    "dev": "Review chỉ ghi lời gọi khi chạy với ASR ở các mẫu ASR làm tụt điểm. Mẫu này với ASR không thấp điểm hơn, nhưng không có lời gọi cụ thể.",
    "unseen": "Review không chạy agent với ASR trên unseen_apps (chỉ chạy với câu chuẩn).",
}


def parse_calls(text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Calls written as `name{json} ; name{json}`: (calls, whether the whole line parsed). "(không gọi gì)" is no call."""
    text = text.strip()
    if not text or text.startswith("(không gọi gì)"):
        return [], True
    calls, pos = [], 0
    while pos < len(text):
        name = _CALL.match(text, pos)
        if not name:
            return calls, False
        try:
            arguments, end = _DECODER.raw_decode(text, name.end())
        except ValueError:
            return calls, False
        calls.append({"name": name.group(1), "arguments": arguments})
        rest = re.match(r"\s*(;|$)", text[end:])
        if not rest:
            return calls, False
        pos = end + rest.end()
    return calls, True


def parse_review(path: Path) -> List[Dict[str, Any]]:
    """One entry per `[sample_id]` block: section, error kind, header text and its `field: value` lines."""
    entries: List[Dict[str, Any]] = []
    section = kind = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if _SECTION.match(line):
            section = SECTIONS.get(line[0])
            kind = None
        elif _KIND.match(line):
            kind = _KIND.match(line).group(1)
        elif section and _ENTRY.match(line):
            sample_id, header = _ENTRY.match(line).groups()
            entries.append({"id": sample_id, "section": section, "kind": kind or "", "header": header, "fields": {}})
        elif entries and entries[-1]["section"] == section and _FIELD.match(line):
            key, value = _FIELD.match(line).groups()
            entries[-1]["fields"][key] = value
    return entries


def replay_steps(root: Path, split: str, sample_id: str, calls: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """Each call's result on a fresh session, then the session's state hash."""
    env = open_env(root, split, sample_id)
    results = [env.call(c["name"], c.get("arguments") or {}) for c in calls]
    return results, env.get_state_hash()


def _arg_diff(pred: Dict[str, Any], gold: Dict[str, Any]) -> List[Dict[str, Any]]:
    p, g = pred.get("arguments") or {}, gold.get("arguments") or {}
    return [{"key": k, "model": p.get(k), "gold": g.get(k)} for k in sorted(set(p) | set(g)) if p.get(k) != g.get(k)]


def run_view(name: str, calls: List[Dict[str, Any]], complete: bool, results: List[Dict[str, Any]], pairs: Dict[int, int], gold: List[Dict[str, Any]], score: Optional[float], hash_ok: Optional[bool], review_score: Optional[float]) -> Dict[str, Any]:
    """A run as steps: call, ToolEnv result, the gold call it matches, and for an unmatched call the argument differences to the nearest gold call of the same tool."""
    free_gold = [j for j in range(len(gold)) if j not in pairs.values()]
    steps = []
    for i, (call, result) in enumerate(zip(calls, results)):
        step = {"call": call, "result": result, "match": pairs.get(i)}
        if step["match"] is None and gold:
            same = [j for j in free_gold if gold[j]["name"] == call["name"]]
            if same:
                nearest = min(same, key=lambda j: len(_arg_diff(call, gold[j])))
                step["nearest"], step["diff"] = nearest, _arg_diff(call, gold[nearest])
        steps.append(step)
    return {"name": name, "steps": steps, "complete": complete, "score": score, "hash_ok": hash_ok, "review_score": review_score}


def align_rows(n_gold: int, runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Table rows: one per gold step holding the calls of each run that match it (or differ only in arguments), plus rows for extra calls placed after the run's previous call."""
    rows = [{"gold": j, "cells": [[] for _ in runs]} for j in range(n_gold)]
    for r, run in enumerate(runs):
        last = -1
        for i, step in enumerate(run["steps"]):
            target = step["match"] if step["match"] is not None else step.get("nearest")
            if target is None:
                last += 1
                rows.insert(last, {"gold": None, "cells": [[] for _ in runs]})
            else:
                last = next(k for k, row in enumerate(rows) if row["gold"] == target)
            rows[last]["cells"][r].append(i)
    return rows


def _turns(sample: Dict[str, Any], clip_index: Dict[str, int], texts: List[Tuple[str, Dict[str, str]]], labelled: bool) -> List[Dict[str, Any]]:
    turns = []
    for turn in sample.get("history", []) + [{"role": "user", "audio": sample["audio"], "audio_text": sample.get("audio_text"), "final": True}]:
        if turn["role"] != "user":
            turns.append({"role": "assistant", "text": turn.get("text", ""), "calls": turn.get("tool_calls") or [], "results": turn.get("tool_results") or []})
            continue
        reference = turn.get("audio_text") if labelled else None
        asr = []
        for name, table in texts:
            hyp = table.get(turn["audio"])
            if hyp is None:
                continue
            segments, errors, words = diff_segments(reference, hyp) if reference else ([{"t": hyp, "k": "gap"}], 0, 0)
            asr.append({"name": name, "segments": segments, "wer": round(100 * errors / words, 1) if words else None})
        turns.append({"role": "user", "final": bool(turn.get("final")), "audio": clip_index[turn["audio"]], "reference": reference, "asr": asr})
    return turns


def _context(sample: Dict[str, Any]) -> Dict[str, Any]:
    ctx = sample.get("context", {})
    profile = ctx.get("user_profile", {})
    return {"time": ctx.get("current_time"), "name": profile.get("name"), "home": profile.get("home_address"), "work": profile.get("work_address"), "city": profile.get("city"), "apps": sorted(ctx.get("installed_apps", {}))}


def _register(audios: Sequence[str], root: Path, split: str, paths: List[Path], clip_index: Dict[str, int]) -> None:
    for audio in audios:
        if audio not in clip_index:
            clip_index[audio] = len(paths)
            paths.append(audio_path(root, split, audio))


def build_train(root: Path, entries: List[Dict[str, Any]], asr_specs: List[str], paths: List[Path]) -> List[Dict[str, Any]]:
    """Labelled samples of the review (dev, unseen, ASR sections): gold run plus each model run, replayed and rescored."""
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        if e["section"] != "public":
            by_id.setdefault(e["id"], []).append(e)
    samples = {s["id"]: s for s in load_samples(root, "train", list(by_id))}
    specs = tool_specs(load_catalog(root, "train"))
    texts = [(spec.split("=", 1)[0], load_transcripts(Path(spec.split("=", 1)[1]))) for spec in asr_specs if Path(spec.split("=", 1)[1]).is_file()]
    clip_index: Dict[str, int] = {}
    out = []
    for sample_id, group in by_id.items():
        sample = samples[sample_id]
        _register(user_audios(sample), root, "train", paths, clip_index)
        gold = sample["label"]["tool_calls"]
        gold_results, gold_hash = replay_steps(root, "train", sample_id, gold)
        runs = {}
        for e in group:
            scores = [float(x) for x in _SCORE.search(e["header"]).groups() if x] if _SCORE.search(e["header"]) else []
            for key, label, score in (("model", CLEAN_RUN, scores[:1]), ("chuẩn", CLEAN_RUN, scores[:1]), ("ASR", ASR_RUN, scores[1:2])):
                if key not in e["fields"] or label in runs:
                    continue
                calls, complete = parse_calls(e["fields"][key])
                results, state_hash = replay_steps(root, "train", sample_id, calls)
                pairs = match_pairs(calls, gold, specs)
                hash_ok = state_hash == gold_hash
                runs[label] = run_view(label, calls, complete, results, pairs, gold, sample_score(calls, gold, hash_ok, specs)[0], hash_ok, score[0] if score else None)
        if ASR_RUN not in runs:
            runs[ASR_RUN] = run_view(ASR_RUN, [], True, [], {}, [], None, None, None)
            runs[ASR_RUN]["missing"] = NO_ASR_RUN["unseen" if all(e["section"] == "unseen" for e in group) else "dev"]
        gold_run = run_view(GOLD_RUN, gold, True, gold_results, {}, [], None, None, None)
        model_runs = [runs[CLEAN_RUN], runs[ASR_RUN]]
        out.append({
            "id": sample_id,
            "split": "train",
            "sections": [e["section"] for e in group],
            "kinds": [{"section": e["section"], "kind": e["kind"]} for e in group],
            "category": category(sample),
            "context": _context(sample),
            "turns": _turns(sample, clip_index, texts, True),
            "runs": [gold_run] + model_runs,
            "rows": align_rows(len(gold), model_runs),
            "asr_trained": all(e["section"] == "unseen" for e in group),
        })
    return out


def build_public(root: Path, entries: List[Dict[str, Any]], asr_specs: Sequence[str], paths: List[Path]) -> List[Dict[str, Any]]:
    """Unlabelled public samples of the review: the calls as written (no replay: public_test ships its own zaic_tools)."""
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        if e["section"] == "public":
            by_id.setdefault(e["id"], []).append(e)
    if not by_id:
        return []
    samples = {s["id"]: s for s in load_samples(root, "public_test", list(by_id))}
    texts = [(spec.split("=", 1)[0], load_transcripts(Path(spec.split("=", 1)[1]))) for spec in asr_specs if Path(spec.split("=", 1)[1]).is_file()]
    clip_index: Dict[str, int] = {}
    out = []
    for sample_id, group in by_id.items():
        sample = samples[sample_id]
        _register(user_audios(sample), root, "public_test", paths, clip_index)
        fields: Dict[str, str] = {}
        for e in group:
            fields = {**e["fields"], **fields}
        runs, new_tools = [], None
        for key, label in (("model", "Model"), ("base", "Model gốc (base)")):
            if key not in fields:
                continue
            line, _, tools = fields[key].partition("  |  tool mới đã cài:")
            calls, complete = parse_calls(line)
            run = run_view(label, calls, complete, [{} for _ in calls], {}, [], None, None, None)
            run["raw"] = line.strip()
            runs.append(run)
            if tools.strip() and tools.strip() != "-":
                new_tools = tools.strip()
        if "model" not in fields:
            runs.insert(0, run_view("Model", [], True, [], {}, [], None, None, None))
        width = max([len(r["steps"]) for r in runs] + [0])
        out.append({
            "id": sample_id,
            "split": "public_test",
            "sections": ["public"],
            "kinds": [{"section": "public", "kind": e["kind"]} for e in group],
            "category": None,
            "note": group[0]["header"],
            "new_tools": new_tools,
            "context": _context(sample),
            "turns": _turns(sample, clip_index, texts, False),
            "runs": runs,
            "rows": [{"gold": None, "cells": [[i] if i < len(r["steps"]) else [] for r in runs]} for i in range(width)],
        })
    return out
