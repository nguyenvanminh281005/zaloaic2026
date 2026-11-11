from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, load_transcripts, read_ids, user_audios

_WORD = re.compile(r"\w+")
DEFAULT_ASR = [
    "PhoWhisper gốc=outputs/transcripts/train__vinai__PhoWhisper-medium.jsonl",
    "PhoWhisper fine-tune=outputs/transcripts/train__phowhisper-ft.jsonl",
]
OPENAI_ASR = [  # shown once they cover every clip
    "OpenAI gpt-4o-transcribe=outputs/transcripts/train__openai-api__gpt-4o-transcribe.jsonl",
    "OpenAI gpt-transcribe=outputs/transcripts/train__openai-api__gpt-transcribe.jsonl",
    "Qwen3-ASR-0.6B=outputs/kaggle/results/qwen3-asr-0.6b.jsonl",
    "Qwen3-ASR-1.7B=outputs/kaggle/results/qwen3-asr-1.7b.jsonl",
    "Nemotron 3.5 ASR=outputs/kaggle/results/nemotron-3.5-asr.jsonl",
    "PhoWhisper-large gốc=outputs/kaggle/results/phowhisper-large.jsonl",
    "Parakeet-CTC-0.6B=outputs/kaggle/results/parakeet-ctc-0.6b.jsonl",
    "PhoWhisper-large fine-tune=outputs/kaggle/results/phowhisper-large-ft.jsonl",
    "F2DM1_tta7=outputs/dev__F2DM1_tta7.jsonl",
]
PAGE = Path(__file__).with_name("asr_viewer.html")
AGENT_PAGE = Path(__file__).with_name("agent_viewer.html")
PUBLIC_ASR = [  # first = what the agent heard; the /public tab diffs every other model against the last one
    "PhoWhisper-medium FT (agent đã nghe bản này)=outputs/transcripts/public_test__phowhisper-ft.jsonl",
    "PhoWhisper-medium gốc=outputs/transcripts/public_test__vinai__PhoWhisper-medium.jsonl",
    "Whisper-large-v3-turbo=outputs/transcripts/public_test__openai__whisper-large-v3-turbo.jsonl",
    "avg_D_M1_tta=outputs/public_test__avg_D_M1_tta.jsonl",
]
AGENT_ASR = ["PhoWhisper-medium FT (agent đã nghe bản này)=outputs/transcripts/train__phowhisper-ft.jsonl", "PhoWhisper-large FT=outputs/kaggle/results/phowhisper-large-ft.jsonl"]


def align(ref: List[str], hyp: List[str]) -> List[Tuple[str, int, int]]:
    """Word alignment with the same costs as WER: (op, ref index, hyp index), op in ok | sub | del | ins."""
    n, m = len(ref), len(hyp)
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][0] = i
    for j in range(m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dist[i][j] = min(dist[i - 1][j] + 1, dist[i][j - 1] + 1, dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops = []
    i, j = n, m
    while i or j:
        if i and j and dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and dist[i][j] == dist[i - 1][j] + 1:
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            ops.append(("ins", -1, j - 1))
            j -= 1
    return ops[::-1]


def diff_segments(ref_text: str, hyp_text: str) -> Tuple[List[Dict[str, str]], int, int]:
    """Hypothesis text cut into marked pieces, words missing from it included: (segments, word errors, reference words)."""
    hyp_text = unicodedata.normalize("NFC", hyp_text or "")
    ref_words = _WORD.findall(unicodedata.normalize("NFC", ref_text or ""))
    hyp_spans = list(_WORD.finditer(hyp_text))
    ops = align([w.lower() for w in ref_words], [m.group().lower() for m in hyp_spans])
    segments: List[Dict[str, str]] = []
    pos = 0
    errors = 0
    for op, i, j in ops:
        errors += op != "ok"
        if op == "del":
            if segments:
                segments.append({"t": " ", "k": "gap"})
            segments.append({"t": ref_words[i], "k": "del"})
            continue
        span = hyp_spans[j]
        if span.start() > pos:
            segments.append({"t": hyp_text[pos : span.start()], "k": "gap"})
        segment = {"t": span.group(), "k": op}
        if op == "sub":
            segment["r"] = ref_words[i]
        segments.append(segment)
        pos = span.end()
    if pos < len(hyp_text):
        segments.append({"t": hyp_text[pos:], "k": "gap"})
    return segments, errors, len(ref_words)


def build_data(root: Path, ids_file: Path, asr_specs: List[str]) -> Tuple[Dict[str, Any], List[Path]]:
    samples = load_samples(root, "train", read_ids(ids_file))
    gold = gold_transcripts(samples)
    models = [(spec.split("=", 1)[0], load_transcripts(Path(spec.split("=", 1)[1]))) for spec in asr_specs]
    clips, paths = [], []
    totals = [[0, 0] for _ in models]
    for sample in samples:
        for audio in user_audios(sample):
            results = []
            for k, (name, texts) in enumerate(models):
                if audio not in texts:
                    raise SystemExit(f"{name}: no transcript for {audio}")
                segments, errors, words = diff_segments(gold[audio], texts[audio])
                totals[k][0] += errors
                totals[k][1] += words
                results.append({"segments": segments, "errors": errors, "wer": round(100 * errors / max(words, 1), 1), "text": texts[audio]})
            clips.append({"index": len(paths), "sample": sample["id"], "clip": Path(audio).name, "turn": "final" if audio == sample["audio"] else "history", "words": len(_WORD.findall(gold[audio])), "reference": gold[audio], "results": results})
            paths.append(audio_path(root, "train", audio))
    meta = [{"name": name, "wer": round(100 * e / max(w, 1), 2), "errors": e} for (name, _), (e, w) in zip(models, totals)]
    return {"models": meta, "clips": clips}, paths


def build_public_data(root: Path, asr_specs: List[str], paths: List[Path]) -> Dict[str, Any]:
    """Unlabelled public_test: no gold, so every model is diffed against the last one (a reference, not the answer)."""
    models = [(spec.split("=", 1)[0], load_transcripts(Path(spec.split("=", 1)[1]))) for spec in asr_specs if Path(spec.split("=", 1)[1]).is_file()]
    if len(models) < 2:
        return {"models": [], "clips": []}
    (ref_name, ref), others = models[-1], models[:-1]
    clips = []
    totals = [[0, 0] for _ in others]
    for sample in load_samples(root, "public_test"):
        for audio in user_audios(sample):
            if audio not in ref or any(audio not in texts for _, texts in others):
                continue
            results = []
            for k, (_, texts) in enumerate(others):
                segments, errors, words = diff_segments(ref[audio], texts[audio])
                totals[k][0] += errors
                totals[k][1] += words
                results.append({"segments": segments, "errors": errors, "wer": round(100 * errors / max(words, 1), 1), "text": texts[audio]})
            clips.append({"index": len(paths), "sample": sample["id"], "clip": Path(audio).name, "turn": "final" if audio == sample["audio"] else "history", "words": len(_WORD.findall(ref[audio])), "reference": ref[audio], "results": results})
            paths.append(audio_path(root, "public_test", audio))
    meta = [{"name": name, "wer": round(100 * e / max(w, 1), 2), "errors": e} for (name, _), (e, w) in zip(others, totals)]
    return {"models": meta, "clips": clips, "reference_name": ref_name}


def default_specs(root: Path, ids_file: Path) -> List[str]:
    """Baseline, then the OpenAI benchmark when complete, then the fine-tuned model: labels compare the last with the first."""
    audios = {a for s in load_samples(root, "train", read_ids(ids_file)) for a in user_audios(s)}
    def complete(spec: str) -> bool:
        path = Path(spec.split("=", 1)[1])
        return path.is_file() and audios <= set(load_transcripts(path))
    return [DEFAULT_ASR[0], *filter(complete, OPENAI_ASR), DEFAULT_ASR[1]]


def write_csv(data: Dict[str, Any], path: Path) -> None:
    """One row per clip, worst last-model WER first; per model: errors, WER and text."""
    names = [m["name"] for m in data["models"]]
    fields = ["clip", "sample", "turn", "ref_words", "reference"] + [f"{k} {n}" for n in names for k in ("errors", "wer", "asr")]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for clip in sorted(data["clips"], key=lambda c: -c["results"][-1]["wer"]):
            row = {"clip": clip["clip"], "sample": clip["sample"], "turn": clip["turn"], "ref_words": clip["words"], "reference": clip["reference"]}
            for name, result in zip(names, clip["results"]):
                row.update({f"errors {name}": result["errors"], f"wer {name}": result["wer"], f"asr {name}": result["text"]})
            writer.writerow(row)


def make_handler(data_json: bytes, paths: List[Path], agent_json: bytes = b"", public_json: bytes = b"") -> type:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200, extra: Dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_audio(self, index: int) -> None:
            body = paths[index].read_bytes()
            size = len(body)
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if match and (match.group(1) or match.group(2)):
                if match.group(1):
                    first = int(match.group(1))
                    last = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
                else:
                    first, last = max(size - int(match.group(2)), 0), size - 1
                if first > last:
                    self._send(b"", "audio/wav", 416, {"Content-Range": f"bytes */{size}"})
                    return
                self._send(body[first : last + 1], "audio/wav", 206, {"Accept-Ranges": "bytes", "Content-Range": f"bytes {first}-{last}/{size}"})
                return
            self._send(body, "audio/wav", 200, {"Accept-Ranges": "bytes"})

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0]
            try:
                if route == "/":
                    self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
                elif route == "/api/data":
                    self._send(data_json, "application/json; charset=utf-8")
                elif route == "/public":
                    self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
                elif route == "/api/public":
                    self._send(public_json or b'{"models": [], "clips": []}', "application/json; charset=utf-8")
                elif route == "/agent":
                    self._send(AGENT_PAGE.read_bytes(), "text/html; charset=utf-8")
                elif route == "/api/agent":
                    self._send(agent_json or b'{"samples": []}', "application/json; charset=utf-8")
                elif re.fullmatch(r"/audio/\d+", route) and int(route.rsplit("/", 1)[1]) < len(paths):
                    self._send_audio(int(route.rsplit("/", 1)[1]))
                else:
                    self._send(b"not found", "text/plain", 404)
            except (BrokenPipeError, ConnectionError):  # the browser dropped the request, e.g. when seeking
                pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local web page comparing ASR outputs word by word, with each clip's audio")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--ids", type=Path, default=Path("splits/dev.txt"), help="Labelled train samples to show")
    parser.add_argument("--asr", nargs="+", default=None, help="ASR results as name=transcripts.jsonl, baseline first (default: every complete result)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--csv", type=Path, default=None, help="Write the comparison to this CSV and exit instead of serving the page")
    parser.add_argument("--review", type=Path, default=Path("outputs/reports/review_best_lam0.75.txt"), help="Review report whose agent runs the /agent tab shows")
    parser.add_argument("--public-asr", nargs="+", default=PUBLIC_ASR, help="Public transcripts as name=transcripts.jsonl: the first is what the agent heard, the last is the /public tab's reference")
    args = parser.parse_args()

    data, paths = build_data(args.root, args.ids, args.asr or default_specs(args.root, args.ids))
    print(f"{len(paths)} clips: " + " · ".join(f"{m['name']} WER {m['wer']}%" for m in data["models"]))
    if args.csv:
        write_csv(data, args.csv)
        print(f"Wrote {args.csv}")
        return
    agent_json = b""
    if args.review.is_file():
        from scripts.agent_review import build_public, build_train, parse_review

        entries = parse_review(args.review)
        samples = build_train(args.root, entries, AGENT_ASR, paths) + build_public(args.root, entries, [args.public_asr[0], args.public_asr[-1]], paths)
        agent_json = json.dumps({"review": args.review.name, "samples": samples}, ensure_ascii=False).encode("utf-8")
        print(f"{args.review.name}: {len(samples)} mẫu cho tab agent")
    public = build_public_data(args.root, args.public_asr, paths)
    if public["clips"]:
        print(f"public_test {len(public['clips'])} clips so với {public['reference_name']}: " + " · ".join(f"{m['name']} khác {m['wer']}%" for m in public["models"]))
    handler = make_handler(json.dumps(data, ensure_ascii=False).encode("utf-8"), paths, agent_json, json.dumps(public, ensure_ascii=False).encode("utf-8"))
    print(f"Mở http://127.0.0.1:{args.port} (ASR), http://127.0.0.1:{args.port}/public (ASR public) hoặc http://127.0.0.1:{args.port}/agent (từng bước agent). Ctrl+C để tắt.", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
