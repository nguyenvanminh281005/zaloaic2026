"""LifeMate demo server: speak (or type) a Vietnamese request, watch the agent act on a simulated household.

Every visitor gets their own copy of the household (cookie session); the models are shared and run one request at a time.
Progress is streamed as server-sent events: transcript, each LLM step, each tool call with the apps it changed, the reply.
Local LLMs live in a GPU worker process (serve/gpu_pool.py) that is started on demand and stopped after --idle-minutes
without a request, giving the VRAM back; the ASR has its own worker (GPU, ~2 GB; CPU when the GPU is full); API backends
stay in-process.
The first --llm is the default. A local one is only loaded when the GPU has room for it; otherwise the request runs on the
first API backend and the page says so (the GPU is shared with training jobs).

  PYTHONPATH=. python serve/app.py --llm api=configs/api-nemotron-super-free.json gpu=configs/qwen3.5-4b-sft-demo.json
  PYTHONPATH=. python serve/app.py --replay serve/replay.json     # no model, no GPU: plays back runs recorded by serve/record.py
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import io
import json
import os
import queue
import re
import secrets
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from lifemate.agent import AgentConfig, ExampleBank, OptFilter
from lifemate.agent.backends import LLM, build_llm, load_llm_config
from lifemate.asr import read_wav
from lifemate.data import DEFAULT_ROOT, load_catalog, load_samples, tool_specs
from lifemate.pipeline import Conversation, VoiceAgent
from lifemate.tools.sandbox import World

from gpu_pool import ModelPool, RemoteASR, RemoteLLM  # noqa: E402  (serve/ is on sys.path when app.py runs)
from ratelimit import RateLimiter, client_ip, fmt_wait, parse_rules, visitor  # noqa: E402
from tts import PiperTTS  # noqa: E402

HERE = Path(__file__).parent
COOKIE = "lifemate_sid"
MAX_SESSIONS = 64
MAX_AUDIO_BYTES = 2_000_000  # ~60 s of 16 kHz mono PCM
MAX_TEXT = 400


def is_fatal(e: Exception) -> bool:
    text = f"{type(e).__name__}: {e}"
    return "EngineDead" in text or "out of memory" in text


_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")


def _shift_dates(obj: Any, delta: dt.timedelta) -> Any:
    if isinstance(obj, dict):
        return {k: _shift_dates(v, delta) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_shift_dates(v, delta) for v in obj]
    if isinstance(obj, str):
        return _DATE_RE.sub(lambda m: (dt.date.fromisoformat(m.group(1)) + delta).isoformat(), obj)
    return obj


def _sync_world_to_now(world: World, base_context: Dict[str, Any], base_state: Dict[str, Any]) -> None:
    base_dt = dt.datetime.fromisoformat(base_context["current_time"])
    tz = base_dt.tzinfo or dt.timezone(dt.timedelta(hours=7))
    now = dt.datetime.now(tz).replace(microsecond=0)
    delta = dt.timedelta(days=(now.date() - base_dt.date()).days)
    world.context = copy.deepcopy(base_context)
    world.context["current_time"] = now.isoformat()
    world.initial_state = _shift_dates(copy.deepcopy(base_state), delta)


class Session:
    def __init__(self, world_path: Path, root: Path, live_clock: bool = True):
        self.live_clock = live_clock
        self.world = World.load(world_path, root)
        self._base_context = copy.deepcopy(self.world.context)
        self._base_state = copy.deepcopy(self.world.initial_state)
        if self.live_clock:
            _sync_world_to_now(self.world, self._base_context, self._base_state)
            self.world.reset()
        self.conversation = Conversation()
        self.seen = time.time()
        self.lock = threading.Lock()

    def reset(self) -> None:
        if self.live_clock:
            _sync_world_to_now(self.world, self._base_context, self._base_state)
        self.world.reset()
        self.conversation = Conversation()


def sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


_YT_CACHE: Dict[str, Dict[str, str]] = {}
_SONG_REQ_RE = re.compile(
    r"(?:bật|mở|phát|nghe|tìm)\s+(?:giúp\s+(?:anh|em|mình|tôi)\s+)?(?:nhạc\s+youtube\s+|youtube\s+)?(?:bài\s+hát|bài|nhạc|ca\s+khúc)?\s*(.+)",
    re.IGNORECASE,
)
_MUSIC_CTRL_RE = re.compile(r"\b(tạm dừng|dừng|tắt|tiếp|chuyển bài|bài sau|bài trước|lùi|âm lượng)\b", re.IGNORECASE)


def _yt_search(query: str) -> Optional[Dict[str, str]]:
    query = " ".join((query or "").split())
    if not query:
        return None
    key_norm = norm(query)
    if key_norm in _YT_CACHE:
        return _YT_CACHE[key_norm]
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        return None
    params = urllib.parse.urlencode({
        "part": "snippet", "type": "video", "videoCategoryId": "10",
        "videoEmbeddable": "true", "maxResults": 1, "q": query, "key": api_key,
    })
    url = f"https://www.googleapis.com/youtube/v3/search?{params}"
    try:
        with urllib.request.urlopen(url, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    items = data.get("items") or []
    if not items:
        return None
    it = items[0]
    res = {
        "videoId": it["id"]["videoId"],
        "title": it["snippet"]["title"],
        "channel": it["snippet"]["channelTitle"],
    }
    _YT_CACHE[key_norm] = res
    return res


def _extract_song_query(user_text: str) -> str:
    if not user_text or _MUSIC_CTRL_RE.search(user_text):
        return ""
    m = _SONG_REQ_RE.search(user_text)
    if not m:
        return ""
    q = re.sub(r"\b(giúp\s+(?:anh|em|mình|tôi)|nhé|nha|đi|với|ạ|youtube|trên youtube)\b", " ", m.group(1), flags=re.IGNORECASE)
    q = re.sub(r'["“”\'?!.]', " ", q)
    q = " ".join(q.split())
    return q


def _matches_local_music(song_q: str, music_state: Dict[str, Any]) -> bool:
    nq = norm(song_q)
    if not nq:
        return False
    for t in music_state.get("tracks") or []:
        if norm(t.get("title", "")) in nq or nq in norm(t.get("title", "")):
            return True
    for p in music_state.get("playlists") or []:
        if norm(p.get("name", "")) in nq or nq in norm(p.get("name", "")):
            return True
    return False


def run_turn(agent: VoiceAgent, s: Session, text: Optional[str], audio: Optional[bytes], emit: Callable[[Dict[str, Any]], None]) -> None:
    """One request on a session's household: emits transcript, step, call (with the app states it changed), responding, done."""
    started = time.monotonic()
    before = s.world.state()
    last = before
    turn_calls: List[Dict[str, Any]] = []

    def on_event(event: Dict[str, Any]) -> None:
        nonlocal last
        if event["type"] == "call":
            turn_calls.append(event)
            now = s.world.state()
            changed = {app: now[app] for app in now if now[app] != last.get(app)}
            last = now
            event = {**event, "changed": changed}
        emit(event)

    if audio is not None:
        wav = read_wav(io.BytesIO(audio))
        if len(wav) < 1600:
            raise ValueError("bản ghi quá ngắn")
        turn = agent.handle_audio(wav, s.world.context, s.world.env(), s.conversation, on_event, respond=False)
    else:
        emit({"type": "transcript", "text": text, "seconds": 0.0})
        turn = agent.handle(text or "", s.world.context, s.world.env(), s.conversation, on_event, respond=False)
    emit({"type": "responding"})
    t0 = time.monotonic()
    after = s.world.state()
    music_state = after.get("music") or {}
    song_q = _extract_song_query(turn.text)
    music_related = any(str(c.get("name", "")).startswith("music.") or (c.get("name") == "sys.ask_missing_info" and str((c.get("arguments") or {}).get("tool_name", "")).startswith("music.")) for c in turn_calls)
    yt_res = None
    if song_q and (music_related or _SONG_REQ_RE.search(turn.text or "")) and not _matches_local_music(song_q, music_state):
        yt_res = _yt_search(song_q)
    if yt_res:
        emit({"type": "yt_play", **yt_res})
        turn.reply = f"Em đã tìm trên YouTube và đang phát “{yt_res['title']}” ạ!"
    else:
        turn.reply = agent.respond(turn.text, turn.result, s.world.context)
    r = turn.result
    emit({"type": "done", "reply": turn.reply, "final_text": r.final_text, "stop_reason": r.stop_reason, "steps": r.steps,
          "prompt_tokens": r.prompt_tokens, "tool_calls": r.tool_calls,
          "changed": [app for app in after if after[app] != before.get(app)],
          "timing": {"asr": round(turn.asr_seconds, 2), "agent": round(turn.agent_seconds, 2),
                     "reply": round(time.monotonic() - t0, 2), "total": round(time.monotonic() - started, 2)}})


class Sessions:
    """Per-visitor households (cookie), at most MAX_SESSIONS, least recently used dropped first."""

    live_clock: bool = True

    def __init__(self, world_path: Path, root: Path):
        self.world_path, self.root = world_path, root
        self.app_names = {a["id"]: a["name_vi"] for a in load_catalog(root, "train")["apps"]}
        self.sessions: "OrderedDict[str, Session]" = OrderedDict()

    def session(self, sid: Optional[str]) -> Tuple[str, Session]:
        if sid and sid in self.sessions:
            self.sessions.move_to_end(sid)
            s = self.sessions[sid]
        else:
            sid = secrets.token_urlsafe(16)
            s = self.sessions[sid] = Session(self.world_path, self.root, live_clock=self.live_clock)
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        s.seen = time.time()
        return sid, s

    def base_info(self, s: Session) -> Dict[str, Any]:
        ctx = s.world.context
        return {"user": ctx["user_profile"], "clock": ctx["current_time"], "timezone": ctx.get("timezone"),
                "apps": [{"id": a, "name": self.app_names.get(a, a)} for a in ctx["installed_apps"]], "state": s.world.state()}


# The competition filter drops optional arguments the train labels rarely pass (it gains points there), but in the demo it
# drops what the user asked for ("trả bằng ví", "vừa hút vừa lau"): off here, +2.6 on bench/demo_cases.py (91.85 -> 94.42).
DEMO_CONFIG = AgentConfig(opt_filter=0.0)


def demo_agent_parts(root: Path) -> tuple:
    specs = tool_specs(load_catalog(root, "train"))
    bank_samples = load_samples(root, "train")
    optf = OptFilter(bank_samples, specs, DEMO_CONFIG.opt_filter) if DEMO_CONFIG.opt_filter else None
    return specs, ExampleBank(bank_samples), optf


class Demo(Sessions):
    mode = "live"

    def __init__(self, backends: Dict[str, LLM], asr: Any, world_path: Path, root: Path, record: Optional[Path] = None,
                 pool: Optional[ModelPool] = None, asr_pool: Optional[ModelPool] = None):
        super().__init__(world_path, root)
        self.backends = backends
        self.pool = pool  # local LLMs (GPU)
        self.asr_pool = asr_pool
        self.fallback = next((n for n, llm in backends.items() if not isinstance(llm, RemoteLLM)), None)
        specs, bank, optf = demo_agent_parts(root)
        self.agents = {name: VoiceAgent(llm, specs, asr, DEMO_CONFIG, bank, optf) for name, llm in backends.items()}
        self.asr = asr
        self.record = record  # every finished request is appended here (JSON lines) with the visitor's IP and location
        self.record_lock = threading.Lock()
        self.gpu = threading.Lock()
        self.waiting = 0

    def info(self, s: Session) -> Dict[str, Any]:
        return {**self.base_info(s), "mode": self.mode, "backends": list(self.backends), "asr": self.asr is not None,
                "models": self.pool.status() if self.pool else None,
                "local_backends": [n for n, llm in self.backends.items() if isinstance(llm, RemoteLLM)],
                "backend_models": {n: getattr(llm, "model", n) for n, llm in self.backends.items()},
                "history": [{"text": t.text, "reply": t.reply or t.result.final_text, "calls": len(t.result.tool_calls)} for t in s.conversation.turns]}

    def run(self, s: Session, backend: str, text: Optional[str], audio: Optional[bytes],
            who: Optional[Dict[str, str]] = None) -> Iterator[str]:
        """The request as a stream of server-sent events; the worker thread holds the GPU lock while the models run."""
        events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        log: List[Dict[str, Any]] = []
        turn = len(s.conversation.turns)
        started = dt.datetime.now().astimezone().isoformat(timespec="seconds")

        def work() -> None:
            self.waiting += 1
            events.put({"type": "queued", "ahead": self.waiting - 1})
            try:
                with self.gpu, s.lock:
                    self.waiting -= 1
                    t0 = time.monotonic()

                    def emit(event: Dict[str, Any]) -> None:
                        log.append({**event, "t": round(time.monotonic() - t0, 3)})
                        events.put(event)

                    name = backend
                    local = isinstance(self.backends[name], RemoteLLM)
                    if local and self.pool and not self.pool.loaded:
                        room = self.pool.room(max_age=0)
                        if not room["available"] and self.fallback:  # the GPU is busy with something else: answer through the API
                            name, local = self.fallback, False
                            events.put({"type": "fallback", "to": name, **room})
                    for pool, what, needed in ((self.asr_pool, "asr", audio is not None), (self.pool, "llm", local)):
                        if pool and needed and not pool.loaded:  # stopped while idle: start it first
                            events.put({"type": "loading", "what": what, "expected_seconds": pool.last_load_seconds})
                            try:
                                pool.ensure()
                            except RuntimeError:
                                if what != "llm" or not self.fallback:
                                    raise
                                name = self.fallback  # e.g. out of memory: something took the GPU between the check and the load
                                events.put({"type": "fallback", "to": name, **pool.room(max_age=0)})
                                continue
                            events.put({"type": "loaded", "what": what, "seconds": pool.last_load_seconds, "device": pool.device})
                            t0 = time.monotonic()
                    run_turn(self.agents[name], s, text, audio, emit)
                    done = log[-1] if log and log[-1]["type"] == "done" else {}
                    if self.pool and ("EngineDead" in done.get("stop_reason", "") or "out of memory" in done.get("stop_reason", "")):
                        self.pool.unload("engine died")  # run_agent caught it; the next request starts a fresh worker
                    if self.record:
                        self.save(name, log, turn, started, who or {})
            except Exception as e:  # shown in the page; the server keeps running
                events.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
                if is_fatal(e) and self.pool:
                    self.pool.unload("engine died")
            finally:
                events.put(None)

        threading.Thread(target=work, daemon=True).start()
        while True:
            try:
                event = events.get(timeout=15)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if event is None:
                break
            yield sse(event)

    def save(self, backend: str, log: List[Dict[str, Any]], turn: int, started: str, who: Dict[str, str]) -> None:
        """Every request with its visitor (IP, location); only turn 0 (fresh household) can be replayed later."""
        text = next((e["text"] for e in log if e["type"] == "transcript"), "")
        row = {"time": started, **who, "turn": turn, "text": text, "backend": backend, "events": log}
        with self.record_lock, open(self.record, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").lower().split()).strip(" .?!")


class Replay(Sessions):
    """Plays back recorded first-turn runs (serve/replay.json, from serve/record.py) at their real pace, without any model.
    Each replay starts from a fresh household and re-executes the recorded tool calls on it, so the app tiles stay true."""
    mode = "replay"
    live_clock = False

    def __init__(self, path: Path, world_path: Path, root: Path, speed: float = 1.0):
        super().__init__(world_path, root)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.meta = {k: v for k, v in data.items() if k != "items"}
        self.items = {norm(item["text"]): item for item in data["items"]}
        self.examples = [item["text"] for item in data["items"]]
        self.speed = speed

    def info(self, s: Session) -> Dict[str, Any]:
        return {**self.base_info(s), "mode": self.mode, "backends": [], "asr": False, "history": [],
                "examples": self.examples, "recorded": self.meta}

    def run(self, s: Session, backend: str, text: Optional[str], audio: Optional[bytes],
            who: Optional[Dict[str, str]] = None) -> Iterator[str]:
        item = self.items.get(norm(text or ""))
        if item is None:
            yield sse({"type": "error", "message": "Máy chủ đang ở chế độ xem lại (GPU tắt): chỉ chạy được các câu mẫu đã ghi."})
            return
        with s.lock:
            s.reset()
            env = s.world.env()
            last = s.world.state()
            yield sse({"type": "world", "state": last})
            start = time.monotonic()
            for event in item["events"]:
                event = dict(event)
                wait = event.pop("t", 0) / self.speed - (time.monotonic() - start)
                if wait > 0:
                    time.sleep(min(wait, 10.0))
                if event["type"] == "call":
                    if event["status"] == "executed":
                        env.call(event["name"], event["arguments"])
                    now = s.world.state()
                    event["changed"] = {app: now[app] for app in now if now[app] != last.get(app)}
                    last = now
                elif event["type"] == "done":
                    event["replayed"] = True
                yield sse(event)


def create_app(demo: Union[Demo, Replay], limiter: Optional[RateLimiter] = None, tts: Optional[PiperTTS] = None,
               side_limits: Optional[Dict[str, RateLimiter]] = None) -> FastAPI:
    """side_limits: per-IP limiters for 'music' (YouTube search quota) and 'tts' (CPU), separate from the /api/ask quota."""
    app = FastAPI(title="LifeMate demo")
    side_limits = side_limits or {}

    def side_check(what: str, request: Request, label: str) -> None:
        lim = side_limits.get(what)
        if lim is None:
            return
        ok, retry, _, _ = lim.hit(client_ip(request.headers))
        if not ok:
            raise HTTPException(429, f"{label} quá nhiều, thử lại sau {fmt_wait(retry)} nhé.", headers={"Retry-After": str(int(retry) + 1)})
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    def with_cookie(response: Any, sid: str) -> Any:
        response.set_cookie(COOKIE, sid, max_age=7 * 24 * 3600, httponly=True, samesite="lax")
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/api/health")
    def health() -> JSONResponse:
        models = demo.pool.status() if getattr(demo, "pool", None) else None
        ok = not (models and models["gpu"]["ok"] is False)  # 503 when the GPU is gone: docker marks the container unhealthy
        return JSONResponse({"ok": ok, "mode": demo.mode, "models": models}, status_code=200 if ok else 503)

    @app.get("/api/info")
    def info(request: Request) -> JSONResponse:
        sid, s = demo.session(request.cookies.get(COOKIE))
        data = demo.info(s)
        data["quota"] = limiter.status(client_ip(request.headers)) if limiter else None
        data["tts"] = tts is not None
        return with_cookie(JSONResponse(data), sid)

    @app.post("/api/reset")
    def reset(request: Request) -> JSONResponse:
        sid, s = demo.session(request.cookies.get(COOKIE))
        with s.lock:
            s.reset()
        return with_cookie(JSONResponse(demo.info(s)), sid)

    @app.post("/api/tts")
    def speak(request: Request, text: str = Form(...)) -> Response:
        if tts is None:
            raise HTTPException(404, "no TTS on this server")
        if not text.strip():
            raise HTTPException(400, "empty text")
        side_check("tts", request, "Đọc to")
        return Response(tts.wav(text), media_type="audio/wav", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/music/search")
    def music_search(request: Request, q: str) -> JSONResponse:
        query = " ".join((q or "").split())[:MAX_TEXT]
        if not query:
            raise HTTPException(400, "empty query")
        if not os.environ.get("YOUTUBE_API_KEY", "").strip():
            raise HTTPException(503, "YOUTUBE_API_KEY not configured")
        if norm(query) not in _YT_CACHE:  # a cached song costs no YouTube quota
            side_check("music", request, "Tìm nhạc")
        res = _yt_search(query)
        if not res:
            raise HTTPException(404, "no video found")
        return JSONResponse(res)

    @app.post("/api/ask")
    async def ask(request: Request, text: Optional[str] = Form(None), backend: Optional[str] = Form(None),
                  audio: Optional[UploadFile] = File(None)) -> StreamingResponse:
        sid, s = demo.session(request.cookies.get(COOKIE))
        quota: Dict[str, str] = {}

        def check_quota() -> None:  # after validation: a rejected request does not use up the visitor's quota
            if limiter is None:
                return
            ok, retry, message, left = limiter.hit(client_ip(request.headers))
            if left:
                quota.update({"X-Quota-Left": str(max(0, left[0])), "X-Quota-Window": str(int(left[1]))})
            if not ok:
                raise HTTPException(429, message, headers={"Retry-After": str(int(retry) + 1), **quota})

        if isinstance(demo, Replay):
            check_quota()
            if audio is not None:
                raise HTTPException(400, "replay mode: choose one of the recorded examples")
            return with_cookie(StreamingResponse(demo.run(s, "", text, None), media_type="text/event-stream",
                                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **quota}), sid)
        backend = backend or next(iter(demo.backends))
        if backend not in demo.backends:
            raise HTTPException(400, f"unknown backend {backend}")
        data = None
        if audio is not None:
            if demo.asr is None:
                raise HTTPException(400, "ASR is not loaded on this server; type the request instead")
            data = await audio.read()
            if len(data) > MAX_AUDIO_BYTES:
                raise HTTPException(413, "audio too long")
        elif not text or not text.strip():
            raise HTTPException(400, "empty request")
        text = text.strip()[:MAX_TEXT] if text else None
        check_quota()
        stream = StreamingResponse(demo.run(s, backend, text, data, visitor(request.headers)), media_type="text/event-stream",
                                   headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **quota})
        return with_cookie(stream, sid)

    return app


def parse_backends(specs: List[str]) -> Tuple[Dict[str, str], Dict[str, LLM]]:
    """name=config pairs -> (local configs for the GPU worker, API backends built here)."""
    local: Dict[str, str] = {}
    remote: Dict[str, LLM] = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        if not path:
            name, path = Path(spec).stem, spec
        if load_llm_config(Path(path)).get("backend", "local") == "api":
            print(f"API backend {name} <- {path}", flush=True)
            remote[name] = build_llm(path)
        else:
            local[name] = path
    return local, remote


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm", nargs="+", default=["api=configs/api-nemotron-super-free.json", "gpu=configs/qwen3.5-4b-sft-demo.json"],
                   help="name=configs/<x>.json, one or more; the first is the default, the first API one is the fallback when the GPU is busy")
    p.add_argument("--asr", default="models/asr_soup/G1F2D_all_M1old", help="ASR checkpoint, or 'none' for text-only")
    p.add_argument("--asr-device", default=None, help="cuda (default when available; falls back to cpu when the GPU is full) or cpu")
    p.add_argument("--world", type=Path, default=HERE / "world.json")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=3636)
    p.add_argument("--idle-minutes", type=float, default=15.0, help="stop the GPU worker after this long without a request (0: never)")
    p.add_argument("--exit-on-gpu-loss", type=int, default=3, help="exit after this many failed GPU checks in a row, 30 s apart (0: never); the restart policy brings the GPU back")
    p.add_argument("--record", type=Path, default=Path("outputs/serve/recordings.jsonl"), help="append every request here with the visitor's IP and location ('none' to skip)")
    p.add_argument("--replay", type=Path, default=None, help="serve/replay.json: play back recorded runs, load no model")
    p.add_argument("--replay-speed", type=float, default=1.0)
    p.add_argument("--tts", default="models/tts/vi_VN-vais1000-medium.onnx", help="Piper voice for spoken replies (CPU), or 'none' (the page then uses the browser's voice)")
    p.add_argument("--limit-ip", default="20/10m,100/1d", help="requests per visitor IP (from CF-Connecting-IP; local requests are not limited), e.g. 20/10m,100/1d; 'none' to turn off")
    p.add_argument("--limit-total", default="600/1d", help="requests from all visitors together, same format")
    p.add_argument("--limit-music", default="10/10m,30/1d;80/1d", help="YouTube searches (100 of the 10k daily quota units each; cached songs are free): per IP;all visitors")
    p.add_argument("--limit-tts", default="40/10m,300/1d;3000/1d", help="spoken replies (Piper on CPU): per IP;all visitors")
    args = p.parse_args()
    per_ip, total = parse_rules(args.limit_ip), parse_rules(args.limit_total)
    limiter = RateLimiter(per_ip, total) if per_ip or total else None
    print(f"rate limits per IP: {args.limit_ip}, all visitors: {args.limit_total}", flush=True)
    side_limits = {}
    for what, spec in (("music", args.limit_music), ("tts", args.limit_tts)):
        ip_spec, _, all_spec = spec.partition(";")
        rules = parse_rules(ip_spec), parse_rules(all_spec)
        if rules[0] or rules[1]:
            side_limits[what] = RateLimiter(*rules)
    print(f"rate limits for music search: {args.limit_music}, tts: {args.limit_tts} (per IP;all visitors)", flush=True)
    tts = PiperTTS(Path(args.tts)) if args.tts != "none" and Path(args.tts).is_file() else None
    print(f"spoken replies: {args.tts if tts else 'browser voice'}", flush=True)

    import uvicorn

    if args.replay:
        demo = Replay(args.replay, args.world, args.root, args.replay_speed)
        print(f"replay mode: {len(demo.examples)} recorded requests from {args.replay}", flush=True)
        uvicorn.run(create_app(demo, limiter, tts, side_limits), host=args.host, port=args.port, log_level="info")
        return
    record = None if str(args.record) == "none" else args.record
    if record:
        record.parent.mkdir(parents=True, exist_ok=True)
    local, remote = parse_backends(args.llm)
    asr_path = None if args.asr == "none" else args.asr
    asr_kwargs = {"device": args.asr_device, "dtype": "float32"} if args.asr_device == "cpu" else {"device": args.asr_device} if args.asr_device else {}
    log = lambda m: print(time.strftime("%F %T"), m, flush=True)  # noqa: E731
    need = max((load_llm_config(Path(c)).get("engine_kwargs", {}).get("gpu_memory_utilization", 0.9) for c in local.values()), default=0.0)
    pool = ModelPool(local, None, idle_seconds=args.idle_minutes * 60, log=log, exit_on_gpu_loss=args.exit_on_gpu_loss,
                     need_fraction=need, name="lifemate-gpu") if local else None
    cpu_asr = {"device": "cpu", "dtype": "float32"}
    asr_pool = ModelPool({}, asr_path, asr_kwargs, idle_seconds=args.idle_minutes * 60, log=log, name="lifemate-asr",
                         fallback_asr_kwargs=None if args.asr_device == "cpu" else cpu_asr) if asr_path else None
    backends: Dict[str, LLM] = {}
    for spec in args.llm:  # keep the order given: the first is the page's default
        name = spec.partition("=")[0] if "=" in spec else Path(spec).stem
        backends[name] = RemoteLLM(pool, name) if name in local else remote[name]
    asr = RemoteASR(asr_pool) if asr_pool else None
    print(f"backends: {list(backends)} (local in the GPU worker: {list(local)}), ASR: {asr_path} on {args.asr_device or 'cuda (cpu if the GPU is full)'}; "
          f"models load on the first request and unload after {args.idle_minutes:g} min idle", flush=True)
    demo = Demo(backends, asr, args.world, args.root, record, pool, asr_pool)
    uvicorn.run(create_app(demo, limiter, tts, side_limits), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
