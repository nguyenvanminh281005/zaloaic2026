"""LifeMate demo server: speak (or type) a Vietnamese request, watch the agent act on a simulated household.

Every visitor gets their own copy of the household (cookie session); the models are shared and run one request at a time.
Progress is streamed as server-sent events: transcript, each LLM step, each tool call with the apps it changed, the reply.
Local models (LLM configs with backend "local", and the ASR) live in a GPU worker process (serve/gpu_pool.py) that is
started on demand and stopped after --idle-minutes without a request, giving the VRAM back; API backends stay in-process.

  PYTHONPATH=. python serve/app.py --llm local=configs/qwen3.5-4b-sft-demo.json --asr models/asr_soup/G1F2D_all_M1old --idle-minutes 15
  PYTHONPATH=. python serve/app.py --replay serve/replay.json     # no model, no GPU: plays back runs recorded by serve/record.py
"""
from __future__ import annotations

import argparse
import io
import json
import queue
import secrets
import threading
import time
import unicodedata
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
from ratelimit import RateLimiter, client_ip, parse_rules  # noqa: E402
from tts import PiperTTS  # noqa: E402

HERE = Path(__file__).parent
COOKIE = "lifemate_sid"
MAX_SESSIONS = 64
MAX_AUDIO_BYTES = 2_000_000  # ~60 s of 16 kHz mono PCM
MAX_TEXT = 400


def is_fatal(e: Exception) -> bool:
    text = f"{type(e).__name__}: {e}"
    return "EngineDead" in text or "out of memory" in text


class Session:
    def __init__(self, world_path: Path, root: Path):
        self.world = World.load(world_path, root)
        self.conversation = Conversation()
        self.seen = time.time()
        self.lock = threading.Lock()

    def reset(self) -> None:
        self.world.reset()
        self.conversation = Conversation()


def sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def run_turn(agent: VoiceAgent, s: Session, text: Optional[str], audio: Optional[bytes], emit: Callable[[Dict[str, Any]], None]) -> None:
    """One request on a session's household: emits transcript, step, call (with the app states it changed), responding, done."""
    started = time.monotonic()
    before = s.world.state()
    last = before

    def on_event(event: Dict[str, Any]) -> None:
        nonlocal last
        if event["type"] == "call":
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
    turn.reply = agent.respond(turn.text, turn.result, s.world.context)
    after = s.world.state()
    r = turn.result
    emit({"type": "done", "reply": turn.reply, "final_text": r.final_text, "stop_reason": r.stop_reason, "steps": r.steps,
          "prompt_tokens": r.prompt_tokens, "tool_calls": r.tool_calls,
          "changed": [app for app in after if after[app] != before.get(app)],
          "timing": {"asr": round(turn.asr_seconds, 2), "agent": round(turn.agent_seconds, 2),
                     "reply": round(time.monotonic() - t0, 2), "total": round(time.monotonic() - started, 2)}})


class Sessions:
    """Per-visitor households (cookie), at most MAX_SESSIONS, least recently used dropped first."""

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
            s = self.sessions[sid] = Session(self.world_path, self.root)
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
                 pool: Optional[ModelPool] = None):
        super().__init__(world_path, root)
        self.backends = backends
        self.pool = pool
        specs, bank, optf = demo_agent_parts(root)
        self.agents = {name: VoiceAgent(llm, specs, asr, DEMO_CONFIG, bank, optf) for name, llm in backends.items()}
        self.asr = asr
        self.record = record  # every finished request is appended here (JSON lines), to pick replay examples from
        self.record_lock = threading.Lock()
        self.gpu = threading.Lock()
        self.waiting = 0

    def info(self, s: Session) -> Dict[str, Any]:
        return {**self.base_info(s), "mode": self.mode, "backends": list(self.backends), "asr": self.asr is not None,
                "models": self.pool.status() if self.pool else None,
                "local_backends": [n for n, llm in self.backends.items() if isinstance(llm, RemoteLLM)],
                "history": [{"text": t.text, "reply": t.reply or t.result.final_text, "calls": len(t.result.tool_calls)} for t in s.conversation.turns]}

    def run(self, s: Session, backend: str, text: Optional[str], audio: Optional[bytes]) -> Iterator[str]:
        """The request as a stream of server-sent events; the worker thread holds the GPU lock while the models run."""
        events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        agent = self.agents[backend]
        log: List[Dict[str, Any]] = []
        fresh = not s.conversation.turns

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

                    needs_gpu = isinstance(self.backends[backend], RemoteLLM) or audio is not None
                    if self.pool and needs_gpu and not self.pool.loaded:  # the worker was stopped while idle: start it first
                        events.put({"type": "loading", "expected_seconds": self.pool.last_load_seconds})
                        self.pool.ensure()
                        events.put({"type": "loaded", "seconds": self.pool.last_load_seconds})
                        t0 = time.monotonic()
                    run_turn(agent, s, text, audio, emit)
                    done = log[-1] if log and log[-1]["type"] == "done" else {}
                    if self.pool and ("EngineDead" in done.get("stop_reason", "") or "out of memory" in done.get("stop_reason", "")):
                        self.pool.unload("engine died")  # run_agent caught it; the next request starts a fresh worker
                    if self.record and fresh:
                        self.save(backend, log)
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

    def save(self, backend: str, log: List[Dict[str, Any]]) -> None:
        """Requests made on a fresh household (first turn) can be replayed later; later turns depend on what came before."""
        text = next((e["text"] for e in log if e["type"] == "transcript"), "")
        with self.record_lock, open(self.record, "a", encoding="utf-8") as f:
            f.write(json.dumps({"text": text, "backend": backend, "events": log}, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").lower().split()).strip(" .?!")


class Replay(Sessions):
    """Plays back recorded first-turn runs (serve/replay.json, from serve/record.py) at their real pace, without any model.
    Each replay starts from a fresh household and re-executes the recorded tool calls on it, so the app tiles stay true."""
    mode = "replay"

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

    def run(self, s: Session, backend: str, text: Optional[str], audio: Optional[bytes]) -> Iterator[str]:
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


def create_app(demo: Union[Demo, Replay], limiter: Optional[RateLimiter] = None, tts: Optional[PiperTTS] = None) -> FastAPI:
    app = FastAPI(title="LifeMate demo")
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
    def speak(text: str = Form(...)) -> Response:
        if tts is None:
            raise HTTPException(404, "no TTS on this server")
        if not text.strip():
            raise HTTPException(400, "empty text")
        return Response(tts.wav(text), media_type="audio/wav", headers={"Cache-Control": "private, max-age=3600"})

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
        stream = StreamingResponse(demo.run(s, backend, text, data), media_type="text/event-stream",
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
    p.add_argument("--llm", nargs="+", default=["local=configs/qwen3.5-4b-sft-demo.json"], help="name=configs/<x>.json, one or more; the first is the default")
    p.add_argument("--asr", default="models/asr_soup/G1F2D_all_M1old", help="ASR checkpoint, or 'none' for text-only")
    p.add_argument("--asr-device", default=None, help="cuda (default when available) or cpu, e.g. when the GPU is shared")
    p.add_argument("--world", type=Path, default=HERE / "world.json")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=3636)
    p.add_argument("--idle-minutes", type=float, default=15.0, help="stop the GPU worker after this long without a request (0: never)")
    p.add_argument("--exit-on-gpu-loss", type=int, default=3, help="exit after this many failed GPU checks in a row, 30 s apart (0: never); the restart policy brings the GPU back")
    p.add_argument("--record", type=Path, default=Path("outputs/serve/recordings.jsonl"), help="append first-turn runs here ('none' to skip)")
    p.add_argument("--replay", type=Path, default=None, help="serve/replay.json: play back recorded runs, load no model")
    p.add_argument("--replay-speed", type=float, default=1.0)
    p.add_argument("--tts", default="models/tts/vi_VN-vais1000-medium.onnx", help="Piper voice for spoken replies (CPU), or 'none' (the page then uses the browser's voice)")
    p.add_argument("--limit-ip", default="20/10m,100/1d", help="requests per visitor IP (from CF-Connecting-IP; local requests are not limited), e.g. 20/10m,100/1d; 'none' to turn off")
    p.add_argument("--limit-total", default="600/1d", help="requests from all visitors together, same format")
    args = p.parse_args()
    per_ip, total = parse_rules(args.limit_ip), parse_rules(args.limit_total)
    limiter = RateLimiter(per_ip, total) if per_ip or total else None
    print(f"rate limits per IP: {args.limit_ip}, all visitors: {args.limit_total}", flush=True)
    tts = PiperTTS(Path(args.tts)) if args.tts != "none" and Path(args.tts).is_file() else None
    print(f"spoken replies: {args.tts if tts else 'browser voice'}", flush=True)

    import uvicorn

    if args.replay:
        demo = Replay(args.replay, args.world, args.root, args.replay_speed)
        print(f"replay mode: {len(demo.examples)} recorded requests from {args.replay}", flush=True)
        uvicorn.run(create_app(demo, limiter, tts), host=args.host, port=args.port, log_level="info")
        return
    record = None if str(args.record) == "none" else args.record
    if record:
        record.parent.mkdir(parents=True, exist_ok=True)
    local, remote = parse_backends(args.llm)
    asr_path = None if args.asr == "none" else args.asr
    asr_kwargs = {"device": args.asr_device, "dtype": "float32"} if args.asr_device == "cpu" else {}
    pool = ModelPool(local, asr_path, asr_kwargs, idle_seconds=args.idle_minutes * 60,
                     log=lambda m: print(time.strftime("%F %T"), m, flush=True),
                     exit_on_gpu_loss=args.exit_on_gpu_loss) if (local or asr_path) else None
    backends: Dict[str, LLM] = {}
    for spec in args.llm:  # keep the order given: the first is the page's default
        name = spec.partition("=")[0] if "=" in spec else Path(spec).stem
        backends[name] = RemoteLLM(pool, name) if name in local else remote[name]
    asr = RemoteASR(pool) if asr_path else None
    print(f"backends: {list(backends)} (local in the GPU worker: {list(local)}), ASR: {asr_path}; "
          f"models load on the first request and unload after {args.idle_minutes:g} min idle", flush=True)
    demo = Demo(backends, asr, args.world, args.root, record, pool)
    uvicorn.run(create_app(demo, limiter, tts), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
