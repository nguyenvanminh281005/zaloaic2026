"""LifeMate demo server: speak (or type) a Vietnamese request, watch the agent act on a simulated household.

Every visitor gets their own copy of the household (cookie session); the models are shared and run one request at a time.
Progress is streamed as server-sent events: transcript, each LLM step, each tool call with the apps it changed, the reply.

  PYTHONPATH=. python serve/app.py --llm local=configs/qwen3.5-4b-sft-hf.json --asr models/asr_soup/G1F2D_all_M1old
"""
from __future__ import annotations

import argparse
import io
import json
import os
import queue
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from lifemate.agent import AgentConfig, ExampleBank, OptFilter
from lifemate.agent.backends import LLM, build_llm
from lifemate.asr import build_asr, read_wav
from lifemate.data import DEFAULT_ROOT, load_catalog, load_samples, tool_specs
from lifemate.pipeline import Conversation, VoiceAgent
from lifemate.tools.sandbox import World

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


class Demo:
    def __init__(self, backends: Dict[str, LLM], asr: Any, world_path: Path, root: Path, bank_ids: Optional[str] = None):
        self.backends = backends
        self.world_path, self.root = world_path, root
        catalog = load_catalog(root, "train")
        self.app_names = {a["id"]: a["name_vi"] for a in catalog["apps"]}
        specs = tool_specs(catalog)
        bank_samples = load_samples(root, "train")
        bank, optf = ExampleBank(bank_samples), OptFilter(bank_samples, specs, AgentConfig.opt_filter)
        self.agents = {name: VoiceAgent(llm, specs, asr, AgentConfig(), bank, optf) for name, llm in backends.items()}
        self.asr = asr
        self.sessions: "OrderedDict[str, Session]" = OrderedDict()
        self.gpu = threading.Lock()
        self.waiting = 0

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

    def info(self, s: Session) -> Dict[str, Any]:
        ctx = s.world.context
        return {"user": ctx["user_profile"], "clock": ctx["current_time"], "timezone": ctx.get("timezone"),
                "apps": [{"id": a, "name": self.app_names.get(a, a)} for a in ctx["installed_apps"]],
                "backends": list(self.backends), "asr": self.asr is not None, "state": s.world.state(),
                "history": [{"text": t.text, "reply": t.reply or t.result.final_text, "calls": len(t.result.tool_calls)} for t in s.conversation.turns]}

    def run(self, s: Session, backend: str, text: Optional[str], audio: Optional[bytes]) -> Iterator[str]:
        """The request as a stream of server-sent events; the worker thread holds the GPU lock while the models run."""
        events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        agent = self.agents[backend]

        def emit(event: Dict[str, Any]) -> None:
            events.put(event)

        def work() -> None:
            self.waiting += 1
            emit({"type": "queued", "ahead": self.waiting - 1})
            try:
                with self.gpu, s.lock:
                    self.waiting -= 1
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
                    if "EngineDead" in r.stop_reason or "out of memory" in r.stop_reason:  # run_agent caught it; the engine is gone
                        threading.Timer(2.0, lambda: os._exit(3)).start()
                    emit({"type": "done", "reply": turn.reply, "final_text": r.final_text, "stop_reason": r.stop_reason, "steps": r.steps,
                          "prompt_tokens": r.prompt_tokens, "tool_calls": r.tool_calls,
                          "changed": [app for app in after if after[app] != before.get(app)],
                          "timing": {"asr": round(turn.asr_seconds, 2), "agent": round(turn.agent_seconds, 2),
                                     "reply": round(time.monotonic() - t0, 2), "total": round(time.monotonic() - started, 2)}})
            except Exception as e:  # shown in the page; the server keeps running
                emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
                if is_fatal(e):  # a dead engine never recovers: exit so that serve/run.sh starts a fresh server
                    threading.Timer(1.0, lambda: os._exit(3)).start()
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
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(demo: Demo) -> FastAPI:
    app = FastAPI(title="LifeMate demo")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    def with_cookie(response: Any, sid: str) -> Any:
        response.set_cookie(COOKIE, sid, max_age=7 * 24 * 3600, httponly=True, samesite="lax")
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/api/info")
    def info(request: Request) -> JSONResponse:
        sid, s = demo.session(request.cookies.get(COOKIE))
        return with_cookie(JSONResponse(demo.info(s)), sid)

    @app.post("/api/reset")
    def reset(request: Request) -> JSONResponse:
        sid, s = demo.session(request.cookies.get(COOKIE))
        with s.lock:
            s.reset()
        return with_cookie(JSONResponse(demo.info(s)), sid)

    @app.post("/api/ask")
    async def ask(request: Request, text: Optional[str] = Form(None), backend: Optional[str] = Form(None),
                  audio: Optional[UploadFile] = File(None)) -> StreamingResponse:
        sid, s = demo.session(request.cookies.get(COOKIE))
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
        stream = StreamingResponse(demo.run(s, backend, text, data), media_type="text/event-stream",
                                   headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return with_cookie(stream, sid)

    return app


def parse_backends(specs: List[str]) -> Dict[str, LLM]:
    backends: Dict[str, LLM] = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        if not path:
            name, path = Path(spec).stem, spec
        print(f"loading LLM {name} <- {path}", flush=True)
        backends[name] = build_llm(path)
    return backends


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm", nargs="+", default=["local=configs/qwen3.5-4b-sft-demo.json"], help="name=configs/<x>.json, one or more; the first is the default")
    p.add_argument("--asr", default="models/asr_soup/G1F2D_all_M1old", help="ASR checkpoint, or 'none' for text-only")
    p.add_argument("--asr-device", default=None, help="cuda (default when available) or cpu, e.g. when the GPU is shared")
    p.add_argument("--world", type=Path, default=HERE / "world.json")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    import uvicorn

    backends = parse_backends(args.llm)
    asr = None
    if args.asr != "none":
        print(f"loading ASR <- {args.asr}", flush=True)
        kwargs = {"device": args.asr_device, "dtype": "float32"} if args.asr_device == "cpu" else {}
        asr = build_asr(args.asr, **kwargs)
    demo = Demo(backends, asr, args.world, args.root)
    uvicorn.run(create_app(demo), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
