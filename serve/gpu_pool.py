"""GPU models in a child process that is stopped after an idle period, so the VRAM goes back to the machine.

The demo server keeps running (and keeps every visitor's household); only the worker holding the local LLMs and the ASR
is started on the first request and stopped after `idle_seconds` without one. Stopping a process is the only reliable way
to free everything vLLM holds (its EngineCore child, the CUDA context), so the whole process tree is killed.

The agent talks to the worker through RemoteLLM / RemoteASR, which have the same interface as the real backends.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import subprocess
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

import psutil

from lifemate.agent.backends import LLM, Prompt, Reply


def gpu_info() -> Dict[str, Any]:
    """What nvidia-smi sees: {"ok": True, name, used_mb, total_mb, util}, {"ok": False, error}, or {"ok": None} without nvidia-smi.

    After a `systemctl daemon-reload` (e.g. by unattended upgrades) a running container can lose its GPU
    ("Failed to initialize NVML: Unknown Error"); this is how the server notices.
    """
    if not shutil.which("nvidia-smi"):
        return {"ok": None}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "nvidia-smi timed out"}
    if out.returncode != 0:
        return {"ok": False, "error": (out.stdout + out.stderr).strip()[:200]}
    name, used, total, util = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
    return {"ok": True, "name": name, "used_mb": int(used), "total_mb": int(total), "util": int(util)}


def _worker(conn: Any, llm_configs: Dict[str, str], asr_path: Optional[str], asr_kwargs: Dict[str, Any]) -> None:
    import os

    try:
        from lifemate.agent.backends import build_llm
        from lifemate.asr import build_asr

        llms = {name: build_llm(path) for name, path in llm_configs.items()}
        asr = build_asr(asr_path, **asr_kwargs) if asr_path else None
        meta = {name: {"context_limit": llm.context_limit, "max_new_tokens": llm.max_new_tokens, "supports_prefill": llm.supports_prefill}
                for name, llm in llms.items()}
        conn.send(("ready", meta))
    except Exception:
        conn.send(("error", traceback.format_exc(limit=3)))
        os._exit(1)
    while True:
        try:
            op, args = conn.recv()
        except EOFError:
            break
        if op == "quit":
            break
        try:
            if op == "generate":
                out: Any = llms[args[0]].generate(args[1])
            elif op == "count":
                out = llms[args[0]].count_tokens(args[1])
            elif op == "transcribe":
                out = asr.transcribe(args[0])
            else:
                raise ValueError(f"unknown op {op}")
            conn.send(("ok", out))
        except Exception as e:
            conn.send(("error", f"{type(e).__name__}: {e}"))
    os._exit(0)  # skip interpreter teardown; the parent kills whatever is left of the tree


class ModelPool:
    """Starts the worker on demand, stops it when idle. All calls are serialised (one GPU, one request at a time)."""

    def __init__(self, llm_configs: Dict[str, str], asr_path: Optional[str] = None, asr_kwargs: Optional[Dict[str, Any]] = None,
                 idle_seconds: float = 900.0, log: Callable[[str], None] = print, exit_on_gpu_loss: int = 0,
                 need_fraction: float = 0.0, name: str = "lifemate-gpu", fallback_asr_kwargs: Optional[Dict[str, Any]] = None):
        self.llm_configs, self.asr_path, self.asr_kwargs = llm_configs, asr_path, asr_kwargs or {}
        self.need_fraction = need_fraction  # share of the GPU's memory that must be free to load (vLLM's gpu_memory_utilization)
        self.name = name
        self.fallback_asr_kwargs = fallback_asr_kwargs  # tried when loading with asr_kwargs fails (the GPU is full: ASR on CPU)
        self.device = asr_kwargs.get("device") if asr_kwargs else None  # where the loaded ASR runs (None: cuda when available)
        self.idle_seconds = idle_seconds
        self.log = log
        self.proc: Optional[Any] = None
        self.conn: Any = None
        self.meta: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.RLock()
        self.last_used = time.monotonic()
        self.loaded_at: Optional[float] = None
        self.last_load_seconds: Optional[float] = None
        self.loads = 0
        self.exit_on_gpu_loss = exit_on_gpu_loss  # exit after this many failed GPU checks in a row (0: never), so docker restarts us
        self.gpu: Dict[str, Any] = {"ok": None}
        self.gpu_checked = 0.0
        self.gpu_failures = 0
        if idle_seconds > 0 or exit_on_gpu_loss:
            threading.Thread(target=self._watch, daemon=True).start()

    @property
    def loaded(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def check_gpu(self, max_age: float = 5.0) -> Dict[str, Any]:
        if time.monotonic() - self.gpu_checked > max_age:
            self.gpu, self.gpu_checked = gpu_info(), time.monotonic()
        return self.gpu

    def room(self, max_age: float = 5.0) -> Dict[str, Any]:
        """Whether the models fit on the GPU now: free memory against what loading them takes. Loaded counts as fitting."""
        gpu = self.check_gpu(max_age)
        if not gpu.get("ok"):
            return {"available": self.loaded, "free_mb": None, "need_mb": None}
        free = gpu["total_mb"] - gpu["used_mb"]
        need = int(gpu["total_mb"] * self.need_fraction) + 256
        return {"available": self.loaded or free >= need, "free_mb": free, "need_mb": need}

    def status(self) -> Dict[str, Any]:
        idle = time.monotonic() - self.last_used
        return {"loaded": self.loaded, "idle_seconds": round(idle), "unload_after": self.idle_seconds,
                "last_load_seconds": self.last_load_seconds, "loads": self.loads, "gpu": self.check_gpu(), **self.room()}

    def ensure(self) -> None:
        with self.lock:
            if self.loaded:
                return
            self._kill()
            started = time.monotonic()
            self.log(f"loading models into the {self.name} worker ...")
            status, value, parent = self._start(self.asr_kwargs)
            if status != "ready" and self.fallback_asr_kwargs is not None:
                self.log(f"{self.name}: loading failed ({str(value).strip().splitlines()[-1][:160]}); retrying with {self.fallback_asr_kwargs}")
                status, value, parent = self._start(self.fallback_asr_kwargs)
            if status != "ready":
                self._kill()
                raise RuntimeError(f"model worker failed to load: {value}")
            self.conn, self.meta = parent, value
            self.loads += 1
            self.loaded_at = time.monotonic()
            self.last_load_seconds = round(self.loaded_at - started, 1)
            self.last_used = self.loaded_at
            self.log(f"models loaded in {self.last_load_seconds}s (pid {self.proc.pid})")

    def _start(self, asr_kwargs: Dict[str, Any]) -> tuple:
        self._kill()
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        # not a daemon: vLLM starts its own EngineCore process, which daemonic processes may not do
        self.proc = ctx.Process(target=_worker, args=(child, self.llm_configs, self.asr_path, asr_kwargs), name=self.name)
        self.proc.start()
        child.close()
        try:
            status, value = parent.recv()
        except EOFError:
            status, value = "error", "worker died while loading"
        self.device = asr_kwargs.get("device") or "cuda"
        return status, value, parent

    def call(self, op: str, *args: Any) -> Any:
        with self.lock:
            self.ensure()
            self.last_used = time.monotonic()
            try:
                self.conn.send((op, args))
                status, value = self.conn.recv()
            except (EOFError, BrokenPipeError, OSError) as e:  # the worker died (OOM ...): the next call starts a fresh one
                self._kill()
                raise RuntimeError(f"model worker died: {e}") from None
            finally:
                self.last_used = time.monotonic()
            if status == "error":
                if "out of memory" in value or "EngineDead" in value or "EngineCore" in value:
                    self._kill()
                raise RuntimeError(value)
            return value

    def unload(self, reason: str = "") -> None:
        with self.lock:
            if self.proc is None:
                return
            self.log(f"unloading models{': ' + reason if reason else ''}")
            tree = self._tree()  # before "quit": once the worker exits, its children are re-parented and out of reach
            try:
                self.conn.send(("quit", ()))
            except Exception:
                pass
            self.proc.join(timeout=15)
            self._kill(tree)

    def _tree(self) -> List[psutil.Process]:
        if self.proc is None or not self.proc.pid:
            return []
        try:
            root = psutil.Process(self.proc.pid)
            return root.children(recursive=True) + [root]
        except psutil.NoSuchProcess:
            return []

    @staticmethod
    def _orphans() -> List[psutil.Process]:
        """vLLM engine processes re-parented to this server (in a container without an init, PID 1 is the server)."""
        out = []
        for p in psutil.Process().children(recursive=True):
            try:
                if "EngineCore" in p.name() or any("EngineCore" in a for a in p.cmdline()[:2]):
                    out.append(p)
            except psutil.Error:
                pass
        return out

    def _kill(self, tree: Optional[List[psutil.Process]] = None) -> None:
        """Kill the worker and every descendant (vLLM's EngineCore is not always in its process group)."""
        procs = list({p.pid: p for p in (tree or []) + self._tree() + self._orphans()}.values())
        if procs:
            for p in procs:
                try:
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(procs, timeout=10)  # also reaps the ones that are our own children
            for p in alive:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
        if self.proc is not None:
            self.proc.join(timeout=1)  # reap the worker so it does not linger as a zombie
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.proc, self.conn, self.meta, self.loaded_at = None, None, {}, None

    def _watch(self) -> None:
        while True:
            time.sleep(min(30.0, max(1.0, self.idle_seconds / 4)) if self.idle_seconds > 0 else 30.0)
            if self.exit_on_gpu_loss:
                gpu = self.check_gpu(max_age=0)
                self.gpu_failures = self.gpu_failures + 1 if gpu["ok"] is False else 0
                if self.gpu_failures >= self.exit_on_gpu_loss:
                    self.log(f"GPU is gone ({gpu.get('error')}); exiting so the container is restarted with the GPU attached")
                    self._kill()
                    os._exit(3)
            if self.idle_seconds > 0 and self.loaded and time.monotonic() - self.last_used > self.idle_seconds and self.lock.acquire(blocking=False):
                try:
                    if time.monotonic() - self.last_used > self.idle_seconds:
                        self.unload(f"idle for {self.idle_seconds / 60:.0f} min")
                finally:
                    self.lock.release()


class RemoteLLM(LLM):
    """A local model living in the pool's worker; same interface as the backend it wraps."""

    def __init__(self, pool: ModelPool, name: str):
        self.pool, self.name = pool, name

    def _meta(self, key: str) -> Any:
        self.pool.ensure()
        return self.pool.meta[self.name][key]

    @property
    def context_limit(self) -> int:  # type: ignore[override]
        return self._meta("context_limit")

    @property
    def max_new_tokens(self) -> int:  # type: ignore[override]
        return self._meta("max_new_tokens")

    @property
    def supports_prefill(self) -> bool:  # type: ignore[override]
        return self._meta("supports_prefill")

    def generate(self, prompt: Prompt) -> Reply:
        return self.pool.call("generate", self.name, prompt)

    def count_tokens(self, prompt: Prompt) -> int:
        return self.pool.call("count", self.name, prompt)


class RemoteASR:
    def __init__(self, pool: ModelPool):
        self.pool = pool

    def transcribe(self, audios: List[Any]) -> List[str]:
        return self.pool.call("transcribe", audios)
