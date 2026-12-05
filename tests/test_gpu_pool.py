"""serve/gpu_pool.py: the worker starts on demand, answers calls, stops after the idle period and starts again."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("psutil")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))


def test_pool_loads_unloads_and_reloads():
    from gpu_pool import ModelPool, RemoteLLM

    from lifemate.agent.backends import Prompt

    # an API config builds without touching the network or the GPU; count_tokens is answered locally by the worker
    pool = ModelPool({"api": "configs/api-deepseek-v4.1-flash.json"}, idle_seconds=2, log=lambda m: None)
    llm = RemoteLLM(pool, "api")
    assert not pool.loaded
    prompt = Prompt("x", [{"role": "user", "content": "tắt đèn phòng khách"}], [])
    assert llm.count_tokens(prompt) > 0 and pool.loaded and pool.loads == 1
    assert llm.supports_prefill is False and llm.prompt_budget > 0
    pid = pool.proc.pid
    deadline = time.monotonic() + 20
    while pool.loaded and time.monotonic() < deadline:
        time.sleep(0.5)
    assert not pool.loaded, "worker should stop after the idle period"
    import psutil
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    assert llm.count_tokens(prompt) > 0 and pool.loads == 2  # started again on demand
    pool.unload()
    assert not pool.loaded


def test_gpu_loss_is_reported(monkeypatch):
    import gpu_pool

    pool = gpu_pool.ModelPool({}, idle_seconds=0)
    monkeypatch.setattr(gpu_pool, "gpu_info", lambda: {"ok": False, "error": "Failed to initialize NVML: Unknown Error"})
    assert pool.status()["gpu"]["ok"] is False
    monkeypatch.setattr(gpu_pool, "gpu_info", lambda: {"ok": True, "name": "x", "used_mb": 1, "total_mb": 2, "util": 0})
    assert pool.status()["gpu"]["ok"] is False  # cached for 5 s
    assert pool.check_gpu(max_age=0)["ok"] is True
