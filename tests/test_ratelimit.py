"""Per-visitor limits of the public demo: sliding windows, local requests exempt, 429 through the API."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))
from ratelimit import RateLimiter, client_ip, parse_rules  # noqa: E402


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_parse_rules():
    assert parse_rules("20/10m, 100/1d") == [(20, 600.0), (100, 86400.0)]
    assert parse_rules("none") == [] and parse_rules("") == []
    assert parse_rules("5/30") == [(5, 30.0)]


def test_sliding_window_per_ip_and_total():
    clock = Clock()
    rl = RateLimiter([(2, 60), (3, 3600)], [(5, 86400)], clock=clock)
    assert rl.hit("1.1.1.1")[0] and rl.hit("1.1.1.1")[0]
    ok, retry, msg, left = rl.hit("1.1.1.1")
    assert not ok and 59 <= retry <= 60 and "thử lại sau" in msg and left == (0, 60)
    assert rl.hit("2.2.2.2")[0]  # other visitors are not affected
    clock.t += 61
    assert rl.hit("1.1.1.1")[0]  # minute window passed
    clock.t += 61
    ok, retry, _, _ = rl.hit("1.1.1.1")  # now the hourly rule (3/h) blocks
    assert not ok and retry > 3000
    assert rl.hit("3.3.3.3")[0]  # 5th request overall
    ok, _, msg, _ = rl.hit("4.4.4.4")
    assert not ok and "chung" in msg
    assert rl.hit(None)[0]  # local requests are never limited
    assert rl.status(None) is None and rl.status("9.9.9.9") == {"left": 2, "window_seconds": 60}


def test_client_ip_only_from_cloudflare_header():
    assert client_ip({"cf-connecting-ip": " 203.0.113.5 "}) == "203.0.113.5"
    assert client_ip({"x-forwarded-for": "203.0.113.5"}) is None


def test_api_returns_429(tmp_path: Path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from app import create_app

    class FakeDemo:  # only what /api/ask touches before it streams
        backends = {"x": None}
        asr = None

        def session(self, sid):
            return "s", object()

        def run(self, s, backend, text, data, who=None):
            yield 'data: {"type": "done"}\n\n'

    client = TestClient(create_app(FakeDemo(), RateLimiter([(2, 600)], [])))
    visitor = {"CF-Connecting-IP": "203.0.113.5"}
    r = client.post("/api/ask", data={"text": "a"}, headers=visitor)
    assert r.status_code == 200 and r.headers["X-Quota-Left"] == "1"
    assert client.post("/api/ask", data={"text": ""}, headers=visitor).status_code == 400  # invalid: not counted
    assert client.post("/api/ask", data={"text": "b"}, headers=visitor).headers["X-Quota-Left"] == "0"
    r = client.post("/api/ask", data={"text": "c"}, headers=visitor)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 500 and "thử lại" in r.json()["detail"]
    assert client.post("/api/ask", data={"text": "d"}).status_code == 200  # local: no limit


def test_tts_endpoint():
    pytest.importorskip("fastapi")
    pytest.importorskip("piper")
    model = Path("models/tts/vi_VN-vais1000-medium.onnx")
    if not model.is_file():
        pytest.skip("needs models/tts")
    from fastapi.testclient import TestClient

    from app import create_app
    from tts import PiperTTS

    class FakeDemo:
        def session(self, sid):
            return "s", object()

        def info(self, s):
            return {}

    client = TestClient(create_app(FakeDemo(), None, PiperTTS(model)))
    assert client.get("/api/info").json()["tts"] is True
    r = client.post("/api/tts", data={"text": "Dạ, em đã bật đèn rồi anh."})
    assert r.status_code == 200 and r.content[:4] == b"RIFF" and len(r.content) > 20000
    assert client.post("/api/tts", data={"text": " "}).status_code == 400


def test_side_limits(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import app as app_mod

    monkeypatch.setenv("YOUTUBE_API_KEY", "x")
    monkeypatch.setattr(app_mod, "_yt_search", lambda q: app_mod._YT_CACHE.setdefault(app_mod.norm(q), {"videoId": "v"}))
    monkeypatch.setattr(app_mod, "_YT_CACHE", {})

    class FakeDemo:
        def session(self, sid):
            return "s", object()

    client = TestClient(app_mod.create_app(FakeDemo(), None, None, {"music": RateLimiter([(2, 600)], [])}))
    visitor = {"CF-Connecting-IP": "203.0.113.7"}
    assert client.get("/api/music/search", params={"q": "a"}, headers=visitor).status_code == 200
    assert client.get("/api/music/search", params={"q": "b"}, headers=visitor).status_code == 200
    r = client.get("/api/music/search", params={"q": "c"}, headers=visitor)
    assert r.status_code == 429 and "Tìm nhạc" in r.json()["detail"]
    assert client.get("/api/music/search", params={"q": "a"}, headers=visitor).status_code == 200  # cached: free
    assert client.get("/api/music/search", params={"q": "d"}).status_code == 200  # local: no limit
