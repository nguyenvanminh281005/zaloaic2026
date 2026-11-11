from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from scripts.transcribe_openai import FatalAPIError, load_api_key, multipart, transcribe_file


def run_server(replies: list) -> tuple:
    """Fake API answering with the given (status, body) in order; keeps every request body."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            seen.append((self.headers.get("Authorization"), self.rfile.read(int(self.headers["Content-Length"]))))
            status, body = replies.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/", seen


def test_multipart_carries_fields_and_file() -> None:
    body, content_type = multipart({"model": "m", "language": "vi"}, "a.wav", b"RIFFdata")
    assert content_type.startswith("multipart/form-data; boundary=")
    assert b'name="model"\r\n\r\nm\r\n' in body and b'name="language"\r\n\r\nvi\r\n' in body
    assert b'filename="a.wav"' in body and b"RIFFdata" in body


def test_load_api_key_prefers_env_then_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('OTHER=1\nOPENAI_API_KEY="sk-file"\n', encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert load_api_key(env_file) == "sk-file"
    assert load_api_key(tmp_path / "missing") is None
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert load_api_key(env_file) == "sk-env"


def test_transcribe_retries_then_returns_text(tmp_path: Path) -> None:
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    server, url, seen = run_server([(500, "boom"), (429, "slow down"), (200, json.dumps({"text": " xin chào "}))])
    try:
        assert transcribe_file(wav, "m", "vi", "sk-test", url, backoff=0) == "xin chào"
    finally:
        server.shutdown()
    assert len(seen) == 3 and seen[0][0] == "Bearer sk-test"


@pytest.mark.parametrize("status,body", [(401, "bad key"), (429, '{"error":{"code":"insufficient_quota"}}')])
def test_transcribe_stops_on_fatal_errors(tmp_path: Path, status: int, body: str) -> None:
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    server, url, seen = run_server([(status, body)])
    try:
        with pytest.raises(FatalAPIError):
            transcribe_file(wav, "m", "vi", "sk-test", url, backoff=0)
    finally:
        server.shutdown()
    assert len(seen) == 1
