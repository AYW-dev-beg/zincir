"""Ollama otomatik başlatma: PATH'e konan sahte "ollama" programı gerçekten süreç olarak açılır."""
from __future__ import annotations

import os
import signal
import socket
import sys
import threading

import pytest

from zincir import new_session, ollama_server, providers
from zincir.settings import make_config

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="sahte program posix betiği")

SERVER = f"""#!{sys.executable}
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
assert sys.argv[1:] == ["serve"]
open(os.environ["FAKE_PIDS"], "a").write(f"{{os.getpid()}}\\n")
class H(BaseHTTPRequestHandler):
    def reply(self, body):
        self.send_response(200); self.end_headers(); self.wfile.write(body.encode())
    def do_GET(self): self.reply('{{"version": "1"}}')
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        row = {{"model": "m", "message": {{"role": "assistant", "content": "geldim"}}, "done": True}}
        self.reply(json.dumps(row) + "\\n")
    def log_message(self, *args): pass
host, port = os.environ["OLLAMA_HOST"].rsplit(":", 1)
HTTPServer((host, int(port)), H).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def program(tmp_path, monkeypatch):
    """program(kaynak) -> sahte ollama'yı kurar; açılan süreçler test sonunda kapatılır."""
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_PIDS", str(pids))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(ollama_server, "SYSTEMD_UNITS", ())

    def install(source=SERVER):
        (tmp_path / "bin").mkdir()
        path = tmp_path / "bin" / "ollama"
        path.write_text(source)
        path.chmod(0o755)
        return pids

    yield install
    for pid in pids.read_text().split() if pids.exists() else ():
        os.kill(int(pid), signal.SIGKILL)


def test_started_once_for_parallel_callers(program):
    pids, host = program(), f"127.0.0.1:{free_port()}"
    errors = []

    def work():
        try:
            ollama_server.ensure_running(host)
        except Exception as err:
            errors.append(err)

    threads = [threading.Thread(target=work) for _ in range(6)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert not errors and len(pids.read_text().split()) == 1


def test_turn_starts_server(program, monkeypatch):
    pytest.importorskip("ollama")
    pids = program()
    s = new_session("ollama", "m", base_url=f"http://127.0.0.1:{free_port()}")
    first, second = s.send("selam", use_rag=False), s.send("yine", use_rag=False)
    assert first.text == second.text == "geldim", first.error
    assert len(pids.read_text().split()) == 1  # çalışan sunucuya dokunulmadı


def test_can_be_disabled(program):
    pytest.importorskip("ollama")
    pids = program()
    s = new_session("ollama", "m", base_url=f"http://127.0.0.1:{free_port()}",
                    config=make_config(ollama={"auto_start": False}))
    r = s.send("selam", use_rag=False)
    assert r.error_kind == "connection" and "ollama serve" in r.error and not pids.exists()


def test_embedder_starts_server(program):
    calls = []

    class Client:
        def embed(self, model, input):
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionError("kapalı")
            return {"embeddings": [[1.0, 0.0] for _ in input]}

    from zincir.embeddings import OllamaEmbedder

    pids = program()
    embedder = OllamaEmbedder("m", host=f"127.0.0.1:{free_port()}")
    embedder._client = Client()
    assert embedder.embed(["a"]) == [[1.0, 0.0]] and len(pids.read_text().split()) == 1


@pytest.mark.parametrize("source, message", [(None, "bulunamadı"), ("#!/bin/sh\nexit 3\n", "başlatılamadı (3)")])
def test_reason_when_it_cannot_start(program, source, message):
    if source:
        program(source)
    with pytest.raises(ConnectionError) as err:
        ollama_server.ensure_running(f"127.0.0.1:{free_port()}")
    assert message in str(err.value)


def test_remote_busy_port_and_service(program, monkeypatch, tmp_path):
    with pytest.raises(ConnectionError, match="10.0.0.5:11434"):
        ollama_server.ensure_running("10.0.0.5")
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        with pytest.raises(ConnectionError, match="başka bir program"):
            ollama_server.ensure_running(f"127.0.0.1:{other.getsockname()[1]}")
    unit = tmp_path / "ollama.service"
    unit.write_text("")
    monkeypatch.setattr(ollama_server, "SYSTEMD_UNITS", (str(unit),))
    monkeypatch.setattr(ollama_server.sys, "platform", "linux")
    pids = program()
    with pytest.raises(ConnectionError, match="sudo systemctl start ollama"):
        ollama_server.ensure_running(f"127.0.0.1:{free_port()}")  # systemctl yok/yetkisiz: ikinci sunucu açılmaz
    assert not pids.exists()


@pytest.mark.parametrize("value, expected", [
    ("", ("127.0.0.1", 11434, False)), ("localhost", ("localhost", 11434, False)), ("0.0.0.0:9", ("0.0.0.0", 9, False)),
    ("http://127.0.0.1:11434/", ("127.0.0.1", 11434, False)), ("https://x.com", ("x.com", 443, True)),
    ("[::1]:5", ("::1", 5, False)),
])
def test_address(monkeypatch, value, expected):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert ollama_server._address(value) == expected


def test_key_cleanup_and_hint(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", ' "sk-or-v1-' + "a" * 60 + '1a2b" \n')
    key = providers.provider_settings(make_config(), "openrouter").api_key
    assert key == "sk-or-v1-" + "a" * 60 + "1a2b"
    assert providers._key_hint(key) == "sk-or-v1-…1a2b (73)" and "kisa" not in providers._key_hint("kisa-anahtar")


def test_401_shows_server_reason(monkeypatch):
    pytest.importorskip("openai")
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "User not found.", "code": 401}}')

        def log_message(self, *args): ...

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    key = "sk-or-v1-" + "a" * 60 + "1a2b"
    url = f"http://127.0.0.1:{server.server_port}"
    r = new_session("openrouter", "m", api_key=key, base_url=url).send("a", use_rag=False)
    server.shutdown()
    assert r.error_kind == "auth" and "User not found." in r.error and "1a2b" in r.error and url in r.error
    assert key not in r.error


def test_gemini_404_shows_server_reason_and_address():
    pytest.importorskip("google.genai")
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": {"code": 404, "message": "not available to new users", "status": "NOT_FOUND"}}')

        def log_message(self, *args): ...

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    r = new_session("gemini", "g-1", api_key="gizli", base_url=url).send("a", use_rag=False)
    server.shutdown()
    assert r.status == 404 and "g-1" in r.error and "not available to new users" in r.error and url in r.error
    assert "gizli" not in r.error
