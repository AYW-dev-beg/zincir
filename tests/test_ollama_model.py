"""Ollama'da model seçimi: verilmediyse cihazda yüklü olan, verildiyse yalnızca o."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from zincir import batch, new_session, ollama_server
from zincir.settings import make_config

EMBEDDER = {"name": "nomic-embed-text:latest", "modified_at": "2026-12-28", "details": {"family": "nomic-bert"}}
CLOUD = {"name": "gpt-oss:120b-cloud", "modified_at": "2026-12-27", "remote_model": "gpt-oss:120b"}
OLD, NEW = {"name": "a:4b", "modified_at": "2026-12-01"}, {"name": "b:8b", "modified_at": "2026-12-20"}


@pytest.fixture
def ollama(monkeypatch):
    """ollama(model, ...) -> bu modelleri listeleyen sahte sunucu; sohbet her modelde 404 döner."""
    servers = []
    for name in ("ZINCIR_PROVIDER", "ZINCIR_MODEL", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)

    def start(*models, capabilities=None):
        class Handler(BaseHTTPRequestHandler):
            def reply(self, status, data):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply(200, {"models": list(models)})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    return self.reply(200, {"capabilities": (capabilities or {}).get(body["model"], ["completion"])})
                self.reply(404, {"error": "model not found"})

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("OLLAMA_HOST", url)
        return url

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_newest_local_chat_model_is_used_and_reported(ollama):
    ollama(EMBEDDER, CLOUD, OLD, NEW)
    notes = []
    s = new_session(reporter=lambda level, message: notes.append((level, message)))
    assert (s.provider, s.model, s.assistant.model_name) == ("ollama", "b:8b", "b:8b")
    assert [level for level, message in notes if "b:8b" in message] == ["info"]
    assert ollama_server.installed_models() == ["b:8b", "a:4b", CLOUD["name"]]  # arayüz listesi: bulut en sonda


def test_model_that_cannot_chat_is_skipped(ollama):
    ollama(OLD, NEW, capabilities={"b:8b": ["embedding"]})
    assert new_session().model == "a:4b"


def test_given_model_is_never_replaced(ollama, monkeypatch):
    ollama(OLD, NEW)
    assert new_session("ollama", "yok:1b").model == "yok:1b"
    assert new_session(config=make_config(provider={"models": {"ollama": "a:4b"}})).model == "a:4b"
    monkeypatch.setenv("ZINCIR_MODEL", "c")
    assert new_session().model == "c"


@pytest.mark.parametrize("models", [(), (EMBEDDER, CLOUD)])
def test_no_local_model_is_a_clear_error(ollama, models):
    ollama(*models)
    with pytest.raises(ValueError, match="yüklü sohbet modeli bulunamadı.*ollama pull"):
        new_session()
    assert batch(["a"])[0].error_kind == "config"


def test_unreachable_server_is_a_clear_error(ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    with pytest.raises(ValueError, match="ZINCIR_PROVIDER"):
        new_session(config=make_config(ollama={"auto_start": False}))


def test_switching_to_ollama_picks_installed_model(ollama, make_session):
    ollama(OLD, NEW)
    s = make_session()
    assert s.set_provider("ollama") == "b:8b" and s.assistant.model_name == "b:8b"


def test_missing_model_error_names_it(ollama):
    pytest.importorskip("ollama")
    url = ollama(OLD, NEW)
    r = new_session("ollama", "yok:1b", base_url=url).send("a", use_rag=False)
    assert r.error_kind == "request" and r.status == 404
    assert "yok:1b" in r.error and "b:8b, a:4b" in r.error and "ollama pull yok:1b" in r.error
