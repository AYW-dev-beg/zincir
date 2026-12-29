"""local_only: cihazdan çıkacak hiçbir model çağrısı gönderilmez."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from zincir import KnowledgeBase, batch, new_session
from zincir.embeddings import GeminiEmbedder, OllamaEmbedder, OpenAIEmbedder, embedder_from_config
from zincir.providers import runs_locally
from zincir.settings import make_config
from zincir.testing import FakeProvider, HashEmbedder, use_fake_provider


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("ZINCIR_PROVIDER", "ZINCIR_MODEL", "ZINCIR_LOCAL_ONLY", "OLLAMA_HOST", "OLLAMA_BASE_URL",
                 "OPENAI_BASE_URL", "VLLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def cloud():
    """Bulut sağlayıcısı gibi davranan sahte sağlayıcı."""
    with use_fake_provider(FakeProvider(local=False), name="bulut") as provider:
        yield provider


@pytest.fixture
def ollama(monkeypatch):
    """Sahte Ollama. gizli: adı yerel görünen ama Ollama'nın bulutunda çalışan model."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"models": [{"name": "yerel:1b"}, {"name": "gizli:latest", "remote_host": "https://ollama.com"}]})

        def do_POST(self):
            asked.append(self.path)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply({"remote_model": "x"} if body.get("model") == "takma" else {})

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.server_port}")
    yield asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("name, url, expected", [
    ("ollama", None, True), ("ollama", "http://localhost:11434", True), ("ollama", "http://192.168.1.5:11434", False),
    ("ollama", "https://ollama.com", False), ("vllm", None, True), ("vllm", "http://gpu.example/v1", False),
    ("openai", None, False), ("openai", "http://127.0.0.1:1234/v1", True), ("openai", "http://localhost@kotu.example/v1", False),
    ("openai", "http://localhost.kotu.example/v1", False), ("openrouter", None, False),
    ("anthropic", None, False), ("anthropic", "http://localhost:1", False), ("gemini", None, False),
])
def test_what_counts_as_local(name, url, expected):
    cfg = make_config(provider={"base_urls": {name: url}} if url else {})
    assert runs_locally(cfg, name, "m", ask_server=False) is expected


def test_remote_ollama_host_variable(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "10.0.0.2")
    assert not runs_locally(make_config(), "ollama", "m", ask_server=False)


def test_new_session_refuses_cloud(cloud):
    with pytest.raises(ValueError, match="bulut/m.*hiçbir şey gönderilmedi"):
        new_session("bulut", "m", local_only=True)
    with pytest.raises(ValueError, match="local_only"):  # anahtar olmasa da neden doğru söylenir
        new_session("anthropic", "m", local_only=True)
    assert batch(["a"], "bulut", "m", local_only=True)[0].error_kind == "config"
    assert not cloud.calls


def test_every_way_to_switch_is_refused(make_session, fake, cloud):
    s = make_session("bir", "iki", local_only=True)
    assert s.send("sır").ok
    with pytest.raises(ValueError, match="local_only"):
        s.set_provider("bulut", "m")
    assert s.send("sır", provider_name="bulut", model_name="m").error_kind == "config"
    assert s.send("/provider bulut m", allow_commands=True).error_kind == "command"
    assert (s.provider, s.model) == ("fake", "fake-model") and s.send("devam").text == "iki"
    assert not cloud.calls


def test_turned_on_later_stops_the_next_turn_and_summary(cloud, fake):
    s = new_session("bulut", "m")
    assert s.send("a").ok
    s.cfg.local_only = True
    assert s.send("b").error_kind == "config" and len(cloud.calls) == 1
    s.assistant.memory.should_summarize = lambda: True  # yerel tur, ama özet oturumun (bulut) modeline giderdi
    r = s.send("c", provider_name="fake", model_name="m")
    assert r.ok and len(cloud.calls) == 1 and any("local_only" in w for w in r.warnings)


def test_ollama_cloud_models_are_refused(ollama, monkeypatch):
    with pytest.raises(ValueError, match="local_only"):
        new_session("ollama", "gpt-oss:120b-cloud", local_only=True)
    s = new_session("ollama", "yerel:1b", local_only=True)
    with pytest.raises(ValueError, match="local_only"):
        s.set_model("x:cloud")
    assert s.model == "yerel:1b"
    for name in ("gizli", "takma"):  # addan anlaşılmaz, sunucuya sorulur
        r = new_session("ollama", name, local_only=True).send("sır", use_rag=False)
        assert r.error_kind == "config" and name in r.error
    assert "/api/chat" not in ollama
    assert runs_locally(make_config(), "ollama", "yerel:1b")


def test_unreachable_ollama_is_a_retryable_connection_error(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    s = new_session("ollama", "m", local_only=True, config=make_config(ollama={"auto_start": False}))
    r = s.send("a", use_rag=False)
    assert r.error_kind == "connection" and r.retryable


def test_cloud_embedders_are_refused(monkeypatch, fake):
    assert OllamaEmbedder().local and not OllamaEmbedder(host="http://10.0.0.2").local
    assert not OpenAIEmbedder().local and OpenAIEmbedder(base_url="http://localhost:8000/v1").local
    assert not GeminiEmbedder().local
    with pytest.raises(ValueError, match="gömücüsü"):
        embedder_from_config(make_config(local_only=True, rag={"embedder": "openai"}))
    with pytest.raises(ValueError, match="gömücüsü"):
        new_session("fake", "m", local_only=True, knowledge=KnowledgeBase(OpenAIEmbedder()))
    assert new_session("fake", "m", local_only=True, knowledge=KnowledgeBase(HashEmbedder())).send("a").ok


@pytest.mark.parametrize("value, expected", [("1", True), ("true", True), ("evet", True), ("0", False), ("False", False), ("", False)])
def test_environment_variable(monkeypatch, value, expected):
    monkeypatch.setenv("ZINCIR_LOCAL_ONLY", value)
    assert make_config().local_only is expected
