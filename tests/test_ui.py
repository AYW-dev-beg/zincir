"""zincir ui: sunucu gerçek HTTP ile, model sahte sağlayıcıyla."""
from __future__ import annotations

import base64
import http.client
import json
import sys
import threading

import pytest

from zincir import tool
from zincir.providers import ProviderTimeout
from zincir.testing import FakeProvider, Reply, use_fake_provider
from zincir.ui import _END, MAX_DOCUMENT_CHARS, create_server, match_model


@pytest.fixture
def ui(fake, monkeypatch):
    monkeypatch.setenv("ZINCIR_PROVIDER", "fake")
    monkeypatch.setenv("ZINCIR_MODEL", "m")
    servers = []

    def start(*replies, tools=()):
        fake._queue.extend(replies)
        server = create_server(tools, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return Client(server)

    yield start
    for server in servers:
        server.app.cancel()
        server.shutdown()
        server.server_close()


class Client:
    def __init__(self, server):
        self.server, self.app = server, server.app

    def open(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        headers = {"X-Zincir-Token": self.server.token, **(headers or {})}
        connection.request(method, path, None if body is None else json.dumps(body), {k: v for k, v in headers.items() if v})
        return connection.getresponse()

    def call(self, path, body=None, **kwargs):
        response = self.open("GET" if body is None else "POST", path, body, **kwargs)
        return response.status, json.loads(response.read())

    def events(self, text="x", files=(), on_event=lambda e: None, **body):
        response = self.open("POST", "/api/send", {"text": text, "files": list(files), "provider": "fake", "model": "m", **body})
        assert response.status == 200, response.read()
        out = []
        for line in response:
            event = json.loads(line)
            if event:
                out.append(event)
                on_event(event)
        return out


def upload(name, data, mime=""):
    return {"name": name, "type": mime, "data": base64.b64encode(data).decode()}


def test_turn_streams_steps_and_cost(ui):
    c = ui("merhaba dünya")
    events = c.events("selam")
    assert [e["state"] for e in events if e["type"] == "status"] == ["waiting", "answering"]
    assert "".join(e["text"] for e in events if e["type"] == "text") == "merhaba dünya"
    done = events[-1]
    assert done["type"] == "done" and done["ok"] and done["cost"] is None and done["metrics"]["tokens"] > 0
    assert [m["role"] for m in c.call("/api/state")[1]["transcript"]] == ["user", "assistant"]


@pytest.mark.parametrize("headers, expected", [
    ({"X-Zincir-Token": None}, 401), ({"X-Zincir-Token": "yanlış".encode("utf-8")}, 401),
    ({"Host": "kotu.example:80"}, 403), ({"Origin": "https://kotu.example"}, 403),
])
def test_other_sites_cannot_use_it(ui, fake, headers, expected):
    c = ui()
    for path, body in (("/api/state", None), ("/api/send", {"text": "x"})):
        assert c.call(path, body, headers=headers)[0] == expected
    assert not fake.calls


def test_page_has_no_secret_and_loads_nothing_external(ui, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-gizli")
    c = ui()
    response = c.open("GET", "/", headers={"X-Zincir-Token": None})
    page = response.read().decode()
    assert response.status == 200 and "http" + "://" not in page and "https://" not in page
    assert c.server.token not in page and "__NONCE__" not in page
    assert "default-src 'none'" in response.getheader("Content-Security-Policy")
    status, state = c.call("/api/state")
    assert status == 200 and "sk-gizli" not in json.dumps(state)
    providers = {p["name"]: p["missing_key"] for p in state["providers"]}
    assert providers["openai"] == "" and providers["anthropic"] == "ANTHROPIC_API_KEY"


def test_page_texts_exist(ui):
    import re

    c = ui()
    page = c.server.page
    used = set(re.findall(r'data-(?:t|label)="(\w+)"', page)) | set(re.findall(r"\bS\.(\w+)", page)) | {"run", "deny", "always"}
    assert used <= set(c.call("/api/state")[1]["strings"])


def test_files_and_images(ui, fake):
    c = ui("a", "b")
    c.events("özetle", [upload("not.md", "içerik".encode()), upload("a.png", b"\x89PNG", "image/png")])
    message = fake.calls[0].messages[-1]
    assert message.text.startswith("özetle") and '<dosya ad="not.md">\niçerik' in message.text and message.images[0].data == b"\x89PNG"
    events = c.events("", [upload("uzun.txt", b"a" * (MAX_DOCUMENT_CHARS + 5))])
    assert any("uzun.txt" in e["text"] for e in events if e["type"] == "notice")
    assert c.call("/api/state")[1]["transcript"][0]["files"] == ["a.png", "not.md"]


@pytest.mark.parametrize("body, message", [
    ({"text": " "}, "Boş istek"), ({"text": "x", "provider": "yok", "model": "m"}, "yok"),
    ({"text": "x", "files": [upload("a.bin", b"\0\1")]}, "a.bin"), ({"text": "x", "files": [upload("a.pdf", b"bozuk")]}, "a.pdf"),
])
def test_bad_requests_leave_the_chat_usable(ui, body, message):
    c = ui("tamam")
    status, data = c.call("/api/send", body)
    assert status == 400 and message in data["error"]
    assert c.events()[-1]["ok"]


CALL = [("sil", {"no": 1})]


def test_tool_approval(ui):
    done = []

    @tool(approve=True)
    def sil(no: int) -> str:
        done.append(no)
        return "silindi"

    c = ui(*[r for _ in range(3) for r in (Reply(tool_calls=CALL), "ok")], tools=[sil])
    asked = []

    def reply(**answer):
        def on_event(event):
            if event["type"] == "approval":
                asked.append(event["arguments"])
                c.call("/api/approve", {"id": event["id"], **answer})
        return on_event

    events = c.events(tools=[0], on_event=reply(ok=False))
    assert next(e for e in events if e["type"] == "tool_result")["blocked"] and not done
    c.events(tools=[0], on_event=reply(ok=True, always=True))
    c.events(tools=[0], on_event=reply(ok=False))  # "hep": yeniden sorulmaz
    assert done == [1, 1] and asked == [{"no": 1}] * 2


def test_unselected_tools_are_not_offered(ui, fake):
    c = ui("a", "b")
    names = [t["names"] for t in c.call("/api/state")[1]["tools"]]
    assert names == [["current_time"]]  # klasör verilmedi: dosya araçları listede yok
    c.events()
    c.events(tools=[0])
    assert not fake.calls[0].options.tools and fake.calls[1].options.tools[0].name == "current_time"


def test_cancel_while_waiting_for_approval(ui):
    c = ui(Reply(tool_calls=[("current_time", {})]), "ok")
    events = c.events(tools=[0], on_event=lambda e: e["type"] == "approval" and c.call("/api/cancel", {}))
    assert events[-1]["type"] == "done" and not c.app._pending


def test_one_turn_at_a_time_and_disconnect_stops_it(ui, fake):
    c = ui(Reply("uzun cevap " * 300, delay=0.02), "sonra")
    response = c.open("POST", "/api/send", {"text": "x", "provider": "fake", "model": "m"})
    response.readline()
    assert c.call("/api/send", {"text": "y"})[0] == 409 and c.call("/api/new", {})[0] == 409
    response.close()  # sekme kapandı
    assert c.app._busy.acquire(timeout=5)
    c.app._busy.release()
    assert c.events()[-1]["text"] == "sonra"


def test_switching_model_keeps_memory_and_new_chat_clears_it(ui, fake):
    c = ui("a", "b", "c")
    c.events("bir")
    c.events("iki", model="m2")
    assert fake.calls[1].model == "m2" and "bir" in [m.text for m in fake.calls[1].messages]
    assert c.call("/api/new", {})[0] == 200
    c.events("üç")
    assert "bir" not in [m.text for m in fake.calls[2].messages] and len(c.call("/api/state")[1]["transcript"]) == 2


def test_new_chat_with_another_model_unloads_the_old_one(ui, fake):
    c = ui("a", "b", "c")
    c.events("bir")
    c.call("/api/new", {})
    c.events("iki")
    assert fake.unloaded == []  # aynı model: bellekte kalsın
    c.call("/api/new", {})
    c.events("üç", model="m2")
    assert fake.unloaded == ["m"]


def test_code_runs_and_repeats_the_chat(ui, fake, tmp_path, monkeypatch, capsys):
    (tmp_path / "araclar.py").write_text("from zincir import tool\n@tool\ndef stok() -> int:\n    return 3\n", encoding="utf-8")
    c = ui("a", "b", "c", "d", tools=["araclar.py"])
    tricky = 'tırnak " \' ve \\n """ + __import__("os")'
    c.events(tricky, tools=[0])
    c.events("bak", [upload("not.md", b"icerik"), upload("a.png", b"PNG", "image/png")], tools=[0, 1])
    code = c.call("/api/code")[1]["code"]
    assert "tools=['araclar.py', 'current_time']" in code and "api_key" not in code
    (tmp_path / "not.md").write_text("icerik", encoding="utf-8")
    (tmp_path / "a.png").write_bytes(b"PNG")
    exec(compile(code, "main.py", "exec"), {"__name__": "__main__"})
    assert capsys.readouterr().out.startswith("c\nd\nUSD:")
    first, second = fake.calls[2:4]
    assert first.messages[-1].text == tricky and len(first.options.tools) == 2
    assert "icerik" in second.messages[-1].text and second.messages[-1].images


def test_missing_key_explains_what_to_do(ui):
    c = ui()
    data = c.call("/api/state", headers={"X-Zincir-Token": None})[1]
    assert "terminal" in data["error"].lower() and data["title"] and data["label"] and data["button"]
    assert len(c.server.url) < 40  # dar terminalde tek satıra sığsın


def test_code_before_any_message(ui):
    compile(ui().call("/api/code")[1]["code"], "main.py", "exec")


@pytest.fixture
def ollama(monkeypatch):
    """Yalnızca model listesini veren sahte Ollama; başta kapalıdır, start() ile açılır."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"models": [{"name": "qwen3:1.7b"}, {"name": "gemma3:1b"}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler, bind_and_activate=False)
    server.server_bind()  # adres ayrıldı ama dinlenmiyor: bağlantı reddedilir
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.server_address[1]}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)

    def start(host=None):
        server.server_activate()
        thread.start()

    yield start
    if thread.is_alive():
        server.shutdown()
    server.server_close()


def test_models_are_listed_and_server_is_started(ui, ollama, monkeypatch):
    from zincir import ollama_server
    from zincir.ollama_server import pick_model

    monkeypatch.setattr(ollama_server, "ensure_running", ollama)
    assert ui().call("/api/models", {"provider": "ollama"}) == (200, {
        "models": ["gemma3:1b", "qwen3:1.7b"], "default": pick_model(), "match": ""})
    assert ui().call("/api/models", {"provider": "ollama", "name": "gema3 1b"})[1]["match"] == "gemma3:1b"
    monkeypatch.setenv("ZINCIR_LOCAL_ONLY", "1")
    assert ui().call("/api/models", {"provider": "fake"}) == (200, {"models": [], "default": "", "match": ""})


def test_ollama_default_is_the_one_the_library_picks(ui, monkeypatch):
    from zincir import ollama_server, ui as page

    monkeypatch.setattr(page, "installed_models", lambda *a: ["a:cloud", "b:1b"])
    monkeypatch.setattr(ollama_server, "pick_model", lambda *a: "b:1b")
    assert ui().call("/api/models", {"provider": "ollama"})[1]["default"] == "b:1b"
    c = ui()
    c.app.cfg.provider.models["ollama"] = "c:1b"
    assert c.call("/api/models", {"provider": "ollama"})[1]["default"] == "c:1b"


def test_cloud_models(ui, monkeypatch):
    """Liste bir kez istenir; hata nedeniyle söylenir ve sonra yeniden denenir; local_only iken istek hiç gitmez."""
    calls, answers = [], [ProviderTimeout("süre doldu"), ["claude-sonnet-5-6", "claude-opus-5-6"]]

    def list_models():
        calls.append(1)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    with use_fake_provider(FakeProvider(local=False), name="bulut") as cloud:
        cloud.list_models = list_models
        c = ui()
        status, body = c.call("/api/models", {"provider": "bulut"})
        assert status == 400 and "süre doldu" in body["error"] and "yazabilirsiniz" in body["error"]
        c.app.cfg.provider.models["bulut"] = "claude-opus-5-6"
        assert c.call("/api/models", {"provider": "bulut"}) == (200, {
            "models": ["claude-sonnet-5-6", "claude-opus-5-6"], "default": "claude-opus-5-6", "match": ""})
        assert c.call("/api/models", {"provider": "bulut", "name": "sonet 5.6"})[1]["match"] == "claude-sonnet-5-6"
        assert len(calls) == 2
        monkeypatch.setenv("ZINCIR_LOCAL_ONLY", "1")
        assert ui().call("/api/models", {"provider": "bulut"})[1]["models"] == [] and len(calls) == 2


@pytest.mark.parametrize("text, expected", [
    ("sonet 5.6", "claude-sonnet-5-6"), ("Claude Sonnet 5.6", "claude-sonnet-5-6"), ("CLAUDE-OPUS-5-6", "claude-opus-5-6"),
    ("haiku", "claude-haiku-5-5"), ("haiku 4.5", ""), ("sonnet", ""), ("5.6", ""), ("claude 5.6", ""), ("sonnet 5", "claude-sonnet-5"),
    ("sonnet 4.5", "claude-sonnet-4-5-20250929"), ("gpt 5", "gpt-5"), ("gpt5 mini", "gpt-5-mini"), ("gpt 4o", "gpt-4o"),
    ("gpt 6", ""), ("bambaşka", ""), (" ", ""),
])
def test_approximate_model_names(text, expected):
    models = ["claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5", "claude-sonnet-5", "claude-sonnet-4-5-20250929",
              "gpt-5-2025-08-07", "gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-4o", "gpt-4o-mini"]
    assert match_model(text, models) == expected


def test_models_error_says_why(ui, ollama, monkeypatch):
    from zincir import ollama_server

    def fail(host=None):
        raise ConnectionError("Ollama kurulu değil")

    monkeypatch.setattr(ollama_server, "ensure_running", fail)
    assert ui().call("/api/models", {"provider": "ollama"}) == (400, {"error": "Ollama kurulu değil"})


def test_context_option_reaches_the_model(monkeypatch):
    from zincir import __main__ as entry
    from zincir import ui as module
    from zincir.settings import make_config

    monkeypatch.setenv("ZINCIR_NUM_CTX", "1")  # test bitince eski hâline dönsün
    monkeypatch.setattr(module, "run_ui", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["zincir", "ui", "--context", "4096"])
    entry.main()
    assert make_config().ollama.num_ctx == 4096


def test_command_line(fake, monkeypatch, capsys):
    from zincir import __main__ as entry
    from zincir import ui as module

    def stop(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(module._Server, "serve_forever", stop)
    monkeypatch.setattr(sys, "argv", ["zincir", "ui", "--no-browser", "--port", "0", "--tools", "current_time"])
    entry.main()
    assert "http://127.0.0.1:" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["zincir", "ui", "--tools", "yok.py"])
    with pytest.raises(SystemExit, match="yok.py"):
        entry.main()


def test_missing_provider_package_is_shown(ui, monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setenv("OPENAI_API_KEY", "paketsiz-ui")
    c = ui("sonra çalışır")
    status, body = c.call("/api/send", {"text": "x", "provider": "openai", "model": "m"})
    assert status == 400 and "pip install zincir[openai]" in body["error"]
    assert c.events()[-1]["ok"]


def test_asks_before_the_chat_leaves_the_device(ui, fake):
    with use_fake_provider(FakeProvider(local=False), name="bulut") as cloud:
        c = ui()
        leave = {"text": "devam", "provider": "bulut", "model": "m"}
        c.events("sır")
        status, answer = c.call("/api/send", leave)
        assert status == 409 and answer["confirm"] and "bulut/m" in answer["error"] and not cloud.calls
        state = c.call("/api/state")[1]
        assert state["provider"] == "fake" and len(state["transcript"]) == 2  # onaylanmayan mesaj iz bırakmaz
        assert c.events(**leave, confirmed=True)[-1]["ok"]
        assert [m.text for m in cloud.calls[0].messages if m.role == "user"] == ["sır", "devam"]
        assert c.events(**{**leave, "model": "m2"})[-1]["ok"]  # aynı sağlayıcı: yeniden sorulmaz
        c.events("yerele dön")
        assert c.call("/api/send", leave)[0] == 409  # arada yerelde yazılanlar buluta ilk kez gidecek
        c.call("/api/new", {})
        assert c.events(**leave)[-1]["ok"]  # boş sohbet: gidecek geçmiş yok


def test_local_only_page(ui, monkeypatch):
    monkeypatch.setenv("ZINCIR_LOCAL_ONLY", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    with use_fake_provider(FakeProvider(local=False), name="bulut") as cloud:
        c = ui()
        state = c.call("/api/state")[1]
        blocked = {p["name"] for p in state["providers"] if p["blocked"]}
        assert state["local_only"] and {"bulut", "openai", "anthropic"} <= blocked and not blocked & {"fake", "ollama"}
        c.events("sır")
        status, answer = c.call("/api/send", {"text": "x", "provider": "bulut", "model": "m", "confirmed": True})
        assert status == 400 and "local_only" in answer["error"] and not cloud.calls
        assert "local_only=True" in c.call("/api/code")[1]["code"]


def test_reader_stays_on_its_own_turn(ui):
    """Eski turun okuyucusu, hemen ardından başlayan turun olaylarını almaz."""
    app = ui("bir", "iki").app
    body = {"text": "x", "provider": "fake", "model": "m"}
    first = app.send(body)
    while not (isinstance(event := first(5), dict) and event["type"] == "done"):
        pass
    second = app.send(body)
    assert first(5) is _END
    while not (isinstance(event := second(5), dict) and event["type"] == "done"):
        pass
    assert event["text"] == "iki"


@pytest.mark.parametrize("path", ["/api/cancel", "/api/new"])
def test_unused_body_is_read(ui, path):
    """Gövdeyi kullanmayan yollar da okur; yoksa bağlantı kopar (Windows'ta "{}" ile bile arada bir)."""
    assert ui().call(path, {"x": "x" * 5_000_000}) == (200, {})


def test_rejected_upload_still_gets_the_reason(ui):
    """Gövde okunmadan kapatılsaydı istemci 401 yerine kopmuş bağlantı görürdü."""
    c = ui()
    status, answer = c.call("/api/send", {"text": "x" * 5_000_000}, headers={"X-Zincir-Token": None})
    assert status == 401 and answer["error"]
