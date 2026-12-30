"""Tool calling'in tel biçimi: gerçek SDK'lar (openai, anthropic, google-genai, ollama) + yerel sahte HTTP sunucusu.
SDK kurulu değilse ilgili test atlanır. Yanıtlar sağlayıcı belgelerindeki akış biçiminde elle yazılmıştır."""
from __future__ import annotations

import base64
import json
import itertools
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from zincir import new_session, providers


def hava(sehir: str) -> str:
    """Hava durumu."""
    return f"{sehir}: yağmurlu"


@pytest.fixture
def server():
    """replies: sırayla dönecek gövdeler; requests: gelen (yol, JSON gövde)."""
    class State:
        replies: list = []
        requests: list = []
        headers: list = []

    state = State()
    state.replies, state.requests, state.headers = [], [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state.headers.append(self.headers)
            state.requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = state.replies.pop(0).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson" if "/api/chat" in self.path else "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            state.headers.append(self.headers)
            state.requests.append((self.path, None))
            status, answer = state.replies.pop(0)
            body = json.dumps(answer).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args): ...

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{httpd.server_port}"
    yield state
    httpd.shutdown()


@pytest.fixture
def tick(monkeypatch):
    """Her okunuşta bir saniye ilerleyen saat: üretimin başlangıcı görülmediyse eval_sec 0 kalır."""
    clock = itertools.count()
    monkeypatch.setattr(providers, "time", SimpleNamespace(perf_counter=lambda: float(next(clock)), time=lambda: 0.0,
                                                           sleep=lambda seconds: None))


def sse(*items, named=False):
    return "".join((f"event: {i['type']}\n" if named else "") + f"data: {json.dumps(i)}\n\n" for i in items)


def check(r, expected="Al."):
    assert r.ok, (r.error_kind, r.error)
    assert r.text == expected
    assert [(x.name, x.arguments, x.ok) for x in r.tool_runs] == [("hava", {"sehir": "Ankara"}, True)] * len(r.tool_runs)


def _openai_replies(reasoning=None):
    def chunk(delta, finish=None):
        return {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    usage = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
             "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
    first = [chunk({"role": "assistant", "content": None})]
    if reasoning:
        first.append(chunk({"reasoning_content": reasoning}))
    for i, cid in enumerate(("c1", "c2")):  # iki paralel çağrı, argümanlar parça parça
        first += [chunk({"tool_calls": [{"index": i, "id": cid, "type": "function", "function": {"name": "hava", "arguments": ""}}]}),
                  chunk({"tool_calls": [{"index": i, "function": {"arguments": '{"sehir": '}}]}),
                  chunk({"tool_calls": [{"index": i, "function": {"arguments": '"Ankara"}'}}]})]
    first += [chunk({}, "tool_calls"), usage]
    return [sse(*first), sse(chunk({"role": "assistant", "content": "Al."}), chunk({}, "stop"), usage)]


def test_openai(server, tick):
    pytest.importorskip("openai")
    server.replies = _openai_replies()
    r = new_session("openai", "gpt-5-mini", api_key="x", base_url=server.url).send("?", tools=[hava], use_rag=False)
    check(r)
    assert r.usage.prompt_tokens == 20 and r.usage.eval_sec == 2.0  # araç çağrısının üretimi de ölçülür
    (_, first), (_, second) = server.requests
    assert first["tools"][0]["function"]["parameters"]["required"] == ["sehir"]
    assistant, one, two = second["messages"][-3:]
    assert [c["id"] for c in assistant["tool_calls"]] == ["c1", "c2"] and "reasoning_content" not in assistant
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"sehir": "Ankara"}
    assert (one["role"], one["tool_call_id"], two["tool_call_id"]) == ("tool", "c1", "c2") and "yağmurlu" in one["content"]


def test_deepseek_returns_reasoning(server):
    pytest.importorskip("openai")
    server.replies = _openai_replies("düşünce") + _openai_replies()
    s = new_session("deepseek", "deepseek-chat", api_key="x", base_url=server.url)
    check(s.send("?", tools=[hava], use_rag=False))
    assert "thinking" not in server.requests[0][1]
    assert server.requests[1][1]["messages"][-3]["reasoning_content"] == "düşünce"
    check(s.send("?", tools=[hava], use_rag=False))  # geçmişte düşünme metni yok: düşünme kapatılır (yoksa 400)
    assert server.requests[2][1]["thinking"] == {"type": "disabled"} == server.requests[3][1]["thinking"]


def test_anthropic(server, tick):
    pytest.importorskip("anthropic")

    def message(*blocks, stop):
        out = [{"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c",
                "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}}]
        for i, (block, deltas) in enumerate(blocks):
            out.append({"type": "content_block_start", "index": i, "content_block": block})
            out += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
            out.append({"type": "content_block_stop", "index": i})
        out += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 5}},
                {"type": "message_stop"}]
        return sse(*out, named=True)

    server.replies = [
        message(({"type": "thinking", "thinking": "", "signature": ""},
                 [{"type": "thinking_delta", "thinking": "bakayım"}, {"type": "signature_delta", "signature": "IMZA"}]),
                ({"type": "redacted_thinking", "data": "GIZLI"}, []),
                ({"type": "tool_use", "id": "t1", "name": "hava", "input": {}},
                 [{"type": "input_json_delta", "partial_json": '{"sehir":'}, {"type": "input_json_delta", "partial_json": ' "Ankara"}'}]),
                stop="tool_use"),
        message(({"type": "text", "text": ""}, [{"type": "text_delta", "text": "Al."}]), stop="end_turn"),
    ]
    s = new_session("anthropic", "claude-opus-5-6", api_key="x", base_url=server.url, think=True)
    r = s.send("?", tools=[hava], use_rag=False)
    check(r)
    assert r.usage.eval_sec == 2.0
    (_, first), (_, second) = server.requests
    assert first["tools"][0]["input_schema"]["properties"] == {"sehir": {"type": "string"}}
    assistant, result = second["messages"][-2:]
    assert assistant["content"] == [
        {"type": "thinking", "thinking": "bakayım", "signature": "IMZA"}, {"type": "redacted_thinking", "data": "GIZLI"},
        {"type": "tool_use", "id": "t1", "name": "hava", "input": {"sehir": "Ankara"}}]
    assert result["role"] == "user" and result["content"][0]["tool_use_id"] == "t1" and not result["content"][0]["is_error"]


def test_gemini(server, tick):
    pytest.importorskip("google.genai")
    signature = base64.b64encode(b"imza").decode()
    meta = {"promptTokenCount": 10, "candidatesTokenCount": 5}

    def reply(*parts):
        return sse({"candidates": [{"content": {"role": "model", "parts": list(parts)}}], "usageMetadata": meta})

    call = {"functionCall": {"name": "hava", "args": {"sehir": "Ankara"}}}
    server.replies = [reply({**call, "thoughtSignature": signature}, call), reply({"text": "Al."})]
    s = new_session("gemini", "gemini-3-pro", api_key="x", base_url=server.url)
    r = s.send("?", tools=[hava], use_rag=False)
    check(r)
    assert len(r.tool_runs) == 2 and r.usage.eval_sec == 2.0
    (_, first), (_, second) = server.requests
    assert first["tools"][0]["functionDeclarations"][0]["name"] == "hava"
    model, results = second["contents"][-2:]
    assert model["parts"][0]["thoughtSignature"] == signature and "thoughtSignature" not in model["parts"][1]
    assert "id" not in model["parts"][0]["functionCall"]  # kendi ürettiğimiz kimlik gönderilmez
    assert [p["functionResponse"]["response"]["result"] for p in results["parts"]] == ["Ankara: yağmurlu"] * 2


def test_anthropic_hidden_thinking_counts_as_generation(server, monkeypatch):
    """Düşünme bloğu metinsiz başlar: süre ilk metinden değil bloğun başından ölçülür, yoksa hız şişer."""
    pytest.importorskip("anthropic")
    now = [0.0]
    monkeypatch.setattr(providers, "time", SimpleNamespace(perf_counter=lambda: now[0]))

    def event(type, **fields):
        return SimpleNamespace(type=type, **fields)

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args): ...

        def __iter__(self):
            for at, item in [
                (1.0, event("content_block_start")),
                (4.0, event("content_block_delta", delta=SimpleNamespace(type="text_delta", text="Al."))),
                (5.0, event("message_delta", usage=SimpleNamespace(output_tokens=400))),
            ]:
                now[0] = at
                yield item

    provider = new_session("anthropic", "claude-haiku-5-5", api_key="x", base_url=server.url).assistant.provider
    monkeypatch.setattr(provider, "_sdk", SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Stream())))
    usage = [e.usage for e in provider.stream("claude-haiku-5-5", [{"role": "user", "content": "?"}]) if e.usage][-1]
    assert (usage.prompt_sec, usage.eval_sec, usage.generation_tokens) == (1.0, 4.0, 400)


def test_ollama_first_token_is_measured(monkeypatch):
    """İstem önbellekten gelince Ollama işleme süresini sıfıra yakın bildirir; ilk token süresi ölçülür."""
    now = [0.0]
    monkeypatch.setattr(providers.time, "perf_counter", lambda: now[0])

    def chat(**kwargs):
        for at, chunk in [
            (0.25, {"message": {"content": "Se"}}),
            (0.5, {"message": {"content": "lam"}}),
            (0.75, {"done": True, "load_duration": 50_000_000, "prompt_eval_duration": 30_000, "eval_duration": 500_000_000}),
        ]:
            now[0] = at
            yield chunk

    monkeypatch.setattr(providers, "_ollama", lambda: SimpleNamespace(Client=lambda **kw: SimpleNamespace(chat=chat)))
    events = providers.OllamaProvider().stream("m", [{"role": "user", "content": "?"}])
    usage = [e.usage for e in events if e.usage][-1]
    assert usage.load_sec == 0.05 and usage.prompt_sec == pytest.approx(0.2)


def test_ollama(server):
    pytest.importorskip("ollama")

    def lines(*messages):
        rows = [{"model": "m", "created_at": "2026-01-01T00:00:00Z", "message": {"role": "assistant", **m}, "done": False}
                for m in messages]
        rows.append({**rows[-1], "message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 10, "eval_count": 5})
        return "".join(json.dumps(r) + "\n" for r in rows)

    server.replies = [lines({"content": "", "thinking": "bakayım"},
                            {"content": "", "tool_calls": [{"function": {"name": "hava", "arguments": {"sehir": "Ankara"}}}]}),
                      lines({"content": "Al."})]
    check(new_session("ollama", "qwen3", think=True, base_url=server.url).send("?", tools=[hava], use_rag=False))
    second = server.requests[1][1]
    assert second["messages"][-1] == {"role": "tool", "tool_name": "hava", "content": "Ankara: yağmurlu"}
    assert second["messages"][-2]["thinking"] == "bakayım"
    assert second["messages"][-2]["tool_calls"][0]["function"] == {"name": "hava", "arguments": {"sehir": "Ankara"}}


# ── token sınırında kesilen cevap: her sağlayıcının kendi bitiş nedeni ──
def _warned(r):
    assert r.ok and r.text == "Yar", (r.error_kind, r.error)
    return any("max_output_tokens" in w for w in r.warnings)


@pytest.mark.parametrize("finish, expected", [("length", True), ("stop", False)])
def test_openai_truncated(server, finish, expected):
    pytest.importorskip("openai")
    chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "Yar"}, "finish_reason": finish}]}
    server.replies = [sse(chunk)]
    s = new_session("openai", "gpt-5-mini", api_key="x", base_url=server.url)
    assert _warned(s.send("?", use_rag=False)) is expected


@pytest.mark.parametrize("reason, expected", [("max_tokens", True), ("end_turn", False)])
def test_anthropic_truncated(server, reason, expected):
    pytest.importorskip("anthropic")
    server.replies = [sse(
        {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [],
                                              "stop_reason": None, "stop_sequence": None,
                                              "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Yar"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"}, named=True)]
    s = new_session("anthropic", "claude-haiku-5-5", api_key="x", base_url=server.url)
    assert _warned(s.send("?", use_rag=False)) is expected


@pytest.mark.parametrize("reason, expected", [("MAX_TOKENS", True), ("STOP", False)])
def test_gemini_truncated(server, reason, expected):
    pytest.importorskip("google.genai")
    server.replies = [sse({"candidates": [{"content": {"role": "model", "parts": [{"text": "Yar"}]}, "finishReason": reason}]})]
    s = new_session("gemini", "gemini-2.5-flash", api_key="x", base_url=server.url)
    assert _warned(s.send("?", use_rag=False)) is expected


@pytest.mark.parametrize("reason, expected", [("length", True), ("stop", False)])
def test_ollama_truncated(server, reason, expected):
    pytest.importorskip("ollama")
    server.replies = [json.dumps({"model": "m", "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": reason,
                                  "message": {"role": "assistant", "content": "Yar"}}) + "\n"]
    s = new_session("ollama", "qwen3", base_url=server.url)
    assert _warned(s.send("?", use_rag=False)) is expected


def test_timeout_setting_reaches_sdk():
    from zincir.settings import make_config

    for name, package in (("openai", "openai"), ("anthropic", "anthropic"), ("ollama", "ollama")):
        pytest.importorskip(package)
        s = new_session(name, "m", api_key="x", config=make_config(provider={"timeout": 7}))
        provider = s.assistant.provider
        if name == "ollama":
            assert provider._client()._client.timeout.read == 7
        else:
            assert provider._sdk.timeout == 7


def test_ollama_timeout_is_reported():
    pytest.importorskip("ollama")
    from zincir.settings import make_config

    with socket.create_server(("127.0.0.1", 0)) as silent:  # bağlantıyı kabul eder, cevap vermez
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        r = new_session("ollama", "m", base_url=url, config=make_config(provider={"timeout": 0.3})).send("?", use_rag=False)
    assert r.error_kind == "timeout" and r.retryable


# ── iptal: ilk parça gelmeden bağlantı kapanır, istek yinelenmez ──
@pytest.fixture
def silent():
    """İsteği alır, cevap vermez. requests: gelen istek sayısı; closed: istemci bağlantıyı kapattı."""
    listener = socket.create_server(("127.0.0.1", 0))
    state = SimpleNamespace(url=f"http://127.0.0.1:{listener.getsockname()[1]}", requests=[],
                            received=threading.Event(), closed=threading.Event())

    def handle(connection):
        with connection:
            while True:
                try:
                    data = connection.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    return state.closed.set()
                if data.startswith(b"POST"):
                    state.requests.append(data)
                    state.received.set()

    def accept():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=handle, args=(connection,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    yield state
    listener.close()


@pytest.mark.parametrize("name, package, model, paid", [
    ("openai", "openai", "gpt-5-mini", True), ("anthropic", "anthropic", "claude-haiku-5-5", True),
    ("gemini", "google.genai", "gemini-2.5-flash", True), ("ollama", "ollama", "m", False),
])
def test_cancel_closes_connection_before_first_token(silent, name, package, model, paid):
    pytest.importorskip(package)
    s = new_session(name, model, api_key="x", base_url=silent.url)
    cancel = threading.Event()
    threading.Thread(target=lambda: (silent.received.wait(10), cancel.set()), daemon=True).start()
    r = s.send("?", cancel=cancel, use_rag=False)
    assert r.error_kind == "cancelled", (r.error_kind, r.error)
    assert silent.closed.wait(5)
    assert any("ücret yazmış olabilir" in w for w in r.warnings) is paid
    time.sleep(1.5)  # SDK'ların yeniden deneme beklemesinden uzun
    assert len(silent.requests) == 1


def test_anthropic_reports_input_before_text(server):
    """Gerçek SDK: girdi (önbellek dahil) ilk metinden önce gelir, sondaki kesin sayı onun yerine geçer."""
    pytest.importorskip("anthropic")
    server.replies = [sse(
        {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [],
         "stop_reason": None, "stop_sequence": None,
         "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Al."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 4}},
        {"type": "message_stop"}, named=True)]
    provider = new_session("anthropic", "claude-haiku-5-5", api_key="x", base_url=server.url).assistant.provider
    first, *middle, last = provider.stream("claude-haiku-5-5", [{"role": "user", "content": "?"}])
    assert first.usage.partial and first.usage.prompt_tokens == 15 and [e.content for e in middle] == ["Al."]
    assert not last.usage.partial and (last.usage.prompt_tokens, last.usage.generation_tokens) == (15, 4)


def test_client_still_works_after_abort(silent, server):
    """İptal yalnızca o isteği keser; aynı istemci sonraki turda çalışır, bağlantı da yeniden kullanılır."""
    pytest.importorskip("openai")
    s = new_session("openai", "gpt-5-mini", api_key="x", base_url=silent.url)
    provider = s.assistant.provider
    cancel = threading.Event()
    threading.Thread(target=lambda: (silent.received.wait(10), cancel.set()), daemon=True).start()
    assert s.send("?", cancel=cancel, use_rag=False).error_kind == "cancelled"
    provider._sdk.base_url = server.url
    done = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": {"content": "Al."}, "finish_reason": "stop"}]}
    server.replies = [sse(done), sse(done)]
    for _ in range(2):
        r = s.send("?", cancel=threading.Event(), use_rag=False)
        assert r.ok and r.text == "Al." and r.warnings == [], (r.error, r.warnings)


# ── model listesi ──
def _openai_rows(*rows):
    return {"object": "list", "data": [{"object": "model", **row} for row in rows]}


@pytest.mark.parametrize("name, package, reply, expected", [
    ("openai", "openai", _openai_rows({"id": "eski", "created": 1}, {"id": "text-embedding-3-small", "created": 3},
                                      {"id": "gpt-4o-mini-tts", "created": 3}, {"id": "yeni", "created": 2}), ["yeni", "eski"]),
    ("together", "openai", [{"id": "a", "type": "chat"}, {"id": "b", "type": "image"}], ["a"]),  # düz liste
    ("mistral", "openai", _openai_rows({"id": "a", "capabilities": {"completion_chat": True}},
                                       {"id": "b", "capabilities": {"completion_chat": False}}), ["a"]),
    ("openrouter", "openai", _openai_rows({"id": "x/a", "architecture": {"output_modalities": ["text"]}},
                                          {"id": "x/b", "architecture": {"output_modalities": ["image"]}}), ["x/a"]),
    ("anthropic", "anthropic", {"data": [{"type": "model", "id": i, "display_name": i, "created_at": "2026-01-01T00:00:00Z"} for i in "ab"],
                                "has_more": False, "first_id": "a", "last_id": "b"}, ["a", "b"]),
    ("gemini", "google.genai", {"models": [
        {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
        {"name": "models/gemini-2.5-flash-image", "supportedGenerationMethods": ["generateContent"]}]}, ["gemini-3.8-flash"]),
])
def test_list_models(server, name, package, reply, expected):
    pytest.importorskip(package)
    provider = new_session(name, "m", api_key="x", base_url=server.url).assistant.provider
    server.replies = [(200, reply), (401, {"error": {"message": "anahtar geçersiz", "type": "x", "code": 401}})]
    assert provider.list_models() == expected
    with pytest.raises(providers.ProviderAuthError):
        provider.list_models()
    assert len(server.requests) == 2 and all("models" in path for path, _ in server.requests)


# ── adaptörün gönderdiği bütün parametreleri SDK kabul ediyor mu (pyproject.toml'daki alt sınırlar buna dayanır) ──
def _minimal_reply(name):
    if name == "ollama":
        return json.dumps({"model": "m", "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": "stop",
                           "message": {"role": "assistant", "content": '{"a": 1}'}}) + "\n"
    if name == "openai":
        return sse({"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                    "choices": [{"index": 0, "delta": {"content": '{"a": 1}'}, "finish_reason": "stop"}]})
    if name == "gemini":
        return sse({"candidates": [{"content": {"role": "model", "parts": [{"text": '{"a": 1}'}]}, "finishReason": "STOP"}]})
    return sse(
        {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [],
                                              "stop_reason": None, "stop_sequence": None,
                                              "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": '{"a": 1}'}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"}, named=True)


@pytest.mark.parametrize("name, package, models", [
    ("openai", "openai", ["gpt-5-mini", "gpt-4o"]),
    ("anthropic", "anthropic", ["claude-haiku-5-5", "claude-sonnet-4-5"]),
    ("gemini", "google.genai", ["gemini-3-pro", "gemini-2.5-flash"]),
    ("ollama", "ollama", ["gpt-oss", "qwen3"]),
])
def test_sdk_accepts_every_option(server, name, package, models):
    pytest.importorskip(package)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    for model in models:
        s = new_session(name, model, api_key="x", base_url=server.url)
        options = {"temperature": 0.2, "top_p": 0.5, "top_k": 5, "max_output_tokens": 9000, "seed": 1, "stop": ["DUR"]}
        for extra in ({"schema": schema, "schema_retries": 0}, {"think_override": "low"}, {"think_override": True, "schema": schema},
                      {"tools": [hava], "think_override": "high"}):
            server.replies = [_minimal_reply(name)]
            r = s.send("?", options=options, use_rag=False, **extra)
            assert r.ok and not r.warnings, (model, extra, r.error_kind, r.error, r.warnings)


def test_anthropic_sampling_reaches_old_models(server):
    """Örnekleme alanları istek gövdesine girer; yeni modellere gönderilmez."""
    pytest.importorskip("anthropic")
    server.replies = [_minimal_reply("anthropic")] * 2
    for model in ("claude-sonnet-4-5", "claude-haiku-5-5"):
        s = new_session("anthropic", model, api_key="x", base_url=server.url)
        assert s.send("?", options={"temperature": 0.2, "top_k": 5}, use_rag=False).ok
    old, new = (body for _, body in server.requests)
    assert (old["temperature"], old["top_k"]) == (0.2, 5) and not {"temperature", "top_k"} & set(new)
    assert server.headers[0]["anthropic-version"] == "2023-06-01"  # yeni API sürümü bu alanları reddeder
