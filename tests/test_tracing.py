"""OpenTelemetry span'leri (opentelemetry-sdk kuruluysa)."""
from __future__ import annotations

import asyncio
import json

import pytest

from zincir import asend, send, send_stream, tracing
from zincir.providers import ProviderRateLimit
from zincir.testing import Reply

sdk = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.set_tracer(provider.get_tracer("zincir"))
    yield exporter
    tracing.reset_tracer()


def by_name(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


def test_turn_and_chat_spans(make_session, spans):
    from zincir.providers import Usage

    s = make_session(Reply("merhaba", usage=Usage(prompt_tokens=12, generation_tokens=3)))
    send(s, "selam", use_rag=False)
    found = by_name(spans)
    turn, chat = found["zincir.turn"], found["chat fake-model"]
    assert chat.parent.span_id == turn.context.span_id and chat.kind == SpanKind.CLIENT
    assert chat.attributes["gen_ai.operation.name"] == "chat"
    assert chat.attributes["gen_ai.provider.name"] == "fake"
    assert chat.attributes["gen_ai.request.model"] == "fake-model"
    assert (chat.attributes["gen_ai.usage.input_tokens"], chat.attributes["gen_ai.usage.output_tokens"]) == (12, 3)
    assert "gen_ai.input.messages" not in chat.attributes  # içerik varsayılan olarak kaydedilmez
    assert turn.attributes["zincir.turn.ok"] is True and turn.attributes["zincir.trusted"] is True


def test_content_capture_opt_in(make_session, spans, monkeypatch):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    s = make_session("cevap")
    send(s, "gizli soru", use_rag=False)
    chat = by_name(spans)["chat fake-model"]
    inputs = json.loads(chat.attributes["gen_ai.input.messages"])
    assert inputs[-1] == {"role": "user", "parts": [{"type": "text", "content": "gizli soru"}]}
    assert json.loads(chat.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == "cevap"


def test_failed_turn_marks_error(make_session, spans):
    s = make_session(ProviderRateLimit("yavaş"))
    send(s, "x", use_rag=False)
    found = by_name(spans)
    assert found["zincir.turn"].status.status_code == StatusCode.ERROR
    assert found["zincir.turn"].attributes["error.type"] == "rate_limit"
    assert found["chat fake-model"].status.status_code == StatusCode.ERROR  # istisna kaydedildi


def test_retrieve_and_code_spans(make_session, spans):
    class Engine:
        def hybrid_search(self, query, top_k):
            return [{"id": 1, "rank": 1, "text": "bağlam", "relevant": True}]

    s = make_session("```python\nprint(1)\n```", code_policy="always")
    s.engine = Engine()
    send(s, "x")
    found = by_name(spans)
    assert found["zincir.retrieve"].attributes["zincir.rag.context"] is True
    code = found["zincir.code.execute"]
    assert code.attributes["zincir.code.executor"] == "local" and code.attributes["zincir.code.success"] is True
    assert found["zincir.turn"].attributes["zincir.trusted"] is False  # RAG bağlamı


def test_phases_and_threads(make_session, spans):
    s = make_session("", "kurtarma", "akış")
    send(s, "x", use_rag=False)
    phases = [sp.attributes["zincir.phase"] for sp in spans.get_finished_spans() if sp.name.startswith("chat ")]
    assert phases == ["answer", "recovery"]
    list(send_stream(s, "y", use_rag=False))  # iş parçacığında da span üretilir
    assert len([sp for sp in spans.get_finished_spans() if sp.name == "zincir.turn"]) == 2


def test_async_keeps_parent_context(make_session, spans):
    s = make_session("a")
    tracer = tracing.get_tracer()

    async def main():
        with tracer.start_as_current_span("uygulama"):
            await asend(s, "x", use_rag=False)

    asyncio.run(main())
    found = by_name(spans)
    assert found["zincir.turn"].parent.span_id == found["uygulama"].context.span_id


def test_disabled_tracing_is_noop(make_session, monkeypatch):
    tracing.reset_tracer()
    monkeypatch.setenv("ZINCIR_TRACING", "0")
    try:
        assert tracing.get_tracer() is None
        s = make_session("ok")
        assert send(s, "x", use_rag=False).ok
    finally:
        tracing.reset_tracer()
