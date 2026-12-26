"""Yerel JSONL izleme (cfg.trace)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from zincir import batch, send, send_stream, trace_log, tracing
from zincir.providers import ProviderRateLimit, Usage
from zincir.settings import make_config
from zincir.testing import Reply


@pytest.fixture(autouse=True)
def _no_otel():
    tracing.set_tracer(None)
    yield
    tracing.reset_tracer()


FILE = Path("data/traces.jsonl")


def config(**trace):
    return make_config(trace={"file": "traces.jsonl", **trace})


def topla(a: int, b: int) -> int:
    """Toplar."""
    return a + b


def bozuk() -> str:
    """Hata verir."""
    raise ValueError("bağlantı yok")


def test_off_by_default(make_session):
    send(make_session("a"), "gizli")
    assert not FILE.exists()


def test_turn_with_tool_steps(make_session):
    s = make_session(Reply(tool_calls=[("topla", {"a": 2, "b": 3})]),
                     Reply("beş", usage=Usage(prompt_tokens=12, generation_tokens=3)), config=config())
    r = send(s, "2+3 gizli-soru", tools=[topla], use_rag=False)
    [record] = trace_log.read_traces(FILE)
    assert record["ok"] and record["provider"] == "fake" and record["model"] == "fake-model"
    assert record["session"] == s.trace_id and record["output_tokens"] == r.metrics.generation_tokens
    assert [step["step"] for step in record["steps"]] == ["chat", "tool", "chat"]
    assert record["steps"][1]["tool"] == "topla" and record["steps"][1]["ok"]
    assert record["steps"][2]["input_tokens"] == 12
    raw = FILE.read_text(encoding="utf-8")
    assert "gizli-soru" not in raw and "beş" not in raw and "arguments" not in raw and "result" not in raw


def test_content_opt_in(make_session):
    s = make_session(Reply(tool_calls=[("topla", {"a": 2, "b": 3})]), "beş", config=config(content=True))
    send(s, "gizli-soru", tools=[topla], use_rag=False)
    steps = trace_log.read_traces(FILE)[0]["steps"]
    assert "gizli-soru" in steps[0]["input"] and "beş" in steps[2]["output"]
    assert json.loads(steps[1]["arguments"]) == {"a": 2, "b": 3} and steps[1]["result"] == "5"


def test_errors_and_blocked_tools(make_session):
    s = make_session(ProviderRateLimit("yavaş"), Reply(tool_calls=[("bozuk", {}), ("yok", {})]), "tamam", config=config())
    send(s, "a", use_rag=False)
    send(s, "b", tools=[bozuk], use_rag=False)
    failed, ok = trace_log.read_traces(FILE)
    assert failed["error_kind"] == "rate_limit" and not failed["ok"] and failed["steps"][0]["error_kind"] == "ProviderRateLimit"
    assert ok["ok"] and ok["steps"][1]["error"] == "bağlantı yok" and ok["steps"][2]["blocked_by"] == "unknown"
    text = trace_log.format_trace(failed) + trace_log.format_trace(ok)
    assert "rate_limit" in text and "blocked: unknown" in text


def test_write_failure_does_not_break_turn(make_session, tmp_path):
    (tmp_path / "dosya").write_text("x")
    s = make_session("cevap", config=make_config(trace={"file": str(tmp_path / "dosya" / "t.jsonl")}))
    r = send(s, "a", use_rag=False)
    assert r.ok and any("İzleme" in w for w in r.warnings)


def test_threads_and_env(fake, monkeypatch):
    monkeypatch.setenv("ZINCIR_TRACE_FILE", "traces.jsonl")
    results = batch([f"soru {i}" for i in range(40)], "fake", "m", concurrency=8, use_rag=False)
    assert all(r.ok for r in results)
    records = trace_log.read_traces(FILE)
    assert len(records) == len({r["session"] for r in records}) == 40
    assert all(len(r["steps"]) == 1 for r in records)


def test_stream_and_nested_untraced_session(make_session):
    inner = make_session()

    def sor() -> str:
        """İç oturuma sorar."""
        return send(inner, "iç", use_rag=False).text

    s = make_session(Reply(tool_calls=[("sor", {})]), "iç cevap", "dış cevap", config=config())
    stream = send_stream(s, "dış", tools=[sor], use_rag=False)
    list(stream)
    [record] = trace_log.read_traces(FILE)
    assert stream.result.text == "dış cevap"
    assert [step["step"] for step in record["steps"]] == ["chat", "tool", "chat"]  # iç oturum izlenmiyor


def test_otel_and_file_keep_their_own_content_permission(make_session, monkeypatch):
    class Otel:
        def __init__(self):
            self.seen = {}

        def set_attributes(self, attributes):
            self.seen.update(attributes)

    otel, record = Otel(), {}
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    tracing._Span(otel, record, True).set_attributes({"gen_ai.output.messages": "sır", "zincir.phase": "answer"})
    assert record == {"output": "sır", "phase": "answer"} and otel.seen == {"zincir.phase": "answer"}
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    record.clear()
    tracing._Span(otel, record, False).set_attributes({"gen_ai.output.messages": "sır"})
    assert record == {} and otel.seen["gen_ai.output.messages"] == "sır"


def test_reader_skips_broken_lines_and_cli(make_session, capsys):
    send(make_session("a", config=config()), "x", use_rag=False)
    with FILE.open("a", encoding="utf-8") as file:
        file.write('{"yarım": ')
    assert len(trace_log.read_traces(FILE)) == 1
    assert trace_log.main([str(FILE)]) == 0 and "fake/fake-model" in capsys.readouterr().out
    assert trace_log.main(["yok.jsonl"]) == 1
