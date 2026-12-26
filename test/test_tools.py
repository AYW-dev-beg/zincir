"""Tool calling: işlevden şema, döngü, onay, güven, hata ve sınırlar (sahte sağlayıcıyla)."""
from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from typing import Annotated, Literal


from zincir import Tool, asend, batch, open_session, send, send_all, send_stream
from zincir.events import ToolCalled, ToolFinished
from zincir.providers import ProviderServerError
from zincir.settings import make_config
from zincir.testing import Reply


def hava(sehir: str, gun: int = 0) -> dict:
    """Bir şehrin hava durumunu verir."""
    return {"sehir": sehir, "gun": gun, "durum": "yağmurlu"}


def call(name="hava", **arguments):
    return Reply(tool_calls=[(name, arguments)])


# ── şema ──
def test_schema_from_signature():
    @dataclass
    class Adres:
        il: str

    def sipariş_bul(no: Annotated[int, "Sipariş numarası"], adres: Adres, durum: Literal["açık", "kapalı"] = "açık"):
        """Siparişi getirir."""

    sipariş_bul.__annotations__["adres"] = Adres
    spec = Tool(sipariş_bul).spec()
    assert spec.name == "siparis_bul" and spec.description == "Siparişi getirir."
    assert spec.parameters["properties"]["no"] == {"type": "integer", "description": "Sipariş numarası"}
    assert spec.parameters["properties"]["durum"] == {"enum": ["açık", "kapalı"]}
    assert spec.parameters["properties"]["adres"]["properties"] == {"il": {"type": "string"}}
    assert spec.parameters["required"] == ["no", "adres"]


def test_bad_tools_are_input_errors(make_session, fake):
    s = make_session()
    assert send(s, "x", tools=["metin"], use_rag=False).error_kind == "input"
    assert send(s, "x", tools=[hava, hava], use_rag=False).error_kind == "input"
    assert send(s, "x", tools=[lambda *args: 1], use_rag=False).error_kind == "input"
    assert fake.calls == []


# ── döngü ──
def test_tool_loop(make_session, fake):
    s = make_session(Reply(text="Bakıyorum. ", tool_calls=[("hava", {"sehir": "Ankara", "gun": 1})]), "Şemsiye al.", "tamam")
    r = send(s, "Yarın Ankara'da şemsiye gerekir mi?", tools=[hava], use_rag=False)
    assert r.ok and r.text == "Şemsiye al."
    [run] = r.tool_runs
    assert run.ok and run.arguments == {"sehir": "Ankara", "gun": 1} and run.value["durum"] == "yağmurlu"
    assert json.loads(run.output)["gun"] == 1
    first, second = fake.calls
    assert [t.name for t in first.options.tools] == ["hava"]
    assistant, results = second.messages[-2:]
    assert assistant.role == "assistant" and assistant.parts[0].text == "Bakıyorum. "
    assert results.role == "tool" and results.parts[0].call_id == assistant.parts[1].id
    # maliyet için toplam, özetleme eşiği için son çağrı
    assert r.usage.generation_tokens == len("Bakıyorum. ") // 4 + len("Şemsiye al.") // 4
    assert s.assistant.memory.total_token < r.metrics.total_tokens

    history = [(m.role, m.meta.get("kind")) for m in s.assistant.memory.messages_history][1:]
    assert history == [("user", None), ("system", "tool_result"), ("assistant", None)]
    send(s, "teşekkürler", use_rag=False)  # sonraki tur araçsız: araç tanımı da parçası da gitmez
    assert fake.calls[-1].options.tools == () and all(m.is_text_only for m in fake.calls[-1].messages)
    assert any("yağmurlu" in m.text for m in fake.calls[-1].messages)


def test_parallel_calls_async_and_errors(make_session, fake):
    async def topla(a: int, b: int) -> int:
        await asyncio.sleep(0)
        return a + b

    def bozuk():
        raise RuntimeError("servis kapalı")

    s = make_session(Reply(tool_calls=[("topla", {"a": 2, "b": 3}), ("bozuk", {}), ("yok", {}), ("topla", {"a": "iki", "b": 1}),
                                       ("topla", {"a": 1})]), "bitti")
    r = send(s, "x", tools=[topla, bozuk], use_rag=False)
    assert r.ok and [x.output for x in r.tool_runs][0] == "5"
    assert [x.blocked_by for x in r.tool_runs] == [None, None, "unknown", "arguments", "arguments"]
    assert "servis kapalı" in r.tool_runs[1].output and any("servis kapalı" in w for w in r.warnings)
    assert [p.is_error for p in fake.calls[1].messages[-1].parts] == [False, True, True, True, True]


def test_async_tool_inside_event_loop(make_session):
    async def bir() -> int:
        return 1

    async def main():
        return await asend(make_session(call("bir"), "ok"), "x", tools=[bir], use_rag=False)

    assert asyncio.run(main()).tool_runs[0].value == 1


def test_max_rounds_then_answer_without_tools(make_session, fake):
    cfg = make_config(tools={"max_rounds": 2})
    s = make_session(call(sehir="a"), call(sehir="b"), "yeter", config=cfg)
    r = send(s, "x", tools=[hava], use_rag=False)
    assert r.ok and r.text == "yeter" and len(r.tool_runs) == 2
    assert [c.options.tool_choice for c in fake.calls] == [None, None, "none"]
    assert any("(2)" in w for w in r.warnings)


def test_output_limits(make_session, fake):
    cfg = make_config(tools={"max_output_chars": 100, "history_chars": 10})
    s = make_session(call("uzun"), "ok", config=cfg)

    def uzun():
        return "x" * 5000

    send(s, "x", tools=[uzun], use_rag=False)
    assert fake.calls[1].messages[-1].parts[0].content.startswith("x" * 100 + "\n[")
    note = next(m for m in s.assistant.memory.messages_history if m.meta.get("kind") == "tool_result")
    assert "x" * 10 + "…" in note.text and "x" * 11 not in note.text


# ── onay ve güven ──
def test_approve_decides_per_call(make_session):
    ran = []

    def sil(ad: str):
        ran.append(ad)

    s = make_session(Reply(tool_calls=[("sil", {"ad": "a"}), ("sil", {"ad": "b"})]), "ok")
    r = send(s, "x", tools=[sil], approve=lambda c: c.arguments["ad"] == "a", use_rag=False)
    assert ran == ["a"] and [x.blocked_by for x in r.tool_runs] == [None, "approve"]


def test_untrusted_turn_needs_approve(make_session):
    s = make_session(call(sehir="a"), "ok", call(sehir="b"), "ok", call(sehir="c"), "ok")
    r = send(s, "web'den", tools=[hava], trusted=False, use_rag=False)
    assert r.tool_runs[0].blocked_by == "untrusted" and any("approve" in w for w in r.warnings)
    r = send(s, "temiz", tools=[hava], use_rag=False)  # bağlamda hâlâ güvenilmeyen içerik var
    assert r.tool_runs[0].blocked_by == "untrusted"
    assert send(s, "x", tools=[hava], approve=lambda c: True, use_rag=False).tool_runs[0].ok


def test_broken_approve_blocks(make_session):
    s = make_session(call(sehir="a"), "ok")
    r = send(s, "x", tools=[hava], approve=lambda c: 1 / 0, use_rag=False)
    assert r.tool_runs[0].blocked_by == "approve"


# ── diğer özelliklerle ──
def test_session_tools_and_override(make_session, fake):
    s = make_session(call(sehir="a"), "ok", "ok", tools=[hava])
    assert send(s, "x", use_rag=False).tool_runs
    send(s, "x", tools=[], use_rag=False)
    assert fake.calls[-1].options.tools == ()


def test_batch_with_tools(fake):
    fake._queue = None
    fake.replies = lambda c: "ok" if c.messages[-1].role == "tool" else call(sehir="a")
    results = batch(["1", "2"], "fake", "m", tools=[hava], use_rag=False)
    assert all(r.text == "ok" and len(r.tool_runs) == 1 for r in results)


def test_schema_with_tools(make_session, fake):
    @dataclass
    class Cevap:
        semsiye: bool

    s = make_session(call(sehir="a"), "bozuk", '{"semsiye": true}')
    r = send(s, "x", tools=[hava], schema=Cevap, use_rag=False)
    assert r.ok and r.data.semsiye is True
    assert all(c.options.response_format is None for c in fake.calls)
    assert fake.calls[-1].options.tool_choice == "none"  # onarım çağrısı yeniden araç istemesin


def test_failure_after_tool_ran_is_not_retried(make_session, fake):
    calls = []

    def siparis_ver():
        calls.append(1)

    s = make_session(call("siparis_ver"), ProviderServerError("500"), "ok")
    [r] = send_all(s, ["x"], tools=[siparis_ver], on_error=("retry", 3), sleep=lambda d: None, use_rag=False)
    assert not r.ok and r.error_kind == "server" and r.retryable is False and len(calls) == 1
    assert r.tool_runs[0].ok and len(s.assistant.memory.messages_history) == 1


def test_events_and_cancel(make_session, fake):
    s = make_session(call(sehir="a"), "ok")
    events = list(send_stream(s, "x", tools=[hava], use_rag=False))
    kinds = [type(e).__name__ for e in events]
    assert kinds.index("ToolCalled") < kinds.index("ToolFinished") < kinds.index("TextDelta")
    assert next(e for e in events if isinstance(e, ToolCalled)).arguments == {"sehir": "a"}
    assert next(e for e in events if isinstance(e, ToolFinished)).run.ok

    cancel = threading.Event()
    s = make_session(Reply(tool_calls=[("dur", {}), ("dur", {})]), "gelmemeli")
    fake.calls.clear()
    r = send(s, "x", tools=[Tool(lambda: cancel.set(), name="dur")], cancel=cancel, use_rag=False)
    assert r.error_kind == "cancelled" and [x.blocked_by for x in r.tool_runs] == [None, "cancelled"] and len(fake.calls) == 1


def test_explicit_schema(make_session):
    seen = {}
    tool = Tool(lambda **kw: seen.update(kw) or "ok", name="ara", description="Arar",
                parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]})
    s = make_session(Reply(tool_calls=[("ara", {"q": "x"}), ("ara", {"q": 5})]), "ok")
    r = send(s, "x", tools=[tool], use_rag=False)
    assert seen == {"q": "x"} and [x.blocked_by for x in r.tool_runs] == [None, "arguments"]


def test_recorded_session_reopens(make_session, fake):
    s = make_session(call(sehir="a"), "ok", "devam", record=True)
    send(s, "x", tools=[hava], use_rag=False)
    s2 = open_session(s.assistant.session_info()["id"], "fake", "fake-model")
    assert send(s2, "y", use_rag=False).ok and any("yağmurlu" in m.text for m in fake.calls[-1].messages)
