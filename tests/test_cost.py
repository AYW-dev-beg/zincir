"""r.cost turdaki TÜM model çağrılarını kapsar. Fiyat: her çağrı 1000 girdi token'ı = tam 1 USD."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from zincir import asend_all, new_session, send, send_all
from zincir.events import Status, TextDelta
from zincir.providers import ProviderTimeout, StreamEvent, Usage
from zincir.settings import make_config
from zincir.testing import Reply


def reply(text="", **kwargs):
    return Reply(text, usage=Usage(prompt_tokens=1000), **kwargs)


@pytest.fixture
def priced(fake):
    def make(*replies, config=None, **kwargs):
        fake._queue.extend(replies)
        cfg = make_config(provider={"prices": {"fake": {"m": (1000.0, 0.0)}}}, **(config or {}))
        return new_session("fake", "m", config=cfg, **kwargs)
    return make


def check(r, parts):
    total = sum(parts.values())
    assert r.cost_parts == parts and r.cost == r.metrics.turn_cost == total
    assert r.metrics.prompt_tokens == r.usage.prompt_tokens


def test_recovery_is_counted(priced):
    check(send(priced(reply(thinking="hmm"), reply("b")), "x"), {"answer": 1.0, "recovery": 1.0})


def test_failed_turns_cost_money(priced):
    r = send(priced(reply(), reply()), "x")
    assert r.error_kind == "empty"
    check(r, {"answer": 1.0, "recovery": 1.0})
    r = send(priced(reply("bozuk"), reply("bozuk")), "x", schema=list[int], schema_retries=1)
    assert r.error_kind == "schema"
    check(r, {"answer": 1.0, "repair": 1.0})


def test_code_fix_is_counted(priced):
    s = priced(reply("```python\nprint(1/0)\n```"), reply("```python\nprint(1)\n```"), code_policy="always")
    check(send(s, "x"), {"answer": 1.0, "code_fix": 1.0})


def test_summary_is_counted_and_not_shown(priced):
    s = priced(reply("a"), reply("b"), reply("c"), reply("ÖZET"), config={"memory": {"summarize_at": 999}})
    events = []
    results = [send(s, "x", on_event=events.append) for _ in range(3)]
    check(results[2], {"answer": 1.0, "summary": 1.0})
    assert results[2].metrics.session_cost == 4.0
    assert "ÖZET" not in "".join(e.text for e in events if isinstance(e, TextDelta))
    assert any("ÖZET" in m.text for m in s.assistant.memory.messages_history)


@pytest.mark.parametrize("paid, sent", [(True, True), (False, True), (True, False)])
def test_cancel_during_summary(priced, fake, paid, sent):
    """Özet yarıda bırakılır: cevap ve geçmiş korunur, tek uyarı olası ücrettir; sonraki turda yeniden özetlenir."""
    s = priced(reply("a"), reply("b"), reply("c"), *[reply("x" * 400, chunk_size=4, delay=0.1)] * sent, reply("d"), reply("ÖZET"),
               config={"memory": {"summarize_at": 999}})
    if not paid:
        s.cfg.provider.prices["fake"]["m"] = (0.0, 0.0)
    send_all(s, ["x", "x"])
    cancel, at = threading.Event(), []

    def on_event(event):
        if isinstance(event, Status) and event.state == "summarizing":
            at.append(time.perf_counter())
            threading.Timer(0.5, cancel.set).start() if sent else cancel.set()
    r = send(s, "x", cancel=cancel, on_event=on_event)
    assert at and time.perf_counter() - at[0] < 3
    assert r.ok and r.text == "c" and list(r.cost_parts) == ["answer"]
    assert len(fake.calls) == 3 + sent and len(r.warnings) == (paid and sent) and all("ücret" in w for w in r.warnings)
    history = s.assistant.memory.messages_history
    assert [m.text for m in history if m.role == "assistant"] == ["a", "b", "c"]
    assert send(s, "x").text == "d" and any("ÖZET" in m.text for m in s.assistant.memory.messages_history)


def test_cancelled_turn_starts_no_summary(priced, fake):
    s = priced(reply("a"), reply("b"), reply("yarım kalan cevap", chunk_size=3), config={"memory": {"summarize_at": 999}})
    send_all(s, ["x", "x"])
    cancel = threading.Event()
    r = send(s, "x", cancel=cancel, on_event=lambda e: isinstance(e, TextDelta) and cancel.set())
    assert r.ok and r.interrupted and len(fake.calls) == 3


def early_usage(fake, *texts, error=None, on_end=None):
    """Girdiyi baştan bildiren sağlayıcı (Anthropic gibi): 1000 girdi token'ı; akış biterse kesin sayı 1000 + 7."""
    def stream(model, messages, options=None, think=None):
        yield StreamEvent(usage=Usage(prompt_tokens=1000, partial=True))
        for text in texts:
            yield StreamEvent(content=text)
        if on_end is not None:
            on_end()
            time.sleep(5)
        if error is not None:
            raise error
        yield StreamEvent(usage=Usage(prompt_tokens=1000, generation_tokens=7))
    fake.stream = stream


@pytest.mark.parametrize("texts, ok", [((), False), (("x" * 40,), True)])
def test_cancel_keeps_reported_input(priced, fake, texts, ok):
    s, cancel = priced(), threading.Event()
    s.cfg.provider.prices["fake"]["m"] = (1000.0, 1000.0)
    before = s.assistant.memory.total_token
    early_usage(fake, *texts, on_end=cancel.set)
    r = send(s, "x", cancel=cancel)
    assert r.ok is ok and (r.interrupted or r.error_kind == "cancelled")
    check(r, {"answer": 1.01 if texts else 1.0})  # çıktı: 40 karakter = 10 token
    assert r.metrics.estimated and r.metrics.session_cost == r.cost
    assert len(r.warnings) == 1 and "maliyet tahminidir" in r.warnings[0]
    assert s.assistant.memory.total_token == before  # özetleme eşiği tahminle ilerlemez


def test_dropped_connection_keeps_reported_input(priced, fake):
    s = priced()
    early_usage(fake, "x" * 40, error=ProviderTimeout("koptu"))
    r = send(s, "x")
    assert r.interrupted and r.metrics.estimated and r.usage.generation_tokens == 10
    check(r, {"answer": 1.0})


def test_final_usage_replaces_early_one(priced, fake):
    s = priced()
    early_usage(fake, "x" * 40)
    r = send(s, "x", cancel=threading.Event())
    check(r, {"answer": 1.0})
    assert (r.usage.prompt_tokens, r.usage.generation_tokens) == (1000, 7) and not r.metrics.estimated and r.warnings == []


def test_cancelled_summary_keeps_reported_input(priced, fake):
    s = priced(reply("a"), reply("b"), reply("c"), config={"memory": {"summarize_at": 999}})
    send_all(s, ["x", "x"])
    cancel = threading.Event()

    def on_event(event):
        if isinstance(event, Status) and event.state == "summarizing":
            early_usage(fake, "yarım", on_end=cancel.set)
    r = send(s, "x", cancel=cancel, on_event=on_event)
    assert r.ok and r.text == "c" and len(r.warnings) == 1 and "maliyet tahminidir" in r.warnings[0]
    check(r, {"answer": 1.0, "summary": 1.0})


def test_summary_uses_session_model_price(priced):
    """Bu tura özel pahalı model: özet yine oturumun modeliyle yapılır ve onun fiyatıyla sayılır."""
    s = priced(reply("a"), reply("b"), reply("c"), reply("ÖZET"), config={"memory": {"summarize_at": 999}})
    s.cfg.provider.prices["fake"]["pahali"] = (5000.0, 0.0)
    send_all(s, ["x", "x"])
    assert send(s, "x", model_name="pahali").cost_parts == {"answer": 5.0, "summary": 1.0}


def test_unknown_price_makes_turn_unknown_but_keeps_session_total(priced):
    s = priced(reply("a"), reply("b"), reply("c"), reply("ÖZET"), config={"memory": {"summarize_at": 999}})
    send_all(s, ["x", "x"])
    r = send(s, "x", model_name="fiyatsiz")
    assert r.cost is None and r.cost_parts == {"answer": None, "summary": 1.0}
    assert r.metrics.session_cost == 3.0 and r.metrics.unpriced_turns == 1


@pytest.mark.parametrize("run", [
    lambda s, sleeps: send_all(s, ["x"], on_error=("retry", 3), sleep=sleeps.append),
    lambda s, sleeps: asyncio.run(asend_all(s, ["x"], on_error=("retry", 3), retry_delay=0)),
])
def test_retries_are_added_to_final_result(priced, run):
    # boş (2 çağrı) -> zaman aşımı (sayılamaz) -> boş (2 çağrı) -> cevap
    s = priced(reply(), reply(), ProviderTimeout("t"), reply(), reply(), reply("b"))
    (r,) = run(s, [])
    assert r.ok and r.attempts == 4
    assert r.cost == 5.0 and r.cost_parts == {"answer": 1.0, "retry": 4.0}
    assert r.metrics.turn_cost == 5.0 and r.metrics.session_cost == 5.0


def test_no_model_call_no_cost(priced):
    r = send(priced(ProviderTimeout("t")), "x")
    assert r.error_kind == "timeout" and r.cost is None and r.metrics is None and r.cost_parts == {}


def test_turkish_parameter_names(priced):
    seen = []

    def sipariş_bul(sipariş_no: int, şehir: str = "Ankara") -> str:
        """Siparişi bulur."""
        return f"{sipariş_no} {şehir}"

    def approve(call):
        seen.append(dict(call.arguments))
        return True

    s = priced(reply(tool_calls=[("siparis_bul", {"siparis_no": 7, "sehir": "İzmir"})]),
               reply(tool_calls=[("siparis_bul", {})]), reply("tamam"))
    r = send(s, "x", tools=[sipariş_bul], approve=approve)
    assert r.tool_runs[0].output == "7 İzmir" and r.tool_runs[0].arguments == {"sipariş_no": 7, "şehir": "İzmir"}
    assert seen == [{"sipariş_no": 7, "şehir": "İzmir"}]
    assert r.tool_runs[1].blocked_by == "arguments" and "siparis_no" in r.tool_runs[1].output


def test_colliding_parameter_names_stay_as_is():
    from zincir import Tool

    def f(ş: int, s: int, ı: int) -> int:
        return ş * 100 + s * 10 + ı

    tool = Tool(f)
    assert list(tool.parameters["properties"]) == ["ş", "s", "i"]
    assert f(**tool.bind({"ş": 1, "s": 2, "i": 3})) == 123


def test_cli_error_prefix_follows_language(fake, monkeypatch, capsys):
    from zincir import cli
    monkeypatch.setenv("ZINCIR_LANG", "en")
    monkeypatch.setattr(cli, "_default_session", None)
    monkeypatch.setattr(cli, "_get_default_session", lambda model_name=None: object())
    monkeypatch.setattr("builtins.input", lambda *_: "x")

    for error, expected in ((ValueError("boom"), "[Error] boom"), (KeyboardInterrupt(), "[Turn cancelled]")):
        def fail(*args, _error=error, **kwargs):
            raise _error
        monkeypatch.setattr(cli, "dispatch_request", fail)
        cli.run_chat_loop(once=True)
        assert expected in capsys.readouterr().out
