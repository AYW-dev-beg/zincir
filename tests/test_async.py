"""Async yüzey (asend/astream/asend_all/abatch), senkron batch ve send(wait=...)."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from zincir import abatch, asend_all, asend, astream, batch, new_session, send
from zincir.providers import ProviderServerError
from zincir.events import TextDelta, TurnDone
from zincir.testing import Reply


def run(coro):
    return asyncio.run(coro)


def _texts(session):
    return [m.text for m in session.assistant.memory.messages_history if m.role != "system"]


def test_asend_basic(make_session):
    s = make_session("async cevap")
    r = run(asend(s, "selam", use_rag=False))
    assert r.ok and r.text == "async cevap"
    assert _texts(s) == ["selam", "async cevap"]


def test_asend_same_session_is_queued_in_order(make_session):
    s = make_session(Reply("bir", delay=0.03), Reply("iki", delay=0.01), Reply("üç"))

    async def main():
        return await asyncio.gather(
            asend(s, "1", use_rag=False), asend(s, "2", use_rag=False), asend(s, "3", use_rag=False)
        )

    results = run(main())
    assert [r.text for r in results] == ["bir", "iki", "üç"]  # hata yok, FIFO
    assert _texts(s) == ["1", "bir", "2", "iki", "3", "üç"]


def test_asend_does_not_block_event_loop(make_session):
    s = make_session(Reply("yavaş", chunk_size=1, delay=0.02))
    ticks = []

    async def ticker():
        for _ in range(5):
            ticks.append(time.perf_counter())
            await asyncio.sleep(0.01)

    async def main():
        await asyncio.gather(asend(s, "x", use_rag=False), ticker())

    run(main())
    assert len(ticks) == 5 and max(b - a for a, b in zip(ticks, ticks[1:])) < 0.05


def test_task_cancel_stops_turn_and_releases_session(make_session, fake):
    started = threading.Event()
    s = make_session(Reply("x" * 200, chunk_size=1, delay=0.005, hook=lambda n: n == 3 and started.set()), "sonraki")

    async def main():
        task = asyncio.create_task(asend(s, "uzun", use_rag=False))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return await asend(s, "tekrar", use_rag=False)

    after = run(main())
    assert after.text == "sonraki"
    first_answer = _texts(s)[1]
    assert first_answer.startswith("xxx") and len(first_answer) < 200  # kesik cevap korundu (işaret eklenmez)


def test_async_rejects_cancel_and_wait(make_session):
    s = make_session()
    with pytest.raises(TypeError):
        run(asend(s, "x", cancel=threading.Event()))
    with pytest.raises(TypeError):
        astream(s, "x", wait=True)


# ── astream ──
def test_astream_events(make_session):
    s = make_session(Reply("akış", chunk_size=2))

    async def main():
        stream = astream(s, "x", use_rag=False)
        events = [ev async for ev in stream]
        return stream, events

    stream, events = run(main())
    assert isinstance(events[-1], TurnDone) and stream.result is events[-1].result
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ak", "ış"]


def test_astream_cancel_and_early_exit(make_session):
    s = make_session(Reply("y" * 100, chunk_size=1, delay=0.005), Reply("z" * 100, chunk_size=1, delay=0.005), "son")

    async def main():
        async with astream(s, "a", use_rag=False) as stream:
            n = 0
            async for ev in stream:
                if isinstance(ev, TextDelta):
                    n += 1
                    if n == 3:
                        stream.cancel()
        cancelled = stream.result

        async with astream(s, "b", use_rag=False) as second:
            async for ev in second:
                if isinstance(ev, TextDelta):  # istek gönderildi
                    break  # erken çıkış: __aexit__ turu durdurur
        last = await asend(s, "c", use_rag=False)
        return cancelled, last

    cancelled, last = run(main())
    assert cancelled.interrupted and len(cancelled.text) < 100
    assert last.text == "son"


def test_abandoned_astream_does_not_leak_lock(make_session):
    s = make_session(Reply("q" * 20, chunk_size=1, delay=0.002), "sonra")

    async def main():
        stream = astream(s, "a", use_rag=False)
        await stream.__anext__()
        del stream  # aclose çağrılmadan bırakıldı
        return await asyncio.wait_for(asend(s, "b", use_rag=False), timeout=5)

    assert run(main()).text == "sonra"


# ── asend_all ──
def test_asay_with_retry_and_async_items(make_session):
    s = make_session(ProviderServerError("503"), "a", "b")
    delays = []

    async def fake_sleep(d):
        delays.append(d)

    async def next_prompt(prev):
        if prev is None:
            return "başla"
        return None if prev.text == "b" else "devam"

    results = run(asend_all(s, next_prompt, on_error="retry", sleep=fake_sleep, use_rag=False))
    assert [r.text for r in results] == ["a", "b"] and results[0].attempts == 2 and delays == [1.0]


# ── abatch / batch ──
def _echo(fake):
    fake.replies = lambda call: Reply(call.messages[-1].text.upper(), chunk_size=100, delay=0.1)
    fake._queue = None


def test_abatch_runs_concurrently_in_order(fake):
    _echo(fake)
    prompts = [f"soru {i}" for i in range(8)]
    started = time.perf_counter()
    results = run(abatch(prompts, "fake", "m", concurrency=4, use_rag=False))
    elapsed = time.perf_counter() - started
    assert [r.text for r in results] == [p.upper() for p in prompts]
    assert elapsed < 0.6  # sıralı olsa ~0.8 sn


def test_batch_runs_concurrently_in_order(fake):
    _echo(fake)
    prompts = [f"q{i}" for i in range(8)]
    started = time.perf_counter()
    results = batch(prompts, "fake", "m", concurrency=8, use_rag=False)
    assert [r.text for r in results] == [p.upper() for p in prompts]
    assert time.perf_counter() - started < 0.6


def test_batch_reports_session_failure_as_config_error(fake):
    def factory():
        raise ValueError("anahtar yok")

    [r] = batch(["x"], session_factory=factory)
    assert not r.ok and r.error_kind == "config" and r.error == "anahtar yok"
    [r] = run(abatch(["x"], session_factory=factory))
    assert r.error_kind == "config"


def test_abatch_validates_concurrency(fake):
    with pytest.raises(ValueError):
        run(abatch(["x"], concurrency=0))


def test_batch_splits_session_and_send_arguments(fake):
    fake._queue.extend(["1", "2"])
    results = batch(["a", "b"], "fake", "m", concurrency=1, system_prompt="Kısa yaz.", use_rag=False)
    assert [r.text for r in results] == ["1", "2"]
    assert all(c.messages[0].text == "Kısa yaz." for c in fake.calls)
    assert all(len(c.messages) == 2 for c in fake.calls)  # geçmiş paylaşılmaz


def test_batch_rejects_wrong_arguments(fake):
    with pytest.raises(TypeError):
        batch(["a"], "fake", "m", session_factory=lambda: new_session("fake", "m"))
    with pytest.raises(TypeError):
        run(abatch(["a"], session_factory=lambda: new_session("fake", "m"), system_prompt="x"))
    with pytest.raises(TypeError):
        batch(["a"], "fake", "m", boyle_bir_arguman_yok=1)


# ── send(wait=...) ──
def test_send_wait_for_busy_session(make_session):
    s = make_session("bekledim")
    held = threading.Event()

    def hold():  # kilit başka thread'de 0.1 sn tutulur (RLock: aynı thread'de yeniden girilebilir)
        with s._lock:
            held.set()
            time.sleep(0.1)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    started = time.perf_counter()
    r = send(s, "x", use_rag=False, wait=True)
    t.join()
    assert r.text == "bekledim" and time.perf_counter() - started >= 0.05


def test_send_wait_timeout(make_session):
    s = make_session("a")
    held, release = threading.Event(), threading.Event()

    def hold():
        with s._lock:
            held.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(RuntimeError, match="wait=True"):
            send(s, "x", use_rag=False, wait=0.05)
    finally:
        release.set()
        t.join()
