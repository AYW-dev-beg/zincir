"""send_all / send_all_iter: çok adımlı döngü, yeniden deneme politikaları."""
from __future__ import annotations

from zincir import send_all, send_all_iter
from zincir.providers import ProviderAuthError, ProviderServerError


def test_send_all_runs_all_items(make_session):
    s = make_session("a", "b", "c")
    results = send_all(s, ["1", "2", "3"], use_rag=False)
    assert [r.text for r in results] == ["a", "b", "c"]


def test_retry_on_retryable_error(make_session):
    s = make_session(ProviderServerError("503"), "tamam")
    delays = []
    results = send_all(s, ["q"], on_error=("retry", 2), sleep=delays.append, use_rag=False)
    assert results[0].ok and results[0].attempts == 2
    assert delays == [1.0]


def test_retry_respects_retry_after(make_session):
    s = make_session(ProviderServerError("503", retry_after=7.0), "tamam")
    delays = []
    send_all(s, ["q"], on_error="retry", sleep=delays.append, use_rag=False)
    assert delays == [7.0]


def test_non_retryable_error_is_not_retried(make_session, fake):
    s = make_session(ProviderAuthError("anahtar"), "sonraki")
    results = send_all(s, ["q1", "q2"], on_error=("retry", 3), sleep=lambda d: None, use_rag=False)
    assert [r.ok for r in results] == [False, True]
    assert results[0].attempts == 1 and len(fake.calls) == 2


def test_stop_on_error(make_session):
    s = make_session(ProviderAuthError("anahtar"), "hiç gelmez")
    results = send_all(s, ["q1", "q2"], on_error="stop", use_rag=False)
    assert len(results) == 1 and not results[0].ok


def test_callable_policy(make_session):
    s = make_session(ProviderAuthError("x"), "ikinci")
    seen = []

    def policy(result, attempt):
        seen.append((result.error_kind, attempt))
        return "retry" if attempt < 2 else "skip"

    results = send_all(s, ["q"], on_error=policy, sleep=lambda d: None, use_rag=False)
    assert seen == [("auth", 1)] and results[0].ok


def test_callable_items_chain_previous_result(make_session):
    s = make_session("a", "b", "c")

    def next_prompt(prev):
        if prev is None:
            return "başla"
        return None if prev.text == "b" else f"devam: {prev.text}"

    results = send_all(s, next_prompt, use_rag=False)
    assert [r.text for r in results] == ["a", "b"]


def test_max_turns_and_stop_fn(make_session):
    s = make_session("a", "b", "c", "d")
    assert len(send_all(s, ["1", "2", "3", "4"], max_turns=2, use_rag=False)) == 2
    results = send_all(s, ["5", "6"], stop_fn=lambda r, i: r.text == "c", use_rag=False)
    assert [r.text for r in results] == ["c"]


def test_send_all_iter_is_lazy(make_session, fake):
    s = make_session("a")
    it = send_all_iter(s, ["1"], use_rag=False)
    assert fake.calls == []
    assert next(it).text == "a"


def test_session_shortcuts(make_session):
    s = make_session("a", "b", "c", "d")
    assert s.send("1", use_rag=False).text == "a"
    assert [r.text for r in s.send_all(["2", "3"], use_rag=False)] == ["b", "c"]
    stream = s.send_stream("4", use_rag=False)
    list(stream)
    assert stream.result.text == "d"
