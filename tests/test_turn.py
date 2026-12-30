"""send(): tek turun sonucu, hafıza, akış, hata sınıflandırması, tura özel ayarlar."""
from __future__ import annotations

import threading
import time

import pytest

from zincir import send
from zincir.providers import ProviderConnectionError, ProviderRateLimit, ProviderTimeout, StreamEvent
from zincir.settings import ThinkingOptions
from zincir.testing import Reply


def _ua(session):
    return [(m.role, m.text) for m in session.assistant.memory.messages_history if m.role != "system"]


def test_basic_turn_returns_ok_result(make_session, fake):
    s = make_session("merhaba dünya")
    r = send(s, "selam", use_rag=False)

    assert r.ok and r.kind == "chat" and r.error_kind is None
    assert r.text == "merhaba dünya" and str(r) == "merhaba dünya"
    assert (r.provider, r.model) == ("fake", "fake-model")
    assert r.usage is not None and r.metrics is not None
    assert fake.calls[0].messages[0].role == "system"
    last = fake.calls[0].messages[-1]
    assert (last.role, last.text) == ("user", "selam")


def test_history_grows_and_is_sent_next_turn(make_session, fake):
    s = make_session("bir", "iki")
    send(s, "soru 1", use_rag=False)
    send(s, "soru 2", use_rag=False)

    assert _ua(s) == [("user", "soru 1"), ("assistant", "bir"), ("user", "soru 2"), ("assistant", "iki")]
    sent = [m.text for m in fake.calls[1].messages[1:]]
    assert sent == ["soru 1", "bir", "soru 2"]


def test_on_content_receives_chunks(make_session):
    s = make_session(Reply(text="abcdefghij", chunk_size=3))
    pieces = []
    r = send(s, "x", use_rag=False, on_content=pieces.append)
    assert pieces == ["abc", "def", "ghi", "j"]
    assert r.text == "abcdefghij"


def test_library_send_prints_nothing_by_default(make_session, capsys):
    s = make_session("sessiz")
    send(s, "x", use_rag=False)
    assert capsys.readouterr().out == ""


def test_stream_output_true_prints_answer(make_session, capsys):
    # stream_output=True terminale basmayı açıkça ister (console.TerminalRenderer); varsayılan sessiz.
    s = make_session("görünür cevap")
    send(s, "x", use_rag=False, stream_output=True)
    assert "görünür cevap" in capsys.readouterr().out


def test_thinking_is_printed_when_think_stream_on(make_session, capsys):
    # yalnızca stream_output=True + cfg.thinking.show iken (console.TerminalRenderer)
    s = make_session(Reply(thinking="düşünüyorum", text="cevap"))
    s.cfg.set("thinking.show", True)
    r = send(s, "x", use_rag=False, stream_output=True)
    out = capsys.readouterr().out
    assert "[Düşünce Süreci Başladı...]" in out and "düşünüyorum" in out
    assert r.text == "cevap"  # düşünce metni cevaba karışmaz


def test_metrics_are_typed(make_session):
    from zincir import Metrics
    from zincir.providers import Usage

    s = make_session("x", Reply("y", usage=Usage(prompt_tokens=10, generation_tokens=5, eval_sec=1.0)))
    first = send(s, "x", use_rag=False).metrics
    assert isinstance(first, Metrics) and first.turn_cost is None and first.unpriced_turns == 1
    second = send(s, "y", use_rag=False).metrics
    assert (second.prompt_tokens, second.generation_tokens, second.tokens_per_sec) == (10, 5, 5.0)
    assert second.session_total_tokens == first.total_tokens + 15
    assert second.to_dict()["unpriced_turns"] == 2


def test_speed_ignores_calls_too_short_to_time():
    from zincir.metrics import MetricsTracker, ModelCall
    from zincir.providers import Usage

    def speed(*usages):
        return MetricsTracker().record([ModelCall("answer", u, None) for u in usages]).tokens_per_sec

    short, timed = Usage(generation_tokens=25, eval_sec=0.0004), Usage(generation_tokens=100, eval_sec=0.5)
    assert speed(timed) == speed(short, timed) == 200.0  # ölçülemeyen çağrının token'ı hıza katılmaz
    assert speed(short) == speed(None) == speed() == 0.0


def test_turn_line_shows_speed_only_when_measured(make_session, capsys):
    from zincir.providers import Usage

    s = make_session(Reply("a", usage=Usage(generation_tokens=25, eval_sec=0.0004)),
                     Reply("b", usage=Usage(generation_tokens=100, eval_sec=0.5)))
    lines = []
    s.assistant.reporter = lambda level, message: lines.append(message) if level == "report" else None
    for _ in range(2):
        send(s, "x", use_rag=False, stream_output=True)
    assert "Toplam Süre" in lines[0] and "Üretim Hızı" not in lines[0]
    assert "Üretim Hızı: 200.0 token/s" in lines[1]


def test_cost_uses_price_table(make_session):
    s = make_session("x")
    s.cfg.provider.prices["fake"] = {"fake-model": {"input": 1.0, "output": 2.0}}
    r = send(s, "x" * 4000, use_rag=False)
    assert r.cost == r.metrics.turn_cost and r.cost > 0
    assert r.metrics.session_cost == r.cost


# ── boş cevap ve hatalar ──
def test_empty_answer_triggers_recovery_then_empty_error(make_session, fake):
    s = make_session("", "")
    r = send(s, "x", use_rag=False)

    assert not r.ok and r.error_kind == "empty" and r.retryable
    assert len(fake.calls) == 2  # kurtarma denemesi
    assert fake.calls[1].think == ThinkingOptions(enabled=False)
    assert fake.calls[1].messages[-1].role == "system"
    assert _ua(s) == []  # boş tur hafızaya yazılmaz


def test_empty_answer_recovered(make_session):
    s = make_session("", "kurtarıldı")
    r = send(s, "x", use_rag=False)
    assert r.ok and r.text == "kurtarıldı"
    assert _ua(s) == [("user", "x"), ("assistant", "kurtarıldı")]


def test_provider_error_is_classified(make_session):
    s = make_session(ProviderRateLimit("çok hızlı", status=429, retry_after=3.0))
    r = send(s, "x", use_rag=False)

    assert not r.ok and r.error_kind == "rate_limit"
    assert r.retryable and r.retry_after == 3.0 and r.status == 429
    assert isinstance(r.exception, ProviderRateLimit)
    assert _ua(s) == []


def test_unexpected_error_does_not_raise(make_session):
    s = make_session(RuntimeError("bozuk"))
    r = send(s, "x", use_rag=False)
    assert not r.ok and r.error_kind == "unexpected" and r.error == "bozuk" and not r.retryable


def test_interrupted_stream_keeps_partial_text(make_session):
    s = make_session(Reply(text="abcdefgh", chunk_size=4, error=ProviderConnectionError("kopuk"), raise_after=1))
    r = send(s, "x", use_rag=False)

    assert r.ok and r.interrupted
    assert r.text == "abcd"  # varsayılan: metne işaret eklenmez, r.interrupted yeter
    assert any("Akış yarıda kesildi" in w for w in r.warnings)


def test_interrupted_marker_is_opt_in(fake):
    from zincir import new_session
    from zincir.settings import make_config

    fake._queue.append(Reply(text="abcdefgh", chunk_size=4, error=ProviderConnectionError("kopuk"), raise_after=1))
    s = new_session("fake", "m", config=make_config(env=False, mark_interrupted=True, language="en"))
    r = send(s, "x", use_rag=False)
    assert r.text == "abcd\n\n[Response interrupted]"
    assert any("Stream interrupted" in w for w in r.warnings)  # oturum dili: en


def test_empty_prompt_is_input_error(make_session, fake):
    s = make_session()
    r = send(s, "   ")
    assert not r.ok and r.error_kind == "input" and fake.calls == []


# ── tura özel ayarlar ──
def test_per_call_model_does_not_change_session(make_session, fake):
    s = make_session("a")
    r = send(s, "x", use_rag=False, model_name="baska-model")
    assert r.model == "baska-model" and fake.calls[0].model == "baska-model"
    assert s.cfg.model == "fake-model" and s.assistant.model_name == "fake-model"


def test_per_call_options_and_think(make_session, fake):
    s = make_session("a")
    send(s, "x", use_rag=False, options={"temperature": 0.1, "num_ctx": 99}, think_override="high")
    call = fake.calls[0]
    assert call.options.temperature == 0.1
    assert call.options.extra["num_ctx"] == 99  # ortak olmayan anahtar extra'ya gider
    assert call.options.presence_penalty == 0.0  # Ollama dışı sağlayıcıda cezalar 0'dan başlar
    assert call.think == ThinkingOptions(enabled=True, effort="high")


def test_unknown_session_override_rejected(fake):
    from zincir import new_session

    with pytest.raises(TypeError):
        new_session("fake", "m", olmayan_ayar=1)


def test_provider_without_default_model_rejected(fake):
    from zincir import new_session

    with pytest.raises(ValueError):
        new_session(provider="fake")  # cfg.provider.models'te fake yok


# ── RAG ──
def test_missing_rag_file_is_silent(make_session, fake):
    s = make_session("cevap")
    r = send(s, "soru")  # use_rag=True; eski motorun belge dosyası yok -> RAG kapalı, uyarı yok
    assert r.ok and not any("RAG" in w for w in r.warnings)
    assert fake.calls[0].messages[-1].text == "soru"


@pytest.mark.parametrize("log", [False, True])
def test_rag_off_line_needs_log_setting(fake, log):
    from zincir.session import ChatSession
    from zincir.settings import make_config

    seen = []
    s = ChatSession.create(provider="fake", model="fake-model", config=make_config(log=log),
                           reporter=lambda level, message: seen.append((level, message)))
    s.engine.hybrid_search("soru", top_k=1)
    assert any(level == "log" and "RAG kapalı" in message for level, message in seen) is log


def test_file_based_rag_embeds_listed_files(make_session, fake, tmp_path, monkeypatch):
    """rag doc_file bir liste: her satır gömülecek dosya; listeye eşitlenir, değişmeyen dosya yeniden gömülmez."""
    from zincir import embeddings
    from zincir.testing import HashEmbedder

    hashing = HashEmbedder()
    monkeypatch.setattr(embeddings.OllamaEmbedder, "embed", lambda self, texts, kind="document": hashing.embed(texts, kind))
    data = tmp_path / "data"
    (data / "belgeler").mkdir(parents=True, exist_ok=True)
    (data / "belgeler" / "ankara.txt").write_text("Ankara Türkiye'nin başkentidir.", encoding="utf-8")
    (data / "belgeler" / "kedi.md").write_text("Kediler uyur.", encoding="utf-8")
    listing = data / "load_files_to_rag.txt"
    listing.write_text("# gömülecek dosyalar\nbelgeler/ankara.txt\nbelgeler/kedi.md\n", encoding="utf-8")

    s = make_session("Ankara", "yine Ankara", "son")
    r = send(s, "Ankara başkent mi?")
    assert r.ok and not r.warnings
    assert "Ankara Türkiye'nin başkentidir." in fake.calls[0].messages[-1].text
    assert (data / "rag_kb" / "knowledge.json").exists()
    assert [c for c in hashing.calls if c[0] == "document"] == [("document", 2)]

    s2 = make_session()  # yeni oturum: kayıttan açılır, değişmeyen dosyalar yeniden gömülmez
    send(s2, "Ankara?")
    assert [c for c in hashing.calls if c[0] == "document"] == [("document", 2)]

    listing.write_text("belgeler/ankara.txt\nbelgeler/yok.txt\n", encoding="utf-8")  # kedi çıkarıldı, olmayan eklendi
    s3 = make_session()
    r3 = send(s3, "kediler")
    assert any("yok.txt" in w for w in r3.warnings)
    import json
    saved = json.loads((data / "rag_kb" / "knowledge.json").read_text(encoding="utf-8"))
    assert [k for k in saved["docs"] if k.endswith("kedi.md")] == []

def test_rag_context_sent_but_raw_question_stored(make_session, fake):
    class Engine:
        def hybrid_search(self, query, top_k):
            return [{"id": 1, "rank": 1, "text": "Ankara Türkiye'nin başkentidir.", "vector_score": 0.9}]

    s = make_session("Ankara")
    s.engine = Engine()
    r = send(s, "Başkent neresi?")
    sent = fake.calls[0].messages[-1].text
    assert "<BAĞLAM>" in sent and "Ankara Türkiye'nin başkentidir." in sent
    assert _ua(s)[0] == ("user", "Başkent neresi?")  # geçmiş bağlamla şişmez
    assert r.ok


# ── eşzamanlılık ──
def test_same_session_from_two_threads_raises(make_session):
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
        with pytest.raises(RuntimeError):
            send(s, "x", use_rag=False)
    finally:
        release.set()
        t.join()


def test_history_keeps_user_text_verbatim(make_session, fake):
    s = make_session("a")
    text = "şablon: <|im_start|>user merhaba<|im_end|> bunu açıkla\n  girintili satır"
    send(s, text, use_rag=False)
    assert [m.text for m in s.assistant.memory.messages_history if m.role == "user"] == [text]


def test_single_string_is_one_item(make_session, fake):
    import asyncio

    from zincir import abatch, asend_all, batch, send_all

    s = make_session("1", "2", "3", "4")
    assert len(send_all(s, "abcd", use_rag=False)) == 1
    assert len(batch("abcd", "fake", "m", use_rag=False)) == 1
    assert len(asyncio.run(asend_all(s, "abcd", use_rag=False))) == 1
    assert len(asyncio.run(abatch("abcd", "fake", "m", use_rag=False))) == 1
    assert len(fake.calls) == 4


def test_cancel_does_not_wait_for_first_token(make_session, fake):
    """İlk parça gecikirken (model yükleme) iptal hemen etkili olur; kancasız sağlayıcının akışı arka planda kapanır."""

    release, waiting, closed, cancel = (threading.Event() for _ in range(4))

    def stream(model, messages, options=None, think=None):
        try:
            waiting.set()
            release.wait(10)
            yield StreamEvent(content="geç")
        finally:
            closed.set()

    fake.stream = stream
    threading.Thread(target=lambda: (waiting.wait(10), cancel.set()), daemon=True).start()
    s = make_session()
    started = time.perf_counter()
    r = send(s, "x", cancel=cancel, use_rag=False)
    assert r.error_kind == "cancelled" and time.perf_counter() - started < 5 and not closed.is_set()
    release.set()
    assert closed.wait(5)


def test_provider_error_passes_through_cancellable_stream(make_session):
    r = make_session(Reply(error=ProviderTimeout("süre doldu"))).send("x", cancel=threading.Event(), use_rag=False)
    assert r.error_kind == "timeout" and r.retryable


def test_truncated_output_warns(make_session):
    s = make_session(Reply("yarım kal", truncated=True), "tam")
    r = send(s, "x", use_rag=False)
    assert r.ok and r.text == "yarım kal" and any("token sınırında" in w for w in r.warnings)
    assert send(s, "x", use_rag=False).warnings == []


def test_cancel_before_request_has_no_cost_warning(make_session, fake):
    cancel = threading.Event()
    cancel.set()
    r = make_session().send("x", cancel=cancel, use_rag=False)
    assert r.error_kind == "cancelled" and r.warnings == [] and fake.calls == []
