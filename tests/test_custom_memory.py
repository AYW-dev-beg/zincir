"""Değiştirilebilir hafıza: new_session(memory=...)."""
from __future__ import annotations

import pytest

from zincir import Message, batch, new_session, open_session, send
from zincir.memory import ChatMemory


class Duz:
    """En küçük hafıza: yalnızca zorunlu üyeler; meta'yı bilerek saklamaz."""

    def __init__(self):
        self.messages_history = []

    def set_system_prompt(self, system_prompt):
        self.messages_history = [Message.of("system", system_prompt)] + self.messages_history[1:]

    def add(self, message):
        self.messages_history.append(Message.of(message.role, message.text))

    def clear_history(self):
        self.messages_history = self.messages_history[:1]


def test_minimal_memory_is_used(make_session, fake):
    memory = Duz()
    s = make_session("a", "b", memory=memory, system_prompt="S")
    assert send(s, "1", use_rag=False).ok and send(s, "2", use_rag=False).ok
    assert [m.text for m in fake.calls[-1].messages] == ["S", "1", "a", "2"]
    assert [m.text for m in memory.messages_history] == ["S", "1", "a", "2", "b"]
    s.assistant.clear_history()
    assert [m.text for m in memory.messages_history] == ["S"]


def test_minimal_memory_records_and_resumes(make_session, fake):
    s = make_session("a", "b", memory=Duz(), record=True)
    first = send(s, "1", use_rag=False)
    assert first.ok and not first.warnings
    session_id = s.assistant.session_info()["id"]

    memory = Duz()
    s2 = open_session(session_id, "fake", "fake-model", memory=memory)
    assert [m.text for m in memory.messages_history][1:] == ["1", "a"]
    send(s2, "2", use_rag=False)
    assert [m.text for m in fake.calls[-1].messages][1:] == ["1", "a", "2"]


def test_untrusted_turn_is_remembered_even_if_memory_drops_meta(make_session):
    s = make_session("a", "b", "c", memory=Duz())
    assert send(s, "web", trusted=False, use_rag=False).trusted is False
    assert send(s, "ben", use_rag=False).trusted is False  # bağlamda hâlâ güvenilmeyen içerik var
    s.assistant.clear_history()
    assert send(s, "ben", use_rag=False).trusted is True


def test_chat_memory_subclass_keeps_summaries(make_session, fake):
    class Buyuk(ChatMemory):
        def add(self, message):
            if message.role == "user":
                message = Message.of("user", message.text.upper(), meta=message.meta)
            return super().add(message)

    s = make_session("a", "b", "c", "ÖZET", memory=Buyuk)  # sınıf da verilebilir
    s.cfg.set("memory.summarize_at", 101)  # mutlak eşik (token)
    for q in ("bir", "iki", "uc"):
        send(s, q * 200, use_rag=False)
    texts = [m.text for m in s.assistant.memory.messages_history]
    assert any("ÖZET" in x for x in texts) and any("UC" in x for x in texts)


def test_zero_limit_overrides_custom_memory(make_session, fake):
    """should_summarize'ı sınırı denetlemeyen hafızada da summarize_at=0 özetlemeyi kapatır."""
    class Hep(ChatMemory):
        def should_summarize(self):
            return self.total_token >= self.max_token_limit

    s = make_session("a", "b", "c", memory=Hep)
    s.cfg.set("memory.summarize_at", 0)
    for _ in range(3):
        send(s, "x", use_rag=False)
    assert len(fake.calls) == 3


def test_bad_memory_rejected(fake):
    class Eksik:
        messages_history = []

        def add(self, message): ...

    with pytest.raises(TypeError, match="set_system_prompt"):
        new_session("fake", "m", memory=Eksik())


def test_batch_needs_memory_factory(fake):
    fake._queue.extend(["1", "2"])
    results = batch(["a", "b"], "fake", "m", memory=Duz, concurrency=1, use_rag=False)
    assert [r.text for r in results] == ["1", "2"] and all(len(c.messages) == 2 for c in fake.calls)
    with pytest.raises(TypeError):
        batch(["a"], "fake", "m", memory=Duz())


def test_only_summarizer_can_be_replaced(make_session, fake):
    """Kendi özetleyicini bağlamak: ChatMemory'den türet, yalnızca summarize_and_reset'i yaz."""
    class KendiOzetim(ChatMemory):
        def summarize_and_reset(self, complete, summary_prompt):
            self.messages_history = self.messages_history[:1] + [Message.of("system", "kendi özetim")]

    s = make_session("a", "b", memory=KendiOzetim)
    s.cfg.set("memory.summarize_at", 101)
    send(s, "x" * 2000, use_rag=False)
    assert [m.text for m in s.assistant.memory.messages_history][1:] == ["kendi özetim"]
    assert len(fake.calls) == 1  # özet için modele gidilmedi
