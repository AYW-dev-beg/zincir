"""Özetleme ve oturum kaydı / kaldığı yerden açma."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from zincir import list_sessions, open_session, send
from zincir.providers import Usage
from zincir.settings import ThinkingOptions
from zincir.testing import Reply

BIG = Usage(prompt_tokens=1000, generation_tokens=10)


def test_summarization_keeps_last_four_messages(make_session, fake):
    s = make_session(Reply("c1", usage=BIG), Reply("c2", usage=BIG), Reply("c3", usage=BIG), "KISA ÖZET")
    s.cfg.set("memory.summarize_at", 200)  # mutlak eşik (token)
    for q in ("q1", "q2", "q3"):
        assert send(s, q, use_rag=False).ok

    history = s.assistant.memory.messages_history
    assert history[0].role == "system"
    assert "KISA ÖZET" in history[1].text and history[1].meta["kind"] == "summary"
    assert [m.text for m in history[2:]] == ["c1", "q2", "c2", "q3", "c3"][-4:]
    assert len([m for m in s.assistant.memory.total_history if m.role != "system"]) == 6  # ham geçmiş tam

    summary_call = fake.calls[-1]
    assert summary_call.think == ThinkingOptions(enabled=False)
    assert summary_call.messages[-1].role == "system"  # özet talimatı


def test_token_limit_parsing(make_session):
    s = make_session()
    eng = s.assistant
    for value, expected in ((None, int(32768 * 0.7)), ("50%", 16384), (70, int(32768 * 0.7)), (22000, 22000)):
        eng.cfg.memory.summarize_at = value
        assert eng._resolve_token_limit() == expected


@pytest.mark.parametrize("value", [0, "0", "0%"])
def test_zero_turns_summaries_off(make_session, fake, value):
    s = make_session(*[Reply("c", usage=Usage(prompt_tokens=10**6))] * 5)
    s.cfg.set("memory.summarize_at", value)
    for _ in range(5):
        r = send(s, "x", use_rag=False)
        assert r.ok and r.warnings == [] and list(r.cost_parts) == ["answer"]
    assert len(fake.calls) == 5 and not s.assistant.memory.should_summarize()


@pytest.mark.parametrize("value", [-1, -0.5, "-5%", "çok"])
def test_invalid_summary_limit_warns_and_uses_default(make_session, value):
    s = make_session("c")
    s.cfg.set("memory.summarize_at", value)
    assert any("summarize_at" in w for w in send(s, "x", use_rag=False).warnings)
    assert s.assistant.memory.max_token_limit == int(32768 * 0.7)


def test_recording_and_resume(make_session, fake):
    s = make_session("cevap 1", "cevap 2", record=True, title="Deneme Oturumu")
    send(s, "soru 1", use_rag=False)
    info = s.assistant.session_info()
    folder = Path(info["path"])
    assert info["recording"] and folder.name.endswith("_deneme-oturumu")

    events = [json.loads(l) for l in (folder / "messages.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["seq"], e["role"], e["content"]) for e in events] == [(1, "user", "soru 1"), (2, "assistant", "cevap 1")]
    assert events[0]["provider"] == "fake" and events[0]["model"] == "fake-model"
    assert json.loads((folder / "meta.json").read_text(encoding="utf-8"))["last_seq"] == 2

    listed = list_sessions()
    assert [m["id"] for m in listed] == [info["id"]]

    resumed = open_session(info["id"][:15], "fake", "fake-model")
    contents = [m.text for m in resumed.assistant.memory.messages_history if m.role != "system"]
    assert contents == ["soru 1", "cevap 1"]
    send(resumed, "soru 2", use_rag=False)
    last = json.loads((folder / "messages.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["seq"] == 5 and last["content"] == "cevap 2"  # 3 = resume olayı


def test_no_recording_leaves_no_files(make_session, tmp_path):
    s = make_session("a")
    send(s, "x", use_rag=False)
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\x85"])
def test_line_separator_in_message_survives_resume(make_session, fake, mark):
    s = make_session(f"cevap{mark}devam", record=True)
    send(s, f"soru{mark}devam", use_rag=False)
    again = open_session(s.assistant.session_info()["id"], "fake", "fake-model")
    texts = [m.text for m in again.assistant.memory.total_history]
    assert f"soru{mark}devam" in texts and f"cevap{mark}devam" in texts
