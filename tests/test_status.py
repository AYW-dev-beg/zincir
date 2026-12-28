"""Status olayları (şu an ne yapılıyor) ve terminaldeki geçici durum satırı."""
from __future__ import annotations

import io

from zincir import send
from zincir import console
from zincir.events import Notice, Status, TextDelta, ThinkingDelta
from zincir.providers import ProviderTimeout
from zincir.settings import make_config
from zincir.testing import Reply


def states(s, **kwargs):
    events = []
    r = send(s, "x", on_event=events.append, **kwargs)
    return r, [e.state + (f":{e.detail}" if e.detail else "") for e in events if isinstance(e, Status)]


class Engine:
    def hybrid_search(self, query, top_k):
        return []


def bul(no: int) -> str:
    return "kargoda"


def test_rag_tool_thinking(make_session):
    s = make_session(Reply(tool_calls=[("bul", {"no": 1})]), Reply("tamam", thinking="hmm"), knowledge=Engine())
    _, got = states(s, tools=[bul])
    assert got == ["retrieving", "waiting", "tool:bul", "waiting", "thinking", "answering"]


def test_blocked_tool_is_not_reported_as_running(make_session):
    s = make_session(Reply(tool_calls=[("bul", {"no": 1})]), "tamam")
    _, got = states(s, tools=[bul], approve=lambda c: False)
    assert got == ["waiting", "waiting", "answering"]


def test_retrieving_only_when_there_are_documents(make_session, tmp_path):
    _, got = states(make_session("a"))
    assert "retrieving" not in got
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "load_files_to_rag.txt").write_text("yok.md", encoding="utf-8")
    _, got = states(make_session("a"))
    assert got[0] == "retrieving"


def test_code_schema_and_summary(make_session):
    s = make_session("```python\nprint(1/0)\n```", "```python\nprint(1)\n```", code_policy="always")
    assert states(s)[1] == ["waiting", "answering", "running_code", "fixing", "running_code"]
    s = make_session("bozuk", "yine")
    assert states(s, schema=int, schema_retries=1)[1] == ["waiting", "answering", "fixing"]
    s = make_session("a", "b", "c", "ÖZET", config=make_config(memory={"summarize_at": 101}))
    big = {"prompt": "x" * 1000, "use_rag": False}
    for _ in range(2):
        send(s, **big)
    assert states(s)[1] == ["waiting", "answering", "summarizing"]


def test_text_follows_session_language(make_session):
    for language, expected in (("tr", "Model bekleniyor..."), ("en", "Waiting for the model...")):
        events = []
        send(make_session("a", language=language), "x", on_event=events.append)
        assert next(e for e in events if isinstance(e, Status)).text == expected


# ── terminal ──
class Tty(io.StringIO):
    def isatty(self):
        return True


def screen(raw: str) -> str:
    """\\b'yi uygulayınca ekranda kalan metin."""
    out, pos = [], 0
    for ch in raw:
        if ch == "\b":
            pos -= 1
        else:
            out[pos:pos + 1] = [ch]
            pos += 1
    return "".join(out).rstrip(" ")


def test_status_line_is_erased_and_prefix_kept(make_session, monkeypatch):
    out = Tty()
    monkeypatch.setattr("sys.stdout", out)
    s = make_session(Reply(tool_calls=[("bul", {"no": 1})]), Reply("tamam", thinking="hmm"), knowledge=Engine())
    out.write("model: ")
    r = send(s, "x", tools=[bul], stream_output=True)
    raw = out.getvalue()
    assert r.ok and all(f"[{x}" in raw for x in ("Belgeler aranıyor", "Model bekleniyor", "Araç çalışıyor", "Düşünüyor"))
    assert screen(raw) == "model: tamam\n"


def test_status_line_cleared_on_error_and_before_reports(make_session, monkeypatch):
    out = Tty()
    monkeypatch.setattr("sys.stdout", out)
    send(make_session(ProviderTimeout("t")), "x", stream_output=True)
    assert "Model bekleniyor" in out.getvalue() and screen(out.getvalue()) == ""
    console.show_status("Bekliyor")
    console.print_reporter("warn", "dikkat")
    assert screen(out.getvalue()).strip() == "[Uyarı] dikkat"


def test_redirected_output_has_no_status(make_session, capsys):
    send(make_session("tamam"), "x", stream_output=True)
    assert capsys.readouterr().out == "tamam\n"


# ── new_session(status=True): cevap basılmadan yalnızca durum yazısı ──
def test_status_option_shows_and_erases(make_session, monkeypatch):
    out = Tty()
    monkeypatch.setattr("sys.stdout", out)
    asked = []

    def approve(call):
        asked.append(screen(out.getvalue()))  # onay sorusu durum yazısına yapışmasın
        return True

    s = make_session(Reply(tool_calls=[("bul", {"no": 1})]), "gizli cevap", ProviderTimeout("t"), tools=[bul], approve=approve,
                     status=True)
    assert send(s, "x").ok and not send(s, "y").ok
    raw = out.getvalue()
    assert "[Model bekleniyor" in raw and "[Araç çalışıyor" in raw
    assert "gizli cevap" not in raw and screen(raw) == "" and asked == [""]


def test_status_option_is_off_by_default_and_with_own_output(make_session, monkeypatch):
    out = Tty()
    monkeypatch.setattr("sys.stdout", out)
    send(make_session("a"), "x")
    s = make_session("a", "b", "c", status=True)
    send(s, "x", on_event=lambda event: None)
    send(s, "x", on_content=lambda text: None)
    list(s.send_stream("x"))
    assert out.getvalue() == ""


def test_status_option_not_written_to_redirected_output(make_session, capsys):
    send(make_session("a", status=True), "x")
    assert capsys.readouterr().out == ""


def test_history_survives_provider_switch(make_session):
    from zincir.testing import FakeProvider, use_fake_provider

    s = make_session("merhaba Deniz")
    send(s, "Adım Deniz.", use_rag=False)
    with use_fake_provider(FakeProvider(["Deniz"]), name="anthropic") as other:
        s.set_provider("anthropic", "m2")
        r = send(s, "Adım neydi?", use_rag=False)
    assert (r.provider, r.model, r.text) == ("anthropic", "m2", "Deniz")
    assert [m.text for m in other.calls[0].messages][-3:] == ["Adım Deniz.", "merhaba Deniz", "Adım neydi?"]
