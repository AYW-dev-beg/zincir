"""Araç dosyası: @tool, tools=["araclar.py", işlev], terminal sohbetinde araç ve onay."""
from __future__ import annotations

import sys

import pytest

from zincir import chat, cli, new_session, send, tool
from zincir.testing import Reply

FILE = '''
from __future__ import annotations
from dataclasses import dataclass
from zincir import tool, Tool

print_count = []

@dataclass
class Adres:
    il: str

def gizli(): "işaretsiz"

@tool
def stok(urun: str) -> int:
    """Stok adedi."""
    print_count.append(1)
    return len(print_count)

takma = stok

@tool(name="gonder", description="Gönderir.")
def _gonder(adres: Adres) -> str:
    return adres.il

hazir = Tool(gizli, name="hazir")
'''


def ek(a: int) -> int:
    return a


@pytest.fixture
def path(tmp_path):
    file = tmp_path / "araclar.py"
    file.write_text(FILE, encoding="utf-8")
    return file


def names(call):
    return [spec.name for spec in call.options.tools]


def test_file_and_functions_together(make_session, fake, path):
    s = make_session(Reply(tool_calls=[("stok", {"urun": "a"}), ("gonder", {"adres": {"il": "Van"}}), ("ek", {"a": 4})]), "ok",
                     tools=["araclar.py", ek])  # göreli yol: çalışma klasörü
    r = send(s, "x")
    assert names(fake.calls[0]) == ["stok", "gonder", "hazir", "ek"]
    assert fake.calls[0].options.tools[1].description == "Gönderir."
    assert [run.output for run in r.tool_runs] == ["1", "Van", "4"]


def test_file_is_loaded_once_and_works_per_turn(make_session, path):
    s = make_session(Reply(tool_calls=[("stok", {"urun": "a"})]), "ok", Reply(tool_calls=[("stok", {"urun": "a"})]), "ok")
    outputs = [send(s, "x", tools=path).tool_runs[0].output for _ in range(2)]
    assert outputs == ["1", "2"]  # modül durumu turlar arasında korunur


def test_marked_function_is_still_a_function(make_session, fake):
    @tool(name="toplama")
    def topla(a: int, b: int) -> int:
        return a + b

    assert topla(1, 2) == 3
    send(make_session("ok", tools=[topla]), "x")
    assert names(fake.calls[0]) == ["toplama"]
    with pytest.raises(TypeError):
        tool("toplama")


@pytest.mark.parametrize("content, message", [
    (None, "bulunamadı"), ("def f(): pass", "@tool"), ("1/0", "ZeroDivisionError"), ("def (", "SyntaxError"),
])
def test_bad_files_fail_when_session_is_created(fake, tmp_path, content, message):
    file = tmp_path / "bozuk.py"
    if content is not None:
        file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        new_session("fake", "m", tools=[file])
    r = send(new_session("fake", "m"), "x", tools=[file])
    assert r.error_kind == "input" and message in r.error


def test_same_name_in_file_and_main(make_session, path):
    def stok() -> int:
        return 0

    r = send(make_session(tools=[path, stok]), "x")
    assert r.error_kind == "input" and "stok" in r.error


# ── terminal sohbeti ──
@pytest.fixture
def terminal(fake, monkeypatch):
    monkeypatch.setenv("ZINCIR_PROVIDER", "fake")
    monkeypatch.setenv("ZINCIR_MODEL", "m")
    monkeypatch.setattr(cli, "_default_session", None)

    def run(answers, *replies, **kwargs):
        fake._queue.extend(replies)
        lines = iter(answers)

        def read(prompt=""):
            try:
                return next(lines)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setattr("builtins.input", read)
        chat(**kwargs)
        return [part.content for call in fake.calls for m in call.messages if m.role == "tool" for part in m.parts]

    return run


CALL = Reply(tool_calls=[("ek", {"a": 4})])


def test_chat_asks_before_running(terminal, capsys):
    results = terminal(["soru", "e", "soru", "h"], CALL, "ok", CALL, "ok", tools=[ek])
    out = capsys.readouterr().out
    assert "Araçlar: ek" in out and '{"a": 4}' in out
    assert results[0] == "4" and results[-1] != "4"


def test_chat_always_answer_is_remembered(terminal):
    assert terminal(["soru", "t", "soru"], CALL, "ok", CALL, "ok", tools=[ek]) == ["4", "4"]


def test_chat_custom_approve_does_not_ask(terminal):
    assert terminal(["soru"], CALL, "ok", tools=[ek], approve=lambda call: True) == ["4"]


def test_command_line(monkeypatch, path, terminal, capsys):
    from zincir import __main__ as entry

    monkeypatch.setattr("builtins.input", lambda *_: (_ for _ in ()).throw(EOFError()))
    monkeypatch.setattr(sys, "argv", ["zincir", "--tools", str(path)])
    entry.main()
    assert "stok, gonder, hazir" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["zincir", "--tools", "yok.py"])
    with pytest.raises(SystemExit, match="yok.py"):
        entry.main()
