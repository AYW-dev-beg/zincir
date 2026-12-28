"""Dil seçimi, katalog tutarlılığı ve oturum dilinde mesajlar."""
from __future__ import annotations

import ast
import pathlib
import string

import pytest

import zincir
from zincir import i18n, new_session, send
from zincir.executors import LocalExecutor
from zincir.i18n import normalize_language, resolve_language, t, use_language
from zincir.i18n_messages import MESSAGES


@pytest.mark.parametrize("raw, code", [
    ("tr_TR.UTF-8", "tr"), ("tr-TR", "tr"), ("TR", "tr"), ("Turkish_Türkiye.1254", "tr"),
    ("en_US.UTF-8", "en"), ("C", None), ("POSIX", None), ("", None), (None, None),
])
def test_normalize_language(raw, code):
    assert normalize_language(raw) == code


def test_detection_order(monkeypatch):
    for var in ("ZINCIR_LANG", "LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(i18n.locale, "getlocale", lambda: (None, None))
    assert i18n.detect_language() == "en"  # hiçbir ipucu yok
    monkeypatch.setenv("LANG", "tr_TR.UTF-8")
    assert i18n.detect_language() == "tr"
    monkeypatch.setenv("LC_ALL", "C")  # tanınmayan değer atlanır
    assert i18n.detect_language() == "tr"
    monkeypatch.setenv("ZINCIR_LANG", "en")
    assert i18n.detect_language() == "en"
    monkeypatch.setenv("ZINCIR_LANG", "xx")  # desteklenmeyen dil atlanır
    assert i18n.detect_language() == "tr"
    assert resolve_language("en") == "en"


def test_use_language_and_fallback():
    with use_language("en"):
        assert t("turn.empty_request") == "Empty request."
    with use_language("tr"):
        assert t("turn.empty_request") == "Boş istek."
    assert t("yok.boyle.anahtar") == "yok.boyle.anahtar"


def test_register_new_language():
    i18n.register_messages("de", {"turn.empty_request": "Leere Anfrage."})
    assert t("turn.empty_request", lang="de") == "Leere Anfrage."
    assert t("turn.cancelled", lang="de") == "The turn was cancelled."  # eksik anahtar İngilizceye düşer


def test_catalog_placeholders_match():
    formatter = string.Formatter()
    for key, entry in MESSAGES.items():
        assert set(entry) == {"en", "tr"}, key
        fields = [{f for _, f, _, _ in formatter.parse(text) if f} for text in entry.values()]
        assert fields[0] == fields[1], key


def test_every_used_key_exists():
    root = pathlib.Path(zincir.__file__).parent
    missing = set()
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("t", "template") and node.args
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                if node.args[0].value not in MESSAGES:
                    missing.add((path.name, node.args[0].value))
    assert not missing


# ── oturum dili ──
def test_session_language_english(fake):
    fake._queue.append("ok")
    s = new_session("fake", "m", language="en")
    assert send(s, "   ").error == "Empty request."
    send(s, "hi", use_rag=False)
    assert fake.calls[0].messages[0].text == "You are a helpful assistant. Answer clearly and concisely."


def test_session_language_turkish(fake):
    fake._queue.append("tamam")
    s = new_session("fake", "m", language="tr")
    send(s, "selam", use_rag=False)
    assert fake.calls[0].messages[0].text == "Yardımcı bir asistansın. Açık ve kısa cevap ver."


def test_model_facing_texts_follow_session_language(fake):
    from dataclasses import dataclass

    @dataclass
    class Answer:
        value: str

    class Engine:
        def hybrid_search(self, query, top_k):
            return [{"id": 1, "rank": 1, "text": "doc", "source": "a.md", "relevant": True}]

    fake._queue.append('{"value": "x"}')
    s = new_session("fake", "m", language="en")
    s.engine = Engine()
    send(s, "question", schema=Answer)
    sent = fake.calls[0].messages[-1].text
    assert "<CONTEXT>" in sent and "source: a.md" in sent and "JSON schema:" in sent
    assert "BAĞLAM" not in sent


def test_explicit_system_prompt_wins(fake):
    fake._queue.append("ok")
    s = new_session("fake", "m", language="en", system_prompt="Sen bir korsansın.")
    send(s, "x", use_rag=False)
    assert fake.calls[0].messages[0].text == "Sen bir korsansın."


def test_sandbox_messages_follow_language():
    with use_language("en"):
        assert "Security violation" in LocalExecutor().run("import os").output
    with use_language("tr"):
        assert "Güvenlik İhlali" in LocalExecutor().run("import os").output


def test_code_check_feedback_in_english(fake):
    fake._queue.extend(["```python\nimport os\n```", "vazgeçtim"])
    s = new_session("fake", "m", language="en", code_policy="always")
    r = send(s, "x", use_rag=False)
    assert "module 'os' is not allowed" in r.code_runs[0].output


def test_cli_session_uses_cli_prompt_and_marker(fake, monkeypatch):
    from zincir.session import ChatSession

    monkeypatch.setenv("ZINCIR_PROVIDER", "fake")
    monkeypatch.setenv("ZINCIR_MODEL", "m")

    s = ChatSession.create_default()
    assert "tool_code" in s.assistant._resolve_system_prompt() or "tool_code" in s.assistant.memory.system_prompt_text
    assert s.cfg.mark_interrupted is True
