"""Slash komutları kütüphane yolunda (send) input()/print açmadan çalışır."""
from __future__ import annotations

from zincir import send
from zincir.commands import looks_like_command
from zincir.i18n import t


def test_model_command(make_session, fake):
    s = make_session()
    r = send(s, "/model yeni-model", allow_commands=True)
    assert r.ok and r.kind == "command"
    assert s.cfg.model == "yeni-model" and s.previous_model == "fake-model"
    assert fake.unloaded == ["fake-model"]  # unload_on_model_switch=True


def test_think_command_writes_session_config(make_session):
    s = make_session()
    r = send(s, "/think mode_on", allow_commands=True)
    assert r.ok and s.cfg.thinking.enabled is True and s.cfg.source("thinking.enabled") == "session"


def test_missing_argument_is_error_not_input(make_session):
    s = make_session()
    r = send(s, "/think", allow_commands=True)  # etkileşimsiz oturum: input() açılmaz
    assert not r.ok and r.error_kind == "command"


def test_unknown_command(make_session):
    s = make_session()
    r = send(s, "/yok", allow_commands=True)
    assert not r.ok and "Bilinmeyen komut" in r.text


def test_provider_command_switches_model(make_session):
    s = make_session()
    r = send(s, "/provider fake ikinci-model", allow_commands=True)
    assert r.ok and s.cfg.model == "ikinci-model"


def test_provider_command_failure_is_error(make_session):
    s = make_session()
    r = send(s, "/provider olmayan", allow_commands=True)
    assert not r.ok and r.error_kind == "command" and "Sağlayıcı değiştirilmedi" in r.text
    assert s.cfg.model == "fake-model"


def test_clear_command(make_session):
    s = make_session("a")
    send(s, "x", use_rag=False)
    send(s, "/clear", allow_commands=True)
    assert [m.role for m in s.assistant.memory.messages_history] == ["system"]


def test_config_command_shows_source(make_session):
    s = make_session()
    r = send(s, "/config provider.name rag.k", allow_commands=True)
    assert "provider.name = fake  [session]" in r.text and "rag.k = 3  [default]" in r.text
    assert not send(s, "/config rag_k", allow_commands=True).ok  # eski düz adlar yok


def test_commands_can_be_disabled(make_session, fake):
    s = make_session("modele gitti")
    r = send(s, "/model x", use_rag=False)  # varsayılan kapalı
    assert r.kind == "chat" and r.text == "modele gitti"


def test_paths_are_not_commands():
    assert looks_like_command("/model x")
    assert not looks_like_command("/etc/hosts nedir?")
    assert not looks_like_command("selam /model")


def test_model_output_as_input_does_not_run_commands(make_session, fake):
    """İş akışında modelin "/clear" çıktısı sonraki adımın girdisi olursa düz metindir."""
    s = make_session("/clear", "tamam")
    first = send(s, "soru", use_rag=False)
    second = send(s, first.text, use_rag=False)
    assert second.ok and second.kind == "chat" and second.text == "tamam"
    assert fake.calls[-1].messages[-1].text == "/clear"
    assert "soru" in [m.text for m in s.assistant.memory.messages_history]


def test_status_sees_key_from_environment(monkeypatch, make_session):
    s = make_session()
    s.cfg.set("provider.name", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    without = send(s, "/status", allow_commands=True).text
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-gizli")
    with_key = send(s, "/status", allow_commands=True).text
    assert t("cmd.key_missing", "tr") in without and t("cmd.key_present", "tr") in with_key and "sk-gizli" not in with_key


def test_model_prompt_follows_language(monkeypatch, make_session):
    asked = []
    monkeypatch.setattr("builtins.input", lambda text="": asked.append(text) or "yeni-model")
    for language in ("tr", "en"):
        s = make_session(language=language)
        s.interactive = True
        assert send(s, "/model", allow_commands=True).ok and s.model == "yeni-model"
    assert asked == [t("cmd.model_prompt", "tr"), t("cmd.model_prompt", "en")]
