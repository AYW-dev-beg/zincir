"""Yapılandırma: tek Config (settings.py), new_session argümanları ve ortam değişkenleri; global durum yok."""
from __future__ import annotations

import pytest

from zincir import new_session, send
from zincir.providers import register_provider, unregister_provider
from zincir.settings import make_config
from zincir.testing import FakeProvider


@pytest.fixture
def captured():
    """Sağlayıcı oluşturulurken verilen ProviderSettings'i yakalar."""
    seen = []
    register_provider("capture", lambda st: seen.append(st) or FakeProvider(name="capture"))
    yield seen
    unregister_provider("capture")


def test_api_key_and_base_url_per_session(captured):
    new_session("capture", "m", api_key="k1", base_url="http://a")
    new_session("capture", "m", api_key="k2")
    assert (captured[0].api_key, captured[0].base_url) == ("k1", "http://a")
    assert (captured[1].api_key, captured[1].base_url) == ("k2", None)


def test_api_key_from_environment(captured, monkeypatch):
    monkeypatch.setenv("CAPTURE_API_KEY", "env-key")
    monkeypatch.setenv("CAPTURE_BASE_URL", "http://env")
    new_session("capture", "m")
    assert (captured[-1].api_key, captured[-1].base_url) == ("env-key", "http://env")


def test_explicit_key_beats_environment(captured, monkeypatch):
    monkeypatch.setenv("CAPTURE_API_KEY", "env-key")
    new_session("capture", "m", api_key="arg-key")
    assert captured[-1].api_key == "arg-key"


def test_shared_config_is_not_mutated(captured):
    cfg = make_config(env=False)
    s = new_session("capture", "m", api_key="gizli", config=cfg, think="high")
    assert cfg.provider.api_keys == {} and s.cfg.provider.api_keys == {"capture": "gizli"}
    assert cfg.thinking.enabled is False and s.cfg.thinking.effort == "high"
    assert s.assistant.cfg is s.cfg  # motor ve oturum aynı ayar nesnesini okur


def test_provider_and_model_from_environment(fake, monkeypatch):
    monkeypatch.setenv("ZINCIR_PROVIDER", "fake")
    monkeypatch.setenv("ZINCIR_MODEL", "env-model")
    s = new_session()
    assert s.assistant.provider_name == "fake" and s.cfg.model == "env-model"
    assert s.cfg.source("provider.name") == "env"


def test_data_dir_from_environment(fake, monkeypatch, tmp_path):
    monkeypatch.setenv("ZINCIR_DATA_DIR", str(tmp_path / "veri"))
    s = new_session("fake", "m", record=True)
    send(s, "x", use_rag=False)
    assert (tmp_path / "veri" / "sessions").is_dir()


def test_make_config_sections():
    cfg = make_config(env=False, provider={"name": "OpenAI", "models": {"openai": "gpt-x"}}, rag={"k": 9})
    assert (cfg.provider.name, cfg.model, cfg.rag.k) == ("openai", "gpt-x", 9)
    assert set(make_config(env=False, provider={"prices": {"x": {}}}).provider.prices) > {"x", "ollama"}  # sözlükler birleşir


def test_missing_model_is_clear_error(fake):
    cfg = make_config(env=False, provider={"name": "fake"})
    with pytest.raises(ValueError, match="model"):
        new_session(config=cfg)


def test_system_prompt_argument(fake):
    fake._queue.append("ok")
    s = new_session("fake", "m", system_prompt="Kısa cevap ver.")
    send(s, "x", use_rag=False)
    assert fake.calls[0].messages[0].text == "Kısa cevap ver."


def test_old_flat_names_rejected(fake):
    with pytest.raises(TypeError):
        new_session("fake", "a", model_name="b")
    with pytest.raises(TypeError):
        new_session("fake", "a", think_mode=True)


def test_session_arguments_reach_config(fake):
    s = new_session("fake", "m", language="en", think=True, stream=False, record=False, trusted_input=False)
    assert (s.cfg.language, s.cfg.thinking.enabled, s.cfg.stream, s.cfg.trusted_input) == ("en", True, False, False)
    assert s.cfg.source("trusted_input") == "session"
