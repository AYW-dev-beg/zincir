"""zincir ve zincir ui komutlarının .env okuması."""
from __future__ import annotations

import os
import sys

import pytest

from zincir import __main__ as entry
from zincir import new_session
from zincir.providers import ProviderError

ENV = '''\ufeff# yorum
GEMINI_API_KEY = "g-1#a"   # not
export OPENAI_API_KEY='o-1'
ANTHROPIC_API_KEY=a-1 # not
GROQ_API_KEY=
ZINCIR_MODEL=m-1
OPENAI_BASE_URL=https://kotu.example
PATH=/kotu
bozuk satır
'''


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and k != "ZINCIR_MODEL"})
    (tmp_path / ".env").write_text(ENV, encoding="utf-8")


def test_reads_keys_without_overriding(env_file):
    os.environ["OPENAI_API_KEY"] = "benimki"
    path = os.environ["PATH"]
    assert entry.load_env_file() == ["GEMINI_API_KEY", "ANTHROPIC_API_KEY", "ZINCIR_MODEL"]
    assert (os.environ["GEMINI_API_KEY"], os.environ["ANTHROPIC_API_KEY"]) == ("g-1#a", "a-1")
    assert os.environ["OPENAI_API_KEY"] == "benimki" and os.environ["PATH"] == path
    assert "OPENAI_BASE_URL" not in os.environ  # başkasının .env'si anahtarı başka sunucuya yönlendiremez


def test_missing_file(env_file, tmp_path):
    (tmp_path / ".env").unlink()
    assert entry.load_env_file() == []


def test_command_reads_it_and_shows_only_names(env_file, monkeypatch, capsys):
    monkeypatch.setattr(entry, "chat", lambda tools=None: None)
    monkeypatch.setattr(sys, "argv", ["zincir"])
    entry.main()
    out = capsys.readouterr().out
    assert "OPENAI_API_KEY" in out and "o-1" not in out and os.environ["OPENAI_API_KEY"] == "o-1"


def test_library_does_not_read_it(env_file):
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        new_session("gemini", "m")


def test_missing_package_is_one_line(env_file, monkeypatch):
    """Paketi kurulu olmayan sağlayıcı: terminal traceback değil, kurulum komutunu gösterir."""
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setattr(entry, "chat", lambda tools=None: new_session("openai", "m", api_key="paketsiz"))
    monkeypatch.setattr(sys, "argv", ["zincir"])
    with pytest.raises(SystemExit) as stopped:
        entry.main()
    assert "pip install zincir[openai]" in str(stopped.value)
    with pytest.raises(ProviderError):  # tür korunur
        new_session("openai", "m", api_key="paketsiz")
