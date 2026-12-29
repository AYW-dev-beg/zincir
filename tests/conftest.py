"""Ortak fixture'lar. Testler ağa, Ollama'ya ya da API anahtarına ihtiyaç duymaz.

Bu testler büyük ölçüde KARAKTERİZASYON testidir: bugünkü davranışı sabitler. Bir sonraki adımlarda
bilerek değişecek davranışlar (Türkçe metrik anahtarları, kütüphaneden print vb.) `# DEĞİŞECEK` ile işaretlidir.
"""
from __future__ import annotations

import shutil

import pytest

from zincir import new_session, ollama_server
from zincir.testing import FakeProvider, use_fake_provider


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Oturum kayıtları ve RAG dosyaları (config.DATA_DIR = "data", göreli) test klasörüne düşsün."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZINCIR_LANG", "tr")  # testlerin çoğu Türkçe mesajlara bakar; İngilizce: test_i18n.py
    yield tmp_path


@pytest.fixture(autouse=True)
def _no_real_ollama(tmp_path, monkeypatch):
    """Bilgisayarda kurulu gerçek Ollama testte başlatılmaz; yalnızca testin tmp_path/bin'e koyduğu sahte program bulunur."""
    monkeypatch.setattr(ollama_server, "_find_program", lambda: shutil.which("ollama", path=str(tmp_path / "bin")))


@pytest.fixture
def fake():
    with use_fake_provider(FakeProvider()) as provider:
        yield provider


@pytest.fixture
def make_session(fake):
    """make_session(*replies, **new_session_args) -> oturum. Cevaplar fake sağlayıcının kuyruğuna eklenir."""

    def factory(*replies, **kwargs):
        fake._queue.extend(replies)
        kwargs.setdefault("provider", "fake")
        kwargs.setdefault("model", "fake-model")
        return new_session(**kwargs)

    return factory
