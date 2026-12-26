"""Mesaj dili (çekirdek modül; proje içinden yalnızca i18n_messages import edilir; modele giden metinler prompts.py).

Dil seçimi (yüksekten düşüğe):
    new_session(language="tr") / cfg.language  >  ZINCIR_LANG  >  sistem dil ayarı  >  "en"

Sistem dil ayarı: LC_ALL, LC_MESSAGES, LANG, LANGUAGE ortam değişkenleri, yoksa locale.getlocale().
Konuma bakılmaz (konum dili güvenilir biçimde söylemez ve ağ/izin gerektirir).

Bir tur sürerken oturumun dili use_language ile kurulur; o tur içindeki tüm metinler (hata/uyarı mesajları ve
modele giden talimatlar) o dilde üretilir. Uygulamalar metne değil, çevrilmeyen kodlara bakmalıdır
(TurnResult.error_kind, CodeRun.blocked_by, Violation.rule...).

Yeni dil eklemek: register_messages("de", {"anahtar": "metin", ...}); eksik anahtarlar İngilizceye düşer.
"""
from __future__ import annotations

import contextlib
import locale
import os
from contextvars import ContextVar
from typing import Iterator, Mapping

from .i18n_messages import MESSAGES

DEFAULT_LANGUAGE = "en"
_current: ContextVar[str | None] = ContextVar("zincir_language", default=None)
_extra: dict[str, dict[str, str]] = {}


def supported_languages() -> list[str]:
    langs = {lang for entry in MESSAGES.values() for lang in entry} | set(_extra)
    return sorted(langs)


def normalize_language(value: str | None) -> str | None:
    """'tr_TR.UTF-8' / 'tr-TR' / 'Turkish_Türkiye' / 'TR' -> 'tr'. Tanınmazsa None."""
    if not value:
        return None
    text = str(value).strip()
    if text.upper() in ("C", "POSIX"):
        return None
    lowered = text.lower()
    names = {"turkish": "tr", "türkçe": "tr", "english": "en"}
    for name, code in names.items():
        if lowered.startswith(name):
            return code
    code = lowered.replace("-", "_").split(".")[0].split("_")[0].split(":")[0]
    return code if code.isalpha() and 2 <= len(code) <= 3 else None


def detect_language() -> str:
    """ZINCIR_LANG > sistem dil ayarı > "en" (yalnızca desteklenen diller)."""
    supported = set(supported_languages())
    for var in ("ZINCIR_LANG", "LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        code = normalize_language(os.environ.get(var))
        if code in supported:
            return code
    try:
        code = normalize_language(locale.getlocale()[0])
    except (ValueError, TypeError):
        code = None
    return code if code in supported else DEFAULT_LANGUAGE


def resolve_language(explicit: str | None = None) -> str:
    code = normalize_language(explicit)
    if code in supported_languages():
        return code  # type: ignore[return-value]
    return detect_language()


def current_language() -> str:
    return _current.get() or detect_language()


@contextlib.contextmanager
def use_language(language: str | None) -> Iterator[str]:
    """Bu blok (ve içinden çağrılan her şey, aynı thread/görev) için dil."""
    token = _current.set(resolve_language(language))
    try:
        yield _current.get()  # type: ignore[misc]
    finally:
        _current.reset(token)


def register_messages(language: str, messages: Mapping[str, str]) -> None:
    code = normalize_language(language) or language
    _extra.setdefault(code, {}).update(messages)


def template(key: str, lang: str | None = None) -> str:
    """Anahtarın doldurulmamış şablonu (yer tutucular {ad} olarak kalır)."""
    language = normalize_language(lang) if lang else current_language()
    text = _extra.get(language or "", {}).get(key)
    if text is None:
        entry = MESSAGES.get(key)
        if entry is None:
            return key
        text = entry.get(language or DEFAULT_LANGUAGE) or entry.get(DEFAULT_LANGUAGE) or next(iter(entry.values()))
    return text


def t(key: str, lang: str | None = None, **values) -> str:
    """Anahtarın seçili dildeki metni; {ad} yer tutucuları values ile doldurulur
    (şablonlarda düz süslü parantez {{ }} ile yazılır)."""
    return template(key, lang).format(**values)


__all__ = [
    "t", "template", "use_language", "current_language", "resolve_language", "detect_language", "normalize_language",
    "register_messages", "supported_languages",
]
