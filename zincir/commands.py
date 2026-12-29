# Yaprak modül: proje içinden import yok; sağlayıcı/fiyat bilgisi session.assistant üzerinden gelir.

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable

from .i18n import t

if TYPE_CHECKING:
    from .session import ChatSession

CommandHandler = Callable[["ChatSession", list[str]], str]


class _UsageError(ValueError):
    """Komut yanlış/eksik kullanıldı; mesaj kullanıcıya geri bildirim olarak döner."""


def _interactive(session: ChatSession) -> bool:
    """Kütüphane oturumlarında (interactive=False) eksik argüman için input() açılmaz."""
    return bool(getattr(session, "interactive", True))


def ask_option(args: list[str], prompt: str, valid_options: set[str], interactive: bool = True) -> str | None:
    if not args and not interactive:
        raise _UsageError(t("cmd.no_option", expected=", ".join(sorted(valid_options))))
    try:
        raw_choice = args[0] if args else input(prompt)
    except EOFError:
        return None

    choice = raw_choice.strip().lower()
    if choice in valid_options:
        return choice
    raise _UsageError(t("cmd.bad_option", choice=choice, expected=", ".join(sorted(valid_options))))


def handle_model_command(session: ChatSession, args: list[str]) -> str:
    if args:
        raw_name = " ".join(args).strip()
    elif not _interactive(session):
        raw_name = ""
    else:
        try:
            raw_name = input(t("cmd.model_prompt")).strip()
        except EOFError:
            raw_name = ""

    if not raw_name:
        return t("cmd.model_unchanged", model=session.cfg.model)

    session.set_model(raw_name)
    return t("cmd.model_active", model=session.cfg.model)


def handle_provider_command(session: ChatSession, args: list[str]) -> str:
    """/provider <ad> [model]  — model verilmezse config'teki varsayılan model atanır."""
    if not args:
        return (
            t("cmd.provider_usage", provider=session.cfg.provider.name, model=session.cfg.model,
              available=", ".join(session.assistant.available_providers()))
        )

    name = args[0].lower()
    model = " ".join(args[1:]).strip() or None
    try:
        active_model = session.set_provider(name, model)
    except Exception as err:
        raise _UsageError(t("cmd.provider_failed", error=err)) from err
    return t("cmd.provider_active", provider=session.cfg.provider.name, model=active_model)


# komut seçeneği -> (Config alan yolu, değer)
_THINK_OPTIONS = {
    "mode_on": ("thinking.enabled", True),
    "mode_off": ("thinking.enabled", False),
    "stream_on": ("thinking.show", True),
    "stream_off": ("thinking.show", False),
    "effort_low": ("thinking.effort", "low"),
    "effort_medium": ("thinking.effort", "medium"),
    "effort_high": ("thinking.effort", "high"),
    "effort_default": ("thinking.effort", None),  # sağlayıcının varsayılanı
}

_REC_OPTIONS = {
    "disk_on": ("record", True),
    "disk_off": ("record", False),
    "stream_on": ("debug", True),
    "stream_off": ("debug", False),
}


def _apply_option(session: ChatSession, options: dict, sub: str) -> None:
    """Komut ayarını oturumun cfg'sine yazar (kaynak: session); motor aynı nesneyi okur."""
    path, value = options[sub]
    session.cfg.set(path, value)


def _effort_label(value) -> str:
    return t("cmd.default") if value in (None, "", "default") else str(value)


def looks_like_command(text: str) -> bool:
    """'/model', '/think mode_on' komuttur; '/etc/hosts nedir?' gibi yol içeren sorular değildir."""
    first = (text or "").strip().split(maxsplit=1)[0] if (text or "").strip() else ""
    return bool(re.fullmatch(r"/[A-Za-z_]+", first))


def handle_think_command(session: ChatSession, args: list[str]) -> str:
    sub = ask_option(args, "Mode/Stream?\n  ", set(_THINK_OPTIONS), _interactive(session))
    if sub is None:
        return t("cmd.think_unchanged")

    _apply_option(session, _THINK_OPTIONS, sub)
    th = session.cfg.thinking
    return f"Think -> mode={th.enabled}, stream={th.show}, effort={_effort_label(th.effort)}"


def handle_rec_command(session: ChatSession, args: list[str]) -> str:
    sub = ask_option(args, "Disk/Stream\n  ", set(_REC_OPTIONS), _interactive(session))
    if sub is None:
        return t("cmd.rec_unchanged")

    _apply_option(session, _REC_OPTIONS, sub)
    return f"Rec -> disk={session.cfg.record}, stream={session.cfg.debug}"


def _key_status(session: ChatSession) -> str:
    provider = session.cfg.provider.name.lower()
    if not session.assistant.provider_needs_key(provider):
        return t("cmd.key_not_needed")
    return t("cmd.key_present") if session.assistant.provider_has_key(provider) else t("cmd.key_missing")


_CONFIG_VIEW = (
    "provider.name", "model", "thinking.enabled", "thinking.show", "thinking.effort", "record", "debug", "stream", "local_only",
    "log", "language", "memory.summarize_at", "memory.max_messages", "rag.k", "rag.embedder", "rag.min_vector", "rag.min_rrf",
    "code.policy", "code.executor", "paths.data_dir", "provider.api_keys",
)


def handle_config_command(session: ChatSession, args: list[str]) -> str:
    """/config [alan ...] — etkin değerleri ve kaynaklarını (default/env/config/session) gösterir; anahtarlar
    maskelenir. Alanlar nokta ile yazılır: /config rag.k code.timeout"""
    try:
        rows = session.cfg.snapshot(args or _CONFIG_VIEW)
    except KeyError as err:
        raise _UsageError(err.args[0] if err.args else str(err)) from err
    return "\n".join(f"{name} = {value}  [{source}]" for name, value, source in rows)


def handle_status_command(session: ChatSession, _args: list[str]) -> str:
    cfg = session.cfg
    th = session.thresholds
    return (
        f"Provider={cfg.provider.name} ({t('cmd.key')}: {_key_status(session)}) | "
        f"Model={cfg.model} ({t('cmd.previous')}={session.previous_model}) | "
        f"{t('cmd.price')}=({session.assistant.price_label(cfg.provider.name.lower(), cfg.model)}) | "
        f"Think=(mode={cfg.thinking.enabled}, stream={cfg.thinking.show}) | "
        f"Rec=(disk={cfg.record}, stream={cfg.debug}) | "
        f"Stream={cfg.stream} | "
        f"RAG=(top_k={th.top_k}, min_vector={th.min_vector}, min_coverage={th.min_coverage}, min_rrf={th.min_rrf})"
    )


def handle_session_command(session: ChatSession, _args: list[str]) -> str:
    """/session — oturum kaydının kimliği, başlığı ve klasörü."""
    info = session.assistant.session_info()
    if not info.get("recording"):
        note = t("cmd.recording_off")
    elif not info.get("path"):
        note = t("cmd.recording_empty")
    else:
        note = t("cmd.folder", path=info["path"])
    return t("cmd.session", id=info.get("id") or "-", title=info.get("title") or "-", note=note)


def handle_title_command(session: ChatSession, args: list[str]) -> str:
    """/title <başlık> — oturum başlığını değiştirir (kayıt klasörü de yeniden adlandırılır)."""
    title = " ".join(args).strip()
    if not title:
        raise _UsageError(t("cmd.no_title"))
    session.assistant.set_session_title(title)
    return t("cmd.title", title=title)


COMMANDS: dict[str, CommandHandler] = {
    "/model": handle_model_command,
    "/provider": handle_provider_command,
    "/think": handle_think_command,
    "/rec": handle_rec_command,
    "/status": handle_status_command,
    "/config": handle_config_command,
    "/session": handle_session_command,
    "/title": handle_title_command,
}


def run_slash_command(session: ChatSession, stripped: str) -> tuple[bool, str] | None:
    """Komutu çalıştırır, hiçbir şey basmaz. Komut değilse None; değilse (başarılı_mı, geri_bildirim)."""
    if stripped.lower() == "/clear":
        session.assistant.clear_history()
        return True, t("cmd.cleared")
    if not looks_like_command(stripped):
        return None
    parts = stripped.split()
    cmd, args = parts[0].lower(), parts[1:]
    handler = COMMANDS.get(cmd)
    if handler is None:
        return False, t("cmd.unknown", cmd=cmd, available=", ".join(COMMANDS))
    try:
        return True, handler(session, args) or ""
    except _UsageError as err:
        return False, f"{cmd}: {err}"


def execute_slash_command(session: ChatSession, stripped: str) -> bool:
    """CLI: komutu çalıştırıp geri bildirimi basar. Komutsa True döndürür."""
    outcome = run_slash_command(session, stripped)
    if outcome is None:
        return False
    _ok, feedback = outcome
    if feedback:
        print(f"\n[{feedback}]" if stripped.lower() == "/clear" else f"[{feedback}]")
    return True
