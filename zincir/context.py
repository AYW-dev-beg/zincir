"""Tek turun bağlamı (CallContext): hedef sağlayıcı/model, çağrı ayarları, geri çağırmalar, iptal ve güven.

Çekirdek modül: proje içinden yalnızca events ve i18n'i import eder; engine, streaming ve code_runner paylaşır.
"""
from __future__ import annotations

import contextlib
import socket
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from .events import Event, EventHandler, State, Status
from .i18n import t


def make_status(state: State, detail: str = "") -> Status:
    """Durum olayı; metni etkin dilde i18n_messages'taki "status.<state>" anahtarından gelir."""
    return Status(state, t(f"status.{state}", detail=detail), detail)


@dataclass(frozen=True)
class CallContext:
    """Tek turun hedefi ve ayarları. Motorun kalıcı alanları (provider, model_name...) tur sırasında DEĞİŞMEZ;
    tura özgü her şey bu nesneyle taşınır. Böylece iç içe çağrılar birbirinin ayarını ezemez."""
    provider: Any  # providers.Provider
    provider_name: str
    model: str
    overrides: dict = field(default_factory=dict)  # ask(options=...) -> GenerationOptions override'ları
    stream: bool = True  # terminale bas (TerminalRenderer olay işleyicilerine eklenir)
    on_content: Callable[[str], None] | None = None
    on_thinking: Callable[[str], None] | None = None
    on_event: EventHandler | None = None
    cancel: threading.Event | None = None
    trusted_input: bool = True  # turun girdisi ve bağlamı güvenilir mi
    untrusted_sources: list = field(default_factory=list)  # tur sırasında çalışan untrusted_output araçları
    code_runs: list = field(default_factory=list)  # tur sırasında doldurulur (CodeRun)
    tool_runs: list = field(default_factory=list)  # tur sırasında doldurulur (tool_runner.ToolRun)
    calls: list = field(default_factory=list)  # turdaki her model çağrısı (metrics.ModelCall): token ve maliyet buradan

    @property
    def trusted(self) -> bool:
        """Tur şu ana kadar yalnızca güvenilir içerikten mi oluşuyor (bkz. SECURITY.md, cfg.code.executor="auto")."""
        return self.trusted_input and not self.untrusted_sources

    def cancelled(self) -> bool:
        return self.cancel is not None and self.cancel.is_set()

    def send(self, event: Event) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def status(self, state: State, detail: str = "") -> None:
        if self.on_event is not None:
            self.on_event(make_status(state, detail))


class RequestAborted(BaseException):
    """İptal edilen isteğin thread'inden çıkar. BaseException: SDK'lar bunu bağlantı hatası sanıp isteği yeniden göndermesin."""


class RequestAbort:
    """Süren sağlayıcı isteğini başka bir thread'den keser: o an okunan/yazılan soketi kapatır, sonraki her denemeyi durdurur.

    Soket yalnızca okuma/yazma sürerken tutulur; havuza dönüp başka bir isteğe geçmiş bağlantı kapatılmaz.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._socket: Any = None
        self._aborted = False

    def check(self) -> None:
        if self._aborted:
            raise RequestAborted

    @contextlib.contextmanager
    def using(self, sock: Any) -> Iterator[None]:
        with self._lock:
            self.check()
            self._socket = sock
        try:
            yield
        finally:
            with self._lock:
                self._socket = None

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            if isinstance(self._socket, socket.socket):
                try:
                    socket.socket.shutdown(self._socket, socket.SHUT_RDWR)  # SSLSocket.shutdown süren okumanın durumunu bozar
                except OSError:
                    pass  # bağlantı zaten kapanmış


# Akışı okuyan thread'in isteği (streaming.py kurar, providers.py'deki bağlantı kancası okur).
CURRENT_ABORT: ContextVar[RequestAbort | None] = ContextVar("current_abort", default=None)


def taint(ctx: CallContext) -> dict:
    """Güvenilmeyen turun hafızaya yazılan mesajlarına eklenen işaret (meta)."""
    return {} if ctx.trusted else {"untrusted": True}


__all__ = ["CallContext", "make_status", "taint", "RequestAbort", "RequestAborted", "CURRENT_ABORT"]
