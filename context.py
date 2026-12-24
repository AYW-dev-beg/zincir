"""Tek turun bağlamı (CallContext): hedef sağlayıcı/model, çağrı ayarları, geri çağırmalar, iptal ve güven.

Çekirdek modül: proje içinden yalnızca events'i import eder; engine, streaming ve code_runner paylaşır.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from .events import Event, EventHandler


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
    trusted: bool = True  # tur yalnızca güvenilir girdiden mi oluşuyor (bkz. SECURITY.md, cfg.code.executor="auto")
    code_runs: list = field(default_factory=list)  # tur sırasında doldurulur (CodeRun)
    tool_runs: list = field(default_factory=list)  # tur sırasında doldurulur (tools.ToolRun)
    usages: list = field(default_factory=list)  # her model çağrısının Usage'ı (sonuncusu = güncel bağlam büyüklüğü)

    def cancelled(self) -> bool:
        return self.cancel is not None and self.cancel.is_set()

    def send(self, event: Event) -> None:
        if self.on_event is not None:
            self.on_event(event)



def taint(ctx: CallContext) -> dict:
    """Güvenilmeyen turun hafızaya yazılan mesajlarına eklenen işaret (meta)."""
    return {} if ctx.trusted else {"untrusted": True}


__all__ = ["CallContext", "taint"]
