"""Tur olayları: kütüphane ekrana bir şey basmaz; olan biteni bu olaylarla bildirir.

Çekirdek modüldür: proje içinden hiçbir şey import etmez.

    for ev in send_stream(s, "Merhaba"):
        if isinstance(ev, TextDelta):
            ui.append(ev.text)
        elif isinstance(ev, TurnDone):
            result = ev.result

phase: olayın geldiği akış.
    "answer"   : asıl cevap
    "recovery" : boş cevap sonrası (düşünme kapalı) kurtarma denemesi
    "code_fix" : çalıştırılan kod hata verince modelden istenen düzeltme
    "repair"   : yapılandırılmış çıktı şemaya uymayınca modelden istenen düzeltme
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Union

Phase = Literal["answer", "recovery", "code_fix", "repair"]
State = Literal["retrieving", "waiting", "thinking", "answering", "tool", "running_code", "fixing", "summarizing"]


@dataclass(frozen=True)
class Status:
    """Şu an ne yapılıyor (kullanıcıya göstermek için). Yeni bir Status gelene ya da tur bitene kadar geçerlidir.

    state : sabit kod; kararı buna göre verin.
        "retrieving"   belgeler aranıyor (RAG)
        "waiting"      istek modele gitti, ilk parça bekleniyor (kuyruk, model yükleme, girdiyi işleme ayırt edilemez)
        "thinking"     model düşünüyor             "answering"    cevap yazılıyor
        "tool"         araç çalışıyor (detail: adı)  "running_code" model kodu çalışıyor
        "fixing"       modelden düzeltme isteniyor (kod ya da şema)
        "summarizing"  uzun konuşma özetleniyor (cevaptan sonra)
    text  : gösterilecek hazır metin, oturumun dilinde.
    """
    state: State
    text: str = ""
    detail: str = ""


@dataclass(frozen=True)
class TextDelta:
    """Cevap metninden bir parça."""
    text: str
    phase: Phase = "answer"


@dataclass(frozen=True)
class ThinkingDelta:
    """Düşünme metninden bir parça (sağlayıcı veriyorsa)."""
    text: str
    phase: Phase = "answer"


@dataclass(frozen=True)
class StreamEnd:
    """Bir akış (answer/recovery/code_fix) bitti. text: o akışın tam metni."""
    phase: Phase
    text: str
    interrupted: bool = False
    cancelled: bool = False


@dataclass(frozen=True)
class Notice:
    """Durum/uyarı bildirimi. level: "info" | "warn" | "error" | "log" | "report"."""
    level: str
    message: str


@dataclass(frozen=True)
class CodeProposed:
    """Model çalıştırılabilir kod üretti; denetim ve onay kararından ÖNCE gelir.
    capabilities: statik denetimin çıkardığı yetenekler ("file_read", "file_write", "network"); tam değildir."""
    code: str
    attempt: int
    capabilities: tuple = ()


@dataclass(frozen=True)
class CodeResult:
    """Kod denemesinin sonucu. run: engine.CodeRun (attempt, approved, success, output, files...)."""
    run: Any


@dataclass(frozen=True)
class ToolCalled:
    """Model bir aracı istedi; onay ve çalıştırmadan ÖNCE gelir."""
    name: str
    arguments: dict


@dataclass(frozen=True)
class ToolFinished:
    """Araç çağrısı bitti ya da engellendi. run: tool_runner.ToolRun (ok, output, blocked_by, value...)."""
    run: Any


@dataclass(frozen=True)
class TurnDone:
    """Tur bitti (başarılı ya da değil); her zaman son olaydır. result: TurnResult."""
    result: Any


Event = Union[Status, TextDelta, ThinkingDelta, StreamEnd, Notice, CodeProposed, CodeResult, ToolCalled, ToolFinished,
              TurnDone]
EventHandler = Callable[[Event], None]


def fan_out(*handlers: EventHandler | None) -> EventHandler | None:
    """Birden çok olay işleyiciyi tek işleyicide birleştirir (None olanlar atlanır)."""
    active = [h for h in handlers if h is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def handle(event: Event) -> None:
        for handler in active:
            handler(event)

    return handle


__all__ = [
    "Phase", "State", "Event", "EventHandler", "Status", "TextDelta", "ThinkingDelta", "StreamEnd", "Notice",
    "CodeProposed", "CodeResult", "ToolCalled", "ToolFinished", "TurnDone", "fan_out",
]
