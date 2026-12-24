"""Terminal çıktısı: kütüphanede print/input yalnızca bu modülde (ve CLI döngüsünde, cli.run_chat_loop) bulunur.

Yaprak modül: yalnızca çekirdek (events) import eder. Kütüphane yolu (api.send/send_all/send_stream) bu modülü
yalnızca stream_output=True ya da print_reporter gibi açıkça istenen durumlarda kullanır.
"""
from __future__ import annotations

import sys
import traceback
from typing import Any, TextIO

from .i18n import t
from .events import Event, StreamEnd, TextDelta, ThinkingDelta



def print_reporter(level: str, message: str) -> None:
    """CLI varsayılanı: durum/uyarı mesajlarını terminale basar."""
    prefix = t(f"console.{level}") if level in ("warn", "error", "log") else ""
    print(f"{prefix}{message}", flush=True)


class TerminalRenderer:
    """Olay akışını terminale basar (eski stream_output=True davranışı).

    show_thinking: düşünme metni de basılsın mı (cfg.thinking.show).
    """

    def __init__(self, show_thinking: bool = False, out: TextIO | None = None):
        self.show_thinking = show_thinking
        self.out = out
        self._in_thinking = False
        self._last = "\n"

    def _write(self, text: str) -> None:
        if not text:
            return
        stream = self.out or sys.stdout
        stream.write(text)
        stream.flush()
        self._last = text[-1]

    def __call__(self, event: Event) -> None:
        if isinstance(event, ThinkingDelta):
            if self.show_thinking:
                if not self._in_thinking:
                    self._write(t("console.thinking_start"))
                    self._in_thinking = True
                self._write(event.text)
        elif isinstance(event, TextDelta):
            if self._in_thinking:
                self._write(t("console.thinking_end"))
                self._in_thinking = False
            self._write(event.text)
        elif isinstance(event, StreamEnd):
            self._in_thinking = False
            if self._last != "\n":
                self._write("\n")  # sonraki uyarı/rapor satırı akışa yapışmasın


def terminal_approver(code: str, attempt: int) -> bool:
    """code_policy="ask" için terminal onayı. Girdi yoksa (EOF) çalıştırmaz."""
    print(t("console.code_header", attempt=attempt, code=code))
    try:
        return input(t("console.code_prompt")).strip().lower() in ("e", "evet", "y", "yes")
    except EOFError:
        return False


def print_result_issues(result: Any) -> None:
    """TurnResult'taki hatayı terminale basar (CLI). Uyarılar tur sırasında reporter'a zaten gitti."""
    if result.error_kind == "config":
        print(f"{t('console.error')}{result.error}")
    elif result.error_kind not in (None, "empty", "cancelled"):
        print(t("console.model_error", provider=result.provider, model=result.model, error=result.error))
        if result.error_kind == "unexpected" and result.exception is not None:
            traceback.print_exception(result.exception)

