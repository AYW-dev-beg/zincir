"""Terminal çıktısı: kütüphanede print/input yalnızca bu modülde (ve CLI döngüsünde, cli.run_chat_loop) bulunur.

Yaprak modül: yalnızca çekirdek (events) import eder. Kütüphane yolu (api.send/send_all/send_stream) bu modülü
yalnızca stream_output=True ya da print_reporter gibi açıkça istenen durumlarda kullanır.
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
import traceback
from typing import Any, TextIO

from .i18n import t
from .events import Event, Status, StreamEnd, TextDelta, ThinkingDelta


class _StatusLine:
    """Geçici durum yazısı: "[Model bekleniyor...]". Sonraki çıktıdan önce silinir. Yalnızca gerçek terminalde
    gösterilir; dosyaya ya da boruya yönlendirilen çıktıya hiç yazılmaz.

    Silme geri alma (\\b) ile yapılır: satırın başındaki "model: " öneki korunur. Bir üst satıra dönülemediği için
    metin ekranın yarısına kısaltılır (önekle birlikte taşmasın)."""

    def __init__(self) -> None:
        self._out: TextIO | None = None
        self._length = 0
        self._lock = threading.RLock()  # paralel turlar (batch) birbirinin yazısını yarım silmesin

    def show(self, text: str, out: TextIO | None = None) -> None:
        with self._lock:
            self.clear()
            stream = out or sys.stdout
            if not text or not (getattr(stream, "isatty", None) and stream.isatty()):
                return
            room = max(shutil.get_terminal_size().columns // 2 - 2, 10)
            text = f"[{text if len(text) <= room else text[:room - 1] + '…'}]"
            stream.write(text)
            stream.flush()
            self._out, self._length = stream, len(text)

    def clear(self) -> None:
        with self._lock:
            if self._out is None:
                return
            stream, n = self._out, self._length
            self._out, self._length = None, 0
            stream.write("\b" * n + " " * n + "\b" * n)
            stream.flush()


_status_line = _StatusLine()  # terminal tektir: bu modüldeki her çıktı önce bunu siler
show_status = _status_line.show
clear_status = _status_line.clear


def show_only_status(event: Event) -> None:
    """new_session(status=True): cevabı basmadan yalnızca durum yazısını gösterir."""
    if isinstance(event, Status):
        show_status(event.text)
    elif not isinstance(event, (TextDelta, ThinkingDelta, StreamEnd)):
        clear_status()  # araç/kod önerisi: onay işlevi terminalde soru sorabilir


def print_reporter(level: str, message: str) -> None:
    """CLI varsayılanı: durum/uyarı mesajlarını terminale basar."""
    clear_status()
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
        if isinstance(event, Status):
            if event.state != "answering" and not (event.state == "thinking" and self.show_thinking):
                show_status(event.text, self.out)
            return
        if not isinstance(event, ThinkingDelta) or self.show_thinking:
            clear_status()  # gösterilmeyen düşünme parçaları "[Düşünüyor...]" yazısını silmesin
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
    clear_status()
    print(t("console.code_header", attempt=attempt, code=code))
    try:
        return input(t("console.code_prompt")).strip().lower() in ("e", "evet", "y", "yes")
    except EOFError:
        return False


def terminal_tool_approver() -> Any:
    """approve= için terminal onayı: çağrıyı gösterip sorar. "Hep" denen araç bu oturumda bir daha sorulmaz.
    Girdi yoksa (EOF) çalıştırmaz."""
    always: set[str] = set()

    def approve(call: Any) -> bool:
        if call.name in always:
            return True
        clear_status()
        print(t("console.tool_header", name=call.name,
                arguments=json.dumps(dict(call.arguments), ensure_ascii=False, default=str)))
        try:
            answer = input(t("console.tool_prompt")).strip().lower()
        except EOFError:
            return False
        if answer in ("t", "a", "hep", "always"):
            always.add(call.name)
            return True
        return answer in ("e", "evet", "y", "yes")

    return approve


def print_result_issues(result: Any) -> None:
    """TurnResult'taki hatayı terminale basar (CLI). Uyarılar tur sırasında reporter'a zaten gitti."""
    clear_status()
    if result.error_kind == "config":
        print(f"{t('console.error')}{result.error}")
    elif result.error_kind not in (None, "empty", "cancelled"):
        print(t("console.model_error", provider=result.provider, model=result.model, error=result.error))
        if result.error_kind == "unexpected" and result.exception is not None:
            traceback.print_exception(result.exception)
