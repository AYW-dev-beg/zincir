"""Sağlayıcı akışını tüketme: parçalar olay olarak iletilir, ekrana bir şey basılmaz.

İptal (ctx.cancel) parça beklenirken de denetlenir; akış yarıda koparsa o ana kadar gelen metin korunur.
on_content/on_thinking yalnızca "answer" ve "recovery" akışlarında çağrılır (kod düzeltmesi, şema onarımı hariç).
"""
from __future__ import annotations

import contextvars
import dataclasses
import queue
import threading
from typing import Any, Callable, Iterator

from . import tracing
from .context import CURRENT_ABORT, CallContext, RequestAbort
from .events import StreamEnd, TextDelta, ThinkingDelta
from .i18n import t
from .messages import Message


_POLL_SEC = 0.05  # parça beklerken iptal bu aralıkla denetlenir
_CANCELLED = object()
_END = object()


class _CancellableStream:
    """Akışı ayrı bir thread'de okur; böylece sağlayıcı ilk parçayı hazırlarken (model yükleme, uzun istem) iptal beklemez.

    Parçalar istendikçe tek tek okunur, önden okuma yoktur. İptalde süren isteğin bağlantısı hemen kapatılır (RequestAbort).
    Bağlantı kancası olmayan (register_provider ile eklenen) sağlayıcıda akış, süren okuma bitince kapanır.
    """

    def __init__(self, events: Iterator[Any], cancelled: Callable[[], bool]):
        self._events, self._cancelled = events, cancelled
        self._requests: queue.SimpleQueue = queue.SimpleQueue()  # True: sıradaki parça, False: kapat
        self._results: queue.SimpleQueue = queue.SimpleQueue()  # (parça | _END, hata)
        self._waiting = False
        self._abort = RequestAbort()
        context = contextvars.copy_context()  # dil ve izleme bağlamı
        context.run(CURRENT_ABORT.set, self._abort)
        threading.Thread(target=context.run, args=(self._work,), name="zincir-stream", daemon=True).start()

    def _work(self) -> None:
        while self._requests.get():
            try:
                self._results.put((next(self._events, _END), None))
            except BaseException as err:
                self._results.put((_END, err))
        _close(self._events)

    def next(self) -> Any:
        """Sıradaki parça, akış bittiyse _END, beklerken iptal edildiyse _CANCELLED."""
        self._requests.put(True)
        self._waiting = True
        while True:
            try:
                event, error = self._results.get(timeout=_POLL_SEC)
            except queue.Empty:
                if self._cancelled():
                    return _CANCELLED
                continue
            self._waiting = False
            if error is not None:
                raise error
            return event

    def close(self) -> None:
        if self._waiting:
            self._abort.abort()
        self._requests.put(False)


class StreamCancelled(Exception):
    """Ekrana gitmeyen akış (özet) okunurken tur iptal edildi. requested: istek gönderilmişti."""

    def __init__(self, requested: bool):
        super().__init__()
        self.requested = requested


def read_quietly(stream_response, ctx: CallContext) -> Iterator[Any]:
    """Akışı olay göndermeden okur. İptal parça beklenirken de etkilidir: bağlantı kapatılır, StreamCancelled yükselir."""
    events = iter(stream_response)
    if ctx.cancel is None:
        yield from events
        return
    reader, requested = _CancellableStream(events, ctx.cancelled), False
    try:
        while True:
            if ctx.cancelled():
                raise StreamCancelled(requested)
            requested = True
            event = reader.next()
            if event is _CANCELLED:
                raise StreamCancelled(requested)
            if event is _END:
                return
            yield event
    finally:
        reader.close()


def estimate_output(usage, chars: int):
    """Yarıda kalan akışın kullanımı: girdi sağlayıcının sayısı, çıktı gelen metinden tahmin (4 karakter = 1 token)."""
    return dataclasses.replace(usage, generation_tokens=max(usage.generation_tokens, chars // 4))


def _close(events: Any) -> None:
    """Sağlayıcı bağlantısını bırakır."""
    close = getattr(events, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def consume_stream(stream_response, ctx: CallContext, phase: str = "answer", messages=None, *,
                   emit: Callable[[str, str], None], mark_interrupted: bool = False, parts: list | None = None, paid: bool = False):
    """Akışı tüketir: (metin, usage, kesildi_mi) + OpenTelemetry "chat {model}" span'i (GenAI semantik kuralları).
    paid: model ücretsiz değil; istek gittikten sonra iptal edilirse tutarın bilinmediği ya da tahmin olduğu uyarısı verilir.
    parts: verilirse, model araç çağırdığında asistan mesajının tam parçaları buna eklenir."""
    attributes = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": ctx.provider_name,
        "gen_ai.request.model": ctx.model,
        "zincir.phase": phase,
    }
    if messages is not None and tracing.capture_content():
        attributes["gen_ai.input.messages"] = tracing.messages_attribute(messages)
    with tracing.span(f"chat {ctx.model}", attributes, kind="client") as current:
        text, usage, cut = _consume(stream_response, ctx, phase, emit, mark_interrupted, parts, paid)
        details: dict = {"zincir.interrupted": cut}
        if usage is not None:
            details["gen_ai.usage.input_tokens"] = usage.prompt_tokens
            details["gen_ai.usage.output_tokens"] = usage.generation_tokens
        if tracing.capture_content():
            details["gen_ai.output.messages"] = tracing.messages_attribute([Message.of("assistant", text)])
        tracing.set_attributes(current, details)
        return text, usage, cut


def _consume(stream_response, ctx: CallContext, phase: str, emit: Callable[[str, str], None],
             mark_interrupted: bool, parts: list | None = None, paid: bool = False):
    """Akışı tüketir: (metin, usage, kesildi_mi). Ekrana bir şey basmaz; parçaları olay olarak ctx'e iletir.

    on_content/on_thinking yalnızca "answer" ve "recovery" akışlarında çağrılır (kod düzeltmesi hariç).
    İptal (ctx.cancel) parça beklenirken de denetlenir; o ana kadar gelen metin korunur.
    """
    full_response = ""
    had_thinking = False
    usage = None  # providers.Usage (akışın son parçasından; yarıda kalırsa partial)
    received = 0  # gelen metin ve düşünme, karakter
    interrupted: Exception | None = None
    cancelled = truncated = requested = False
    forward = phase in ("answer", "recovery")
    events = iter(stream_response)
    reader = _CancellableStream(events, ctx.cancelled) if ctx.cancel is not None else None
    try:
        while True:
            if ctx.cancelled():
                cancelled = True
                break
            requested = True
            try:
                event = next(events, _END) if reader is None else reader.next()
            except Exception as err:
                if not full_response.strip():
                    raise
                interrupted = err  # akış yarıda kesildi: o ana kadarki cevabı koru
                break
            if event is _END:
                break
            if event is _CANCELLED:
                cancelled = True
                break
            truncated = truncated or event.truncated
            if event.usage is not None:
                usage = event.usage
            if event.parts and parts is not None:
                parts.extend(event.parts)
            received += len(event.thinking) + len(event.content)
            if event.thinking:
                if forward and not had_thinking:
                    ctx.status("thinking")
                had_thinking = True
                ctx.send(ThinkingDelta(event.thinking, phase))
                if forward and ctx.on_thinking is not None:
                    ctx.on_thinking(event.thinking)
                continue
            if event.content:
                if forward and not full_response:
                    ctx.status("answering")
                ctx.send(TextDelta(event.content, phase))
                if forward and ctx.on_content is not None:
                    ctx.on_content(event.content)
                full_response += event.content
    finally:
        if reader is not None:
            reader.close()
        elif interrupted is not None:
            _close(events)

    if usage is not None and usage.partial:
        usage = estimate_output(usage, received)
    cut = interrupted is not None or cancelled
    ctx.send(StreamEnd(phase, full_response, interrupted=cut, cancelled=cancelled))

    if had_thinking and not full_response.strip() and not cancelled and not parts:
        emit("warn", t("stream.thinking_without_answer"))
    if cancelled and requested and paid and (usage is None or usage.partial):
        emit("warn", t("stream.cancelled_cost" if usage is None else "stream.cancelled_cost_estimated"))
    if truncated:
        emit("warn", t("stream.truncated", phase=phase))
    if interrupted is not None:
        kind = getattr(interrupted, "kind", type(interrupted).__name__)
        emit("warn", t("stream.interrupted", kind=kind, error=interrupted))
    if cut and full_response.strip() and mark_interrupted:
        full_response = full_response.rstrip() + "\n\n" + t("stream.interrupted_marker")
    return full_response, usage, cut


__all__ = ["consume_stream"]
