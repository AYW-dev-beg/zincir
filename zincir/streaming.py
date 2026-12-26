"""Sağlayıcı akışını tüketme: parçalar olay olarak iletilir, ekrana bir şey basılmaz.

İptal (ctx.cancel) her parçadan önce denetlenir; akış yarıda koparsa o ana kadar gelen metin korunur.
on_content/on_thinking yalnızca "answer" ve "recovery" akışlarında çağrılır (kod düzeltmesi, şema onarımı hariç).
"""
from __future__ import annotations

from typing import Callable

from . import tracing
from .context import CallContext
from .events import StreamEnd, TextDelta, ThinkingDelta
from .i18n import t
from .messages import Message


def consume_stream(stream_response, ctx: CallContext, phase: str = "answer", messages=None, *,
                   emit: Callable[[str, str], None], mark_interrupted: bool = False, parts: list | None = None):
    """Akışı tüketir: (metin, usage, kesildi_mi) + OpenTelemetry "chat {model}" span'i (GenAI semantik kuralları).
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
        text, usage, cut = _consume(stream_response, ctx, phase, emit, mark_interrupted, parts)
        details: dict = {"zincir.interrupted": cut}
        if usage is not None:
            details["gen_ai.usage.input_tokens"] = usage.prompt_tokens
            details["gen_ai.usage.output_tokens"] = usage.generation_tokens
        if tracing.capture_content():
            details["gen_ai.output.messages"] = tracing.messages_attribute([Message.of("assistant", text)])
        tracing.set_attributes(current, details)
        return text, usage, cut


def _consume(stream_response, ctx: CallContext, phase: str, emit: Callable[[str, str], None],
             mark_interrupted: bool, parts: list | None = None):
    """Akışı tüketir: (metin, usage, kesildi_mi). Ekrana bir şey basmaz; parçaları olay olarak ctx'e iletir.

    on_content/on_thinking yalnızca "answer" ve "recovery" akışlarında çağrılır (kod düzeltmesi hariç).
    İptal (ctx.cancel) her parçadan önce denetlenir; o ana kadar gelen metin korunur.
    """
    full_response = ""
    had_thinking = False
    usage = None  # providers.Usage (akışın son parçasından)
    interrupted: Exception | None = None
    cancelled = False
    forward = phase in ("answer", "recovery")
    events = iter(stream_response)
    try:
        while True:
            if ctx.cancelled():
                cancelled = True
                break
            try:
                event = next(events)
            except StopIteration:
                break
            except Exception as err:
                if not full_response.strip():
                    raise
                interrupted = err  # akış yarıda kesildi: o ana kadarki cevabı koru
                break
            if event.usage is not None:
                usage = event.usage
            if event.parts and parts is not None:
                parts.extend(event.parts)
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
        if cancelled or interrupted is not None:
            close = getattr(events, "close", None)
            if callable(close):
                try:
                    close()  # sağlayıcı bağlantısını bırak
                except Exception:
                    pass

    cut = interrupted is not None or cancelled
    ctx.send(StreamEnd(phase, full_response, interrupted=cut, cancelled=cancelled))

    if had_thinking and not full_response.strip() and not cancelled and not parts:
        emit("warn", t("stream.thinking_without_answer"))
    if interrupted is not None:
        kind = getattr(interrupted, "kind", type(interrupted).__name__)
        emit("warn", t("stream.interrupted", kind=kind, error=interrupted))
    if cut and full_response.strip() and mark_interrupted:
        full_response = full_response.rstrip() + "\n\n" + t("stream.interrupted_marker")
    return full_response, usage, cut


__all__ = ["consume_stream"]
