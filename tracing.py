"""İzleme kancaları: turun adımları (span) burada bildirilir, iki bağımsız hedefe gider.

1. Yerel JSONL dosyası (trace_log.py): make_config(trace={"file": "traces.jsonl"}). Paket gerekmez.
2. OpenTelemetry: opentelemetry-api kuruluysa (pip install zincir[otel]) span üretilir; uygulama bir TracerProvider
   kurmadıysa no-op'tur.

Span'ler (GenAI semantik kurallarına göre, https://opentelemetry.io/docs/specs/semconv/gen-ai/):
    zincir.turn                bir tur (send/asend/...): zincir.turn.* öznitelikleri
      zincir.retrieve          RAG araması
      chat {model}             her model çağrısı (CLIENT): gen_ai.* öznitelikleri, zincir.phase
      execute_tool {ad}        araç çağrısı
      zincir.code.execute      model kodunun çalıştırılması

İçerik (prompt/cevap, araç verisi) varsayılan olarak KAYDEDİLMEZ. Açmak için: dosyada trace={"content": True},
OpenTelemetry'de OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true. ZINCIR_TRACING=0 yalnızca OpenTelemetry'yi kapatır.
"""
from __future__ import annotations

import contextlib
import json
import os
from typing import Any, Iterator, Mapping

from . import trace_log

_INSTRUMENTATION = "zincir"
_tracer: Any = None
_resolved = False


class _NoopSpan:
    def set_attributes(self, attributes: Mapping[str, Any]) -> None: ...


NOOP_SPAN = _NoopSpan()


def _enabled() -> bool:
    return os.environ.get("ZINCIR_TRACING", "1").strip().lower() not in ("0", "false", "no", "off")


def get_tracer() -> Any:
    """opentelemetry tracer'ı (kurulu ve açıksa), yoksa None. Sonuç önbelleğe alınır; set_tracer ile değiştirilebilir."""
    global _tracer, _resolved
    if not _resolved:
        _resolved = True
        if _enabled():
            try:
                from opentelemetry import trace

                from . import __version__ as version
            except ImportError:
                _tracer = None
            else:
                _tracer = trace.get_tracer(_INSTRUMENTATION, version)
    return _tracer


def set_tracer(tracer: Any) -> None:
    """Belirli bir tracer kullan (testler ya da özel TracerProvider için). None -> izleme kapalı."""
    global _tracer, _resolved
    _tracer, _resolved = tracer, True


def reset_tracer() -> None:
    """Bir sonraki kullanımda tracer'ı yeniden çöz (opentelemetry global provider'ından)."""
    global _tracer, _resolved
    _tracer, _resolved = None, False


def _otel_content() -> bool:
    return os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "").strip().lower() in ("1", "true", "yes")


def capture_content() -> bool:
    """Hedeflerden en az biri içerik istiyor mu (metni boşuna hazırlamamak için)."""
    trace = trace_log.current()
    return bool(trace and trace.content) or (_otel_content() and get_tracer() is not None)


def _clean(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """OTel yalnızca str/bool/int/float (ve bunların dizileri) kabul eder; None atılır, diğerleri str'e çevrilir."""
    out: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            out[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, (str, bool, int, float)) for v in value):
            out[key] = list(value)
        else:
            out[key] = str(value)
    return out


# Prompt/cevap ve araç verisi: her hedef kendi iznine bakar (dosya: cfg.trace.content, OpenTelemetry: ortam değişkeni)
_CONTENT_KEYS = frozenset({"gen_ai.input.messages", "gen_ai.output.messages",
                           "gen_ai.tool.call.arguments", "gen_ai.tool.call.result"})


class _Span:
    """Açık adımın hedefleri: OpenTelemetry span'i ve/veya yerel izleme dosyasındaki kayıt."""

    def __init__(self, otel: Any, record: dict | None, content: bool):
        self.otel, self.record, self.content = otel, record, content

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        if self.otel is not None:
            self.otel.set_attributes(_for_otel(attributes))
        if self.record is not None:
            trace_log.put(self.record, _visible(attributes, self.content))


def _visible(attributes: Mapping[str, Any] | None, content: bool) -> dict[str, Any]:
    return {key: value for key, value in (attributes or {}).items() if content or key not in _CONTENT_KEYS}


def _for_otel(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    return _clean(_visible(attributes, _otel_content()))


@contextlib.contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None, kind: str = "internal") -> Iterator[Any]:
    """Bir adım; hiçbir hedef açık değilse no-op. İstisnalar kaydedilip yeniden fırlatılır."""
    tracer, trace = get_tracer(), trace_log.current()
    if tracer is None and trace is None:
        yield NOOP_SPAN
        return
    with contextlib.ExitStack() as stack:
        otel = record = None
        if tracer is not None:
            from opentelemetry.trace import SpanKind

            span_kind = {"client": SpanKind.CLIENT, "internal": SpanKind.INTERNAL}.get(kind, SpanKind.INTERNAL)
            otel = stack.enter_context(tracer.start_as_current_span(name, kind=span_kind, attributes=_for_otel(attributes)))
        content = trace is not None and trace.content
        if trace is not None:
            record = stack.enter_context(trace_log.step(trace, name, _visible(attributes, content)))
        yield _Span(otel, record, content)


def set_attributes(target: Any, attributes: Mapping[str, Any]) -> None:
    target.set_attributes(attributes)


def messages_attribute(messages: Any) -> str:
    """gen_ai.input.messages / output.messages için JSON (yalnızca capture_content() açıkken çağırın)."""
    out = []
    for message in messages:
        parts = []
        for part in getattr(message, "parts", []):
            kind = getattr(part, "type", "text")
            parts.append({"type": kind, "content": getattr(part, "text", None)} if kind == "text" else {"type": kind})
        out.append({"role": getattr(message, "role", "user"), "parts": parts})
    return json.dumps(out, ensure_ascii=False)


def mark_error(target: Any, error_type: str, description: str = "") -> None:
    """Adımı hata olarak işaretle (istisna fırlatılmadan biten başarısız turlar için)."""
    if target is NOOP_SPAN:
        return
    if target.record is not None:
        target.record.update(error_kind=error_type, error=description[:200])
    if target.otel is not None:
        from opentelemetry.trace import Status, StatusCode

        target.otel.set_attribute("error.type", error_type)
        target.otel.set_status(Status(StatusCode.ERROR, description[:200]))


__all__ = ["span", "get_tracer", "set_tracer", "reset_tracer", "capture_content", "set_attributes",
           "messages_attribute", "mark_error", "NOOP_SPAN"]
