"""Sağlayıcı katmanı.

Akış-öncelikli tipler (StreamEvent, Usage), Provider arayüzü ve adaptörler: Ollama, OpenAI uyumlu, Anthropic, Gemini.
Bulut sağlayıcı paketleri (anthropic, google-genai, openai) yalnızca kullanıldıkları
yerde import edilir; böylece yalnızca Ollama kullanan kurulumlar onlarsız çalışır.
"""
from __future__ import annotations

import base64
import itertools
import json
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

from . import ollama_server
from .context import CURRENT_ABORT
from .i18n import t
from .prompts import get_prompt
from .settings import FIELD_ALIASES, Config, GenerationOptions, ThinkingOptions
from .messages import (
    INVALID_ARGUMENTS, ImagePart, Message, TextPart, ThinkingPart, ToolCallPart, ToolResultPart, as_messages, part_as_text,
)

_NS_PER_SEC = 1_000_000_000.0
DEFAULT_TIMEOUT = 120.0
LIST_TIMEOUT = 10.0  # model listesi: sayfa uzun beklemesin


class ProviderError(RuntimeError):
    """Sağlayıcıdan gelen hatalar için kısa ve okunur mesajlı istisna.

    kind      : hata türü ("provider" = sınıflandırılmamış); alt sınıflar kendi türünü taşır
    retryable : aynı isteği bir süre sonra tekrar göndermek anlamlı mı
    status    : HTTP durum kodu (biliniyorsa)
    retry_after: sunucunun önerdiği bekleme süresi, saniye (Retry-After başlığı varsa)
    """
    kind = "provider"
    retryable = False

    def __init__(self, message: str = "", *, status: Optional[int] = None, retry_after: Optional[float] = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class ProviderTimeout(ProviderError):
    kind, retryable = "timeout", True


class ProviderConnectionError(ProviderError):
    kind, retryable = "connection", True


class ProviderRateLimit(ProviderError):
    """429: hız sınırı ya da kota. Kota bitmişse tekrar denemek işe yaramaz; retry_after varsa ona uyun."""
    kind, retryable = "rate_limit", True


class ProviderServerError(ProviderError):
    kind, retryable = "server", True


class ProviderAuthError(ProviderError):
    """401/403: anahtar geçersiz ya da erişim yok."""
    kind, retryable = "auth", False


class ProviderRequestError(ProviderError):
    """400/404/422: istek ya da model adı hatalı; aynı istek tekrar gönderilirse yine reddedilir."""
    kind, retryable = "request", False


class ProviderPackageMissing(ProviderError, ImportError):
    """Sağlayıcının Python paketi kurulu değil. ImportError da olduğu için oturum kuran kod (terminal, ui) kurulum
    hatası olarak yakalayabilir."""


class ProviderBlocked(ProviderError):
    """İçerik/güvenlik filtresi isteği reddetti."""
    kind, retryable = "blocked", False


PROVIDER_ERROR_KINDS = frozenset(
    cls.kind for cls in (
        ProviderError, ProviderTimeout, ProviderConnectionError, ProviderRateLimit,
        ProviderServerError, ProviderAuthError, ProviderRequestError, ProviderBlocked,
    )
)


def _retry_after(exc: Exception) -> Optional[float]:
    """SDK istisnasının HTTP yanıtındaki Retry-After başlığı (saniye); yoksa ya da tarih biçimindeyse None."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    raw = headers.get("retry-after") if headers is not None else None
    try:
        return max(float(raw), 0.0) if raw is not None else None
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class ProviderSettings:
    """Sağlayıcı oluşturulurken kullanılan bağlantı ayarları (engine config'ten doldurur)."""
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    timeout: Optional[float] = None
    auto_start: bool = False  # yalnızca Ollama: yerel sunucu kapalıysa başlat




def _guard_connection(event: str, info: Dict[str, Any]) -> None:
    """httpcore izleme kancası: açılan bağlantının okuma ve yazmalarını süren isteğin RequestAbort'una bağlar. Bağlantı
    havuzda yeniden kullanılınca da geçerlidir: hangi isteğin okuduğuna her okumada bakılır."""
    if not event.endswith(("connect_tcp.complete", "start_tls.complete")):
        return
    stream = info["return_value"]
    sock = stream.get_extra_info("socket")

    def guarded(method: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            abort = CURRENT_ABORT.get()
            if abort is None:
                return method(*args, **kwargs)
            with abort.using(sock):
                return method(*args, **kwargs)
        return call

    stream.read, stream.write = guarded(stream.read), guarded(stream.write)


def _on_request(request: Any) -> None:
    abort = CURRENT_ABORT.get()
    if abort is not None:
        abort.check()  # iptalden sonra SDK'nın yeniden denemesi yeni (ücretli) istek göndermesin
    request.extensions = {**request.extensions, "trace": _guard_connection}


def _http_hooks() -> Dict[str, Any]:
    """SDK'ların httpx istemcisine verilen ayar: iptal, süren isteğin bağlantısını hemen kapatabilsin."""
    return {"event_hooks": {"request": [_on_request]}}


def _flatten_parts(message: Message) -> list:
    """Adaptörlerin şimdilik native desteklemediği parçalar: düşünme atılır, araç çağrısı/sonucu metne çevrilir.
    Metin ve görsel parçaları olduğu gibi kalır; ardışık metin parçaları birleşir."""
    out: list = []
    for part in message.parts:
        if isinstance(part, ThinkingPart):
            continue
        if not isinstance(part, (TextPart, ImagePart)):
            part = TextPart(part_as_text(part))
        if isinstance(part, TextPart) and out and isinstance(out[-1], TextPart):
            out[-1] = TextPart(out[-1].text + part.text)
        else:
            out.append(part)
    return out


def _join_parts(left: list, right: list) -> list:
    """İki mesajın parçalarını birleştirir; sınırdaki metinler '\n\n' ile tek parçaya iner."""
    if left and right and isinstance(left[-1], TextPart) and isinstance(right[0], TextPart):
        return left[:-1] + [TextPart(left[-1].text + "\n\n" + right[0].text)] + right[1:]
    return left + right


_TOOL_PARTS = (ToolCallPart, ToolResultPart)


def _has_tool_parts(message: Message) -> bool:
    return any(isinstance(p, _TOOL_PARTS) for p in message.parts)


def _new_call_id() -> str:
    """Kimlik vermeyen sağlayıcılar (Ollama, bazen Gemini) için; sağlayıcıya geri gönderilmez."""
    return "zc_" + uuid.uuid4().hex[:12]


def _parse_arguments(raw: str) -> Dict[str, Any]:
    try:
        value = json.loads(raw) if raw.strip() else {}
    except ValueError:
        value = None
    return value if isinstance(value, dict) else {INVALID_ARGUMENTS: raw}


def _assistant_parts(thinking: str, text: str, calls: List[ToolCallPart], provider: str) -> List[Any]:
    head: List[Any] = [ThinkingPart(thinking, provider=provider)] if thinking else []
    return head + ([TextPart(text)] if text.strip() else []) + calls


def normalize_messages(messages, merge_consecutive: bool = True, strict: bool = False,
                       keep_tools: bool = False) -> List[Message]:
    """Tüm sağlayıcılar için mesajları sadeleştirir (girdi: Message ya da eski {"role", "content"} sözlükleri).

    - Yalnızca rol ve parçalar kalır (zaman/meta atılır); boş mesajlar atlanır.
    - İlk mesajdaki system prompt korunur (yalnızca metni); sonraki tüm system mesajları (kod sonucu, özet,
      retry/kurtarma notları) '[Sistem notu] ...' önekiyle user mesajına çevrilir. "tool" rolü de user olur.
    - merge_consecutive=True ise ardışık aynı rollü mesajlar tek mesajda birleşir.
    - strict=True (Anthropic, Gemini): system dışındaki liste user ile başlar ve user ile biter
      (gerekirse kısa bir yer tutucu mesaj eklenir).
    - keep_tools=True (istekte araç varsa): araç çağrısı/sonucu taşıyan mesajlar olduğu gibi kalır ve başka mesajla
      birleşmez; adaptör yerel biçime çevirir. False iken metne dönüşürler.
    """
    out: List[Message] = []
    for idx, message in enumerate(as_messages(messages)):
        role = message.role
        if keep_tools and _has_tool_parts(message):
            out.append(Message(role, list(message.parts)))
            continue
        parts = _flatten_parts(message)
        if not any(not isinstance(p, TextPart) or p.text.strip() for p in parts):
            continue
        if role == "system" and idx == 0:
            parts = [TextPart(Message(role, parts).text)]
        elif role == "system":
            role = "user"
            if isinstance(parts[0], TextPart):  # önek ilk metne eklenir (yalnızca görsel içeren nota eklenmez)
                parts = [TextPart(get_prompt("system_note") + parts[0].text)] + parts[1:]
        elif role == "tool":
            role = "user"
        if merge_consecutive and out and out[-1].role == role and role != "system" and not (
                keep_tools and _has_tool_parts(out[-1])):
            out[-1] = Message(role, _join_parts(out[-1].parts, parts))
        else:
            out.append(Message(role, parts))

    if strict:
        system, rest = split_system(out)
        if not rest:
            raise ProviderRequestError(t("provider.no_user_message"))
        if rest[0].role != "user":
            rest.insert(0, Message.of("user", get_prompt("conversation_resumes")))
        if rest[-1].role not in ("user", "tool"):
            rest.append(Message.of("user", get_prompt("continue")))
        out = ([Message.of("system", system)] if system else []) + rest
    return out


def split_system(messages: List[Message]) -> Tuple[Optional[str], List[Message]]:
    """Normalize edilmiş listeden (system prompt metni, kalan mesajlar) döndürür."""
    if messages and messages[0].role == "system":
        return messages[0].text, list(messages[1:])
    return None, list(messages)


def _char_count(messages: List[Message]) -> int:
    """Kullanım bilgisi dönmeyen sunucularda token tahmini için metin uzunluğu."""
    return sum(len(m.text) for m in messages)


def _http_error(tag: str, status: int, detail: str, model: str, retry_after: Optional[float] = None) -> ProviderError:
    """HTTP durum kodunu türü belli, kısa ve okunur bir istisnaya çevirir (tüm bulut adaptörleri paylaşır)."""
    meta = {"status": status or None, "retry_after": retry_after}
    if status == 401:
        return ProviderAuthError(t("http.401", tag=tag, detail=detail), **meta)
    if status == 403:
        return ProviderAuthError(t("http.403", tag=tag, detail=detail), **meta)
    if status == 404:
        return ProviderRequestError(t("http.404", tag=tag, model=model, detail=detail or "-"), **meta)
    if status == 408:
        return ProviderTimeout(t("http.408", tag=tag), **meta)
    if status == 429:
        return ProviderRateLimit(t("http.429", tag=tag, detail=detail), **meta)
    if status in (400, 413, 422):
        return ProviderRequestError(t("http.rejected", tag=tag, status=status, detail=detail), **meta)
    if status >= 500:  # Anthropic 529 (aşırı yük) dahil
        return ProviderServerError(t("http.server", tag=tag, status=status, detail=detail), **meta)
    return ProviderError(f"{tag} HTTP {status}: {detail}", **meta)


@dataclass
class Usage:
    """Bir üretim turunun token ve süre bilgisi (süreler saniye, yuvarlanmamış)."""
    prompt_tokens: int = 0
    generation_tokens: int = 0
    total_sec: float = 0.0
    load_sec: float = 0.0
    prompt_sec: float = 0.0
    eval_sec: float = 0.0
    raw: Any = field(default=None, repr=False)  # sağlayıcının ham son parçası (yalnızca log için)
    partial: bool = False  # akış sürerken bildirilen girdi sayısı; akış biterse kesin Usage bunun yerine geçer


@dataclass
class StreamEvent:
    """Akıştaki tek bir parça. usage son parçada gelir; sağlayıcı girdiyi baştan bildirirse önce partial olarak da gelir."""
    content: str = ""
    thinking: str = ""
    usage: Optional[Usage] = None
    # Model araç çağırdıysa (akışın sonunda bir kez): asistan mesajının tam parçaları. Sonuçlarla birlikte AYNEN geri
    # gönderilir; düşünme parçaları ve imzalar bazı sağlayıcılarda zorunludur.
    parts: Optional[List[Any]] = None
    truncated: bool = False  # çıktı token sınırında kesildi (sağlayıcının bitiş nedeni); yalnızca son parçada


class Provider(ABC):
    """Tüm sağlayıcıların uyduğu arayüz.

    messages: Message listesi (eski {"role", "content"} sözlükleri de kabul edilir; normalize_messages çevirir).

    options: sağlayıcıdan bağımsız GenerationOptions (None = hiçbir şey belirtilmedi); her adaptör bunu kendi şemasına çevirir.
    options.extra hedef API'nin kendi sözlüğüyle ham ek parametrelerdir.
    think: bool veya ThinkingOptions (None = belirtilmedi, parametre gönderilmez); adaptör bilmediği kısmı yok sayar.
    """
    name: str = ""
    local: bool = False  # register_provider ile eklenen sağlayıcı bu cihazda mı çalışıyor (cfg.local_only yalnızca True olana izin verir)
    can_disable_thinking: bool = False  # think=False ile düşünme gerçekten kapatılabiliyor mu (boş cevap kurtarma için)

    @abstractmethod
    def stream(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        options: Optional[GenerationOptions] = None,
        think: Optional[Union[bool, ThinkingOptions]] = None,
    ) -> Iterator[StreamEvent]:
        ...

    def unload(self, model: str) -> None:
        """Yerel sağlayıcılarda modeli bellekten kaldırır; bulutta yapılacak bir şey yok."""
        return None

    def default_model(self) -> str:
        """Model adı hiçbir yerde verilmediğinde kullanılacak model; "" -> yok, kullanıcı vermeli."""
        return ""

    def list_models(self) -> List[str]:
        """Sağlayıcının sunduğu sohbet modelleri, biliniyorsa yeniden eskiye (ağ isteği); [] -> liste yok, ad yazılır."""
        return []


# Sohbette kullanılamayan modeller; sağlayıcı türü bildirmediğinde addan anlaşılır
_NOT_CHAT = re.compile(r"embed|whisper|\btts\b|dall-e|moderation|transcribe|translate|realtime|image|audio|\bsora|\bveo|"
                       r"davinci|babbage|turbo-instruct|rerank|prompt-guard")


def _is_chat_model(item: Dict[str, Any]) -> bool:
    """/models satırı sohbet modeli mi: Together "type", Mistral "capabilities", OpenRouter "architecture" bildirir."""
    if item.get("type") in ("image", "embedding", "moderation", "rerank", "audio", "video", "transcribe"):
        return False
    if (item.get("capabilities") or {}).get("completion_chat") is False:
        return False
    outputs = (item.get("architecture") or {}).get("output_modalities")
    return (not outputs or "text" in outputs) and not _NOT_CHAT.search(str(item.get("id")).lower())


def _wrap_ollama_error(exc: Exception, model: str = "", host: Optional[str] = None) -> Optional[ProviderError]:
    if isinstance(exc, ProviderError):
        return exc
    if ollama_server.is_connection_error(exc):
        reason = str(exc) if str(exc).startswith("[ollama]") else t("ollama.connection")
        return ProviderConnectionError(reason)
    if "Timeout" in type(exc).__name__:  # httpx.ReadTimeout vb. ollama paketinden sarılmadan gelebilir
        return ProviderTimeout(t("provider.timeout_detail", tag="[ollama]", error=exc))
    if type(exc).__name__ == "ResponseError":
        status = getattr(exc, "status_code", None)
        if status == 404:
            return ProviderRequestError(_missing_model(model, host), status=status)
        if isinstance(status, int) and status > 0:
            return _http_error("[ollama]", status, str(getattr(exc, "error", None) or exc), model)
        return ProviderError(f"[ollama] {exc}")
    return None


def _missing_model(model: str, host: Optional[str]) -> str:
    try:
        installed = ollama_server.installed_models(host)
    except ConnectionError:
        installed = []
    if not installed:
        return t("ollama.model_missing", model=model)
    return t("ollama.model_missing_others", model=model, installed=", ".join(installed))


def _ollama():
    """ollama paketi yalnızca Ollama kullanılınca yüklenir (pip install zincir[ollama])."""
    try:
        import ollama
    except ImportError as exc:
        raise ProviderPackageMissing(t("provider.package_missing", package="ollama", extra="ollama")) from exc
    return ollama


def _openai_tools(tools) -> List[Dict[str, Any]]:
    """OpenAI biçimi (OpenAI uyumlu sağlayıcılar ve Ollama)."""
    return [{"type": "function", "function": {"name": s.name, "description": s.description,
                                              "parameters": dict(s.parameters)}} for s in tools]


def _split_tool_results(messages: List[Message]) -> List[Message]:
    """Her araç sonucunu ayrı mesaj isteyen sağlayıcılar için (OpenAI uyumlu, Ollama)."""
    out: List[Message] = []
    for m in messages:
        results = [p for p in m.parts if isinstance(p, ToolResultPart)]
        out.extend([Message("tool", [p]) for p in results] if results else [m])
    return out


class OllamaProvider(Provider):
    name = "ollama"
    can_disable_thinking = True

    def __init__(self, settings: Optional[ProviderSettings] = None):
        settings = settings or ProviderSettings()
        self.host, self.auto_start, self.timeout = settings.base_url, settings.auto_start, settings.timeout
        self._sdk: Any = None

    def _client(self) -> Any:
        if self._sdk is None:  # host None: OLLAMA_HOST ya da 127.0.0.1:11434
            self._sdk = _ollama().Client(host=self.host, timeout=self.timeout or None, **_http_hooks())
        return self._sdk

    def _open_stream(self, kwargs: Dict[str, Any]) -> Iterator[Any]:
        """İlk parçayı alır: bağlantı hatası ancak o zaman ortaya çıkar."""
        chunks = iter(self._client().chat(stream=True, **kwargs))
        first = next(chunks, None)
        return chunks if first is None else itertools.chain([first], chunks)

    @staticmethod
    def _chat_kwargs(model, messages, options: Optional[GenerationOptions], think) -> Dict[str, Any]:
        opts = options if options is not None else GenerationOptions.unset()
        native: Dict[str, Any] = {
            key: value
            for key, value in {
                "temperature": opts.temperature,
                "top_p": opts.top_p,
                "top_k": opts.top_k,
                "presence_penalty": opts.presence_penalty,
                "frequency_penalty": opts.frequency_penalty,
                "num_predict": opts.max_output_tokens,
                "seed": opts.seed,
                "stop": list(opts.stop) or None,
            }.items()
            if value is not None
        }
        extra = dict(opts.extra)  # ham Ollama ayarları (num_ctx, mirostat...); keep_alive ayrı parametredir
        keep_alive = extra.pop("keep_alive", None)
        native.update(extra)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [OllamaProvider._to_native(m) for m in _split_tool_results(
                normalize_messages(messages, keep_tools=bool(opts.tools)))],
            "keep_alive": keep_alive,
        }
        if native:
            kwargs["options"] = native
        if opts.tools and opts.tool_choice != "none":  # tool_choice yok: araçsız cevap için araçlar gönderilmez
            kwargs["tools"] = _openai_tools(opts.tools)
        if opts.response_format is not None:
            kwargs["format"] = dict(opts.response_format.schema)  # Ollama >= 0.5: JSON şemasıyla kısıtlı çıktı
        think_value = OllamaProvider._think_value(model, ThinkingOptions.coerce(think))
        if think_value is not None:
            kwargs["think"] = think_value
        return kwargs

    @staticmethod
    def _to_native(message: Message) -> Dict[str, Any]:
        """Ollama: content metindir, görseller ayrı `images` listesinde (base64). URL desteklenmez."""
        native: Dict[str, Any] = {"role": message.role, "content": message.text}
        if _has_tool_parts(message):
            result = message.parts[0]
            if isinstance(result, ToolResultPart):
                return {"role": "tool", "tool_name": result.name or "", "content": result.content}
            thinking = "".join(p.text for p in message.parts if isinstance(p, ThinkingPart))
            if thinking:
                native["thinking"] = thinking
            native["tool_calls"] = [{"function": {"name": p.name, "arguments": dict(p.arguments)}}
                                    for p in message.parts if isinstance(p, ToolCallPart)]
            return native
        images = message.images
        if images:
            if any(img.url for img in images):
                raise ProviderRequestError(t("ollama.image_url"))
            native["images"] = [img.base64() for img in images]
        return native

    @staticmethod
    def _think_value(model: str, think: ThinkingOptions):
        """Ollama think: bool; gpt-oss yalnızca seviye kabul eder ve boolean'ı yok sayar."""
        if think.effort and "gpt-oss" in model.lower():
            return think.effort
        if think.enabled is False:
            return False
        if think.enabled is True or think.effort:
            return True
        return None

    @staticmethod
    def _usage_from_chunk(chunk, first_token_sec: Optional[float] = None) -> Usage:
        """first_token_sec: ölçülen ilk token süresi. İstem önbellekten gelince Ollama'nın bildirdiği süre sıfıra yakındır."""
        load_sec = (chunk.get("load_duration", 0) or 0) / _NS_PER_SEC
        prompt_sec = (chunk.get("prompt_eval_duration", 0) or 0) / _NS_PER_SEC
        if first_token_sec is not None:
            prompt_sec = max(prompt_sec, first_token_sec - load_sec)
        return Usage(
            prompt_tokens=chunk.get("prompt_eval_count", 0) or 0,
            generation_tokens=chunk.get("eval_count", 0) or 0,
            total_sec=(chunk.get("total_duration", 0) or 0) / _NS_PER_SEC,
            load_sec=load_sec,
            prompt_sec=prompt_sec,
            eval_sec=(chunk.get("eval_duration", 0) or 0) / _NS_PER_SEC,
            raw=chunk,
        )

    def stream(self, model, messages, options=None, think=None):
        kwargs = self._chat_kwargs(model, messages, options, think)
        text, thought, calls = "", "", []
        started = 0.0
        first_token_sec: Optional[float] = None

        def open_stream():
            nonlocal started
            started = time.perf_counter()  # Ollama'nın açılmasını beklemek süreye girmez
            return self._open_stream(kwargs)

        try:
            for chunk in ollama_server.with_auto_start(open_stream, self.host, self.auto_start):
                msg = chunk.get("message") or {}
                if first_token_sec is None and (msg.get("content") or msg.get("thinking") or msg.get("tool_calls")):
                    first_token_sec = time.perf_counter() - started
                text += msg.get("content") or ""
                thought += msg.get("thinking") or ""
                for call in msg.get("tool_calls") or []:
                    function = call["function"]
                    calls.append(ToolCallPart(_new_call_id(), function["name"], dict(function["arguments"] or {})))
                if chunk.get("done") and calls:
                    yield StreamEvent(parts=_assistant_parts(thought, text, calls, self.name))
                yield StreamEvent(
                    content=msg.get("content") or "",
                    thinking=msg.get("thinking") or "",
                    usage=self._usage_from_chunk(chunk, first_token_sec) if chunk.get("done") else None,
                    truncated=chunk.get("done_reason") == "length",
                )
        except Exception as exc:
            wrapped = _wrap_ollama_error(exc, model, self.host)
            if wrapped is None:
                raise
            raise wrapped from exc

    def unload(self, model: str) -> None:
        self._client().chat(model=model, messages=[], keep_alive=0)

    def default_model(self) -> str:
        """Cihazda yüklü model (ollama_server.pick_model). Model yoksa ya da Ollama'ya ulaşılamazsa ValueError."""
        try:
            model = ollama_server.with_auto_start(lambda: ollama_server.pick_model(self.host), self.host, self.auto_start)
        except ConnectionError as err:
            raise ValueError(t("ollama.no_default", error=err)) from err
        if not model:
            raise ValueError(t("ollama.none_installed"))
        return model


# ── OpenAI uyumlu adaptör ─────────────────────────────────────────────────────
@dataclass(frozen=True)
class OpenAICompatSpec:
    """Bir OpenAI uyumlu sağlayıcının 'neyi kabul eder' tablosu (400 hatalarını önler)."""
    name: str
    base_url: str
    key_required: bool = True
    token_param: str = "max_tokens"  # OpenAI ve Groq için "max_completion_tokens"
    sampling: frozenset = frozenset({"temperature", "top_p", "presence_penalty", "frequency_penalty", "stop", "seed"})
    supports_top_k: bool = False  # top_k standart alan değil; yalnızca bunu kabul edenlere extra_body ile gider
    think: Optional[str] = None  # "openrouter": reasoning={"enabled"/"effort"/"exclude"} nesnesi
    reasoning_pattern: Optional[str] = None  # eşleşen modellerde örnekleme alanları gönderilmez
    effort_param: Optional[str] = None  # düşünme seviyesi için standart alan (ör. "reasoning_effort")
    effort_pattern: Optional[str] = None  # effort_param yalnızca bu desene uyan modellere gönderilir (yoksa reasoning_pattern)
    returns_reasoning: bool = False  # DeepSeek: araçlı isteklerde her asistan mesajı reasoning_content taşımalı (yoksa 400)
    structured: Optional[str] = "json_schema"  # "json_schema" | "json_object" (yalnızca geçerli JSON) | None


_OPENAI_REASONING = r"^(o\d|gpt-(?:[5-9]|\d{2,}))"  # o-serisi ve gpt-5+; "chat" varyantları hariç
_NO_SEED = OpenAICompatSpec.__dataclass_fields__["sampling"].default - {"seed"}

OPENAI_COMPAT_SPECS: Dict[str, OpenAICompatSpec] = {
    "openai": OpenAICompatSpec(
        "openai", "https://api.openai.com/v1", token_param="max_completion_tokens",
        reasoning_pattern=_OPENAI_REASONING, effort_param="reasoning_effort",
    ),
    "groq": OpenAICompatSpec(
        "groq", "https://api.groq.com/openai/v1", token_param="max_completion_tokens",
        effort_param="reasoning_effort", effort_pattern=r"gpt-oss",
    ),
    "deepseek": OpenAICompatSpec("deepseek", "https://api.deepseek.com", sampling=_NO_SEED, structured="json_object",
                                 returns_reasoning=True),
    "vllm": OpenAICompatSpec("vllm", "http://localhost:8000/v1", key_required=False, supports_top_k=True),
    "openrouter": OpenAICompatSpec(
        "openrouter", "https://openrouter.ai/api/v1", supports_top_k=True, think="openrouter",
    ),
    "together": OpenAICompatSpec("together", "https://api.together.xyz/v1", supports_top_k=True),
    "mistral": OpenAICompatSpec("mistral", "https://api.mistral.ai/v1", sampling=_NO_SEED),
}


def _first_text(obj: Any, *names: str) -> str:
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _num(obj: Any, name: str) -> Optional[int]:
    value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    return int(value) if isinstance(value, (int, float)) else None


class OpenAICompatibleProvider(Provider):
    """OpenAI Chat Completions biçimini konuşan sağlayıcılar (OpenAI, Groq, DeepSeek, vLLM, OpenRouter...).

    Düşünme çıktısı: delta.reasoning_content (DeepSeek, vLLM) ve delta.reasoning (OpenRouter, Groq)
    alanları varsa StreamEvent.thinking olarak iletilir. Süreler client tarafında ölçülür:
    prompt_sec = ilk token gecikmesi, eval_sec = üretim süresi (engine metrikleri bununla çalışır).
    """

    def __init__(self, spec: OpenAICompatSpec, settings: Optional[ProviderSettings] = None):
        settings = settings or ProviderSettings()
        self.spec = spec
        self.name = spec.name
        self.base_url = settings.base_url or spec.base_url
        self.api_key = settings.api_key
        if spec.key_required and not self.api_key:
            raise ValueError(t("provider.no_key", provider=spec.name, env=spec.name.upper() + "_API_KEY"))
        try:
            import openai
        except ImportError as exc:
            raise ProviderPackageMissing(t("provider.package_missing", package="openai", extra="openai")) from exc
        self._openai = openai
        self._sdk = openai.OpenAI(
            api_key=self.api_key or "EMPTY",
            base_url=self.base_url,
            timeout=settings.timeout or DEFAULT_TIMEOUT,
            http_client=openai.DefaultHttpxClient(**_http_hooks()),
        )

    def list_models(self) -> List[str]:
        try:  # SDK'nın models.list()'i Together'ın düz listesini okuyamaz: ham cevap alınır
            found = self._sdk.with_options(timeout=LIST_TIMEOUT, max_retries=0).get("/models", cast_to=object)
        except Exception as exc:
            raise self._wrap_error(exc, "") from exc
        rows = found.get("data") if isinstance(found, dict) else found
        rows = [row for row in rows or [] if isinstance(row, dict) and row.get("id") and _is_chat_model(row)]
        rows.sort(key=lambda row: _num(row, "created") or 0, reverse=True)
        return list(dict.fromkeys(str(row["id"]) for row in rows))

    # ── istek ──
    def _is_reasoning_model(self, model: str) -> bool:
        pattern = self.spec.reasoning_pattern
        return bool(pattern and re.match(pattern, model.lower()) and "chat" not in model.lower())

    def build_params(self, model, messages, options=None, think=None) -> Dict[str, Any]:
        spec = self.spec
        opts = options if options is not None else GenerationOptions.unset()
        params: Dict[str, Any] = {
            "model": model,
            "messages": [self._to_native(m) for m in _split_tool_results(
                normalize_messages(messages, keep_tools=bool(opts.tools)))],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        allowed = {"seed"} if self._is_reasoning_model(model) else set(spec.sampling)
        candidates = {
            "temperature": opts.temperature,
            "top_p": opts.top_p,
            "presence_penalty": opts.presence_penalty,
            "frequency_penalty": opts.frequency_penalty,
            "seed": opts.seed,
            "stop": list(opts.stop) or None,
        }
        for key, value in candidates.items():
            if key not in allowed or value is None:
                continue
            if key.endswith("_penalty") and not value:
                continue  # 0 = varsayılan; göndermeye gerek yok
            params[key] = value
        if opts.max_output_tokens:  # None/0 = sınırsız -> göndermeyiz
            params[spec.token_param] = opts.max_output_tokens
        if opts.tools:
            params["tools"] = _openai_tools(opts.tools)
            if opts.tool_choice:
                params["tool_choice"] = opts.tool_choice
        fmt = opts.response_format
        if fmt is not None and spec.structured == "json_schema":
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": fmt.name, "schema": dict(fmt.schema), "strict": bool(fmt.strict)},
            }
        elif fmt is not None and spec.structured == "json_object":
            params["response_format"] = {"type": "json_object"}  # şema talimatı mesajdadır
        extra: Dict[str, Any] = dict(opts.extra)  # açıkça yazılmış ham parametreler (ör. vLLM için min_p)
        if spec.supports_top_k and opts.top_k:
            extra.setdefault("top_k", opts.top_k)
        thinking = ThinkingOptions.coerce(think)
        if spec.think == "openrouter":
            if thinking.effort:
                reasoning: Dict[str, Any] = {"effort": thinking.effort}
                if thinking.enabled is False:
                    reasoning["exclude"] = True  # derinlik ayarlı ama düşünce metni istenmiyor
                extra.setdefault("reasoning", reasoning)
            elif thinking.enabled is True:
                extra.setdefault("reasoning", {"enabled": True})
        elif thinking.effort and spec.effort_param and self._effort_applies(model):
            params[spec.effort_param] = thinking.effort
        if opts.tools and spec.returns_reasoning:
            # Geçmişte düşünme metni saklanmaz. Eksikse: düşünme açıkça istenmediyse kapatılır, istendiyse boş gider.
            missing = [m for m in params["messages"] if m["role"] == "assistant" and "reasoning_content" not in m]
            if missing and thinking.enabled is not True:
                extra.setdefault("thinking", {"type": "disabled"})
            else:
                for m in missing:
                    m["reasoning_content"] = ""
        if extra:
            params["extra_body"] = extra
        return params

    @staticmethod
    def _to_native(message: Message) -> Dict[str, Any]:
        """Yalnızca metinse content düz metin (her uyumlu sunucu kabul eder); görsel varsa parça dizisi."""
        if _has_tool_parts(message):
            result = message.parts[0]
            if isinstance(result, ToolResultPart):
                return {"role": "tool", "tool_call_id": result.call_id, "content": result.content}
            native: Dict[str, Any] = {"role": "assistant", "content": message.text or None, "tool_calls": [
                {"id": p.id, "type": "function",
                 "function": {"name": p.name, "arguments": json.dumps(dict(p.arguments), ensure_ascii=False)}}
                for p in message.parts if isinstance(p, ToolCallPart)]}
            thought = "".join(p.text for p in message.parts if isinstance(p, ThinkingPart) and p.provider == "deepseek")
            if thought:
                native["reasoning_content"] = thought
            return native
        if message.is_text_only:
            return {"role": message.role, "content": message.text}
        content = [
            {"type": "text", "text": p.text} if isinstance(p, TextPart)
            else {"type": "image_url", "image_url": {"url": p.data_url()}}
            for p in message.parts
        ]
        return {"role": message.role, "content": content}

    def _effort_applies(self, model: str) -> bool:
        """reasoning_effort yalnızca düşünen modellere gider (diğerlerinde 400 verir)."""
        pattern = self.spec.effort_pattern or self.spec.reasoning_pattern
        lowered = model.lower()
        return bool(pattern and re.match(pattern if self.spec.effort_pattern is None else ".*" + pattern, lowered)
                    and "chat" not in lowered)

    # ── akış ──
    def stream(self, model, messages, options=None, think=None):
        params = self.build_params(model, messages, options, think)
        prompt_chars = _char_count(normalize_messages(messages))
        started = time.perf_counter()
        first_token_at: Optional[float] = None
        generated_chars = 0
        usage_obj = None
        sdk_stream = None
        full_text, full_thinking = "", ""
        truncated = False
        pending: Dict[Any, Dict[str, str]] = {}  # araç çağrıları parça parça gelir: index -> {id, name, arguments}
        try:
            sdk_stream = self._create(params)
            for chunk in sdk_stream:
                found = self._extract_usage(chunk)
                if found is not None:
                    usage_obj = found
                choices = getattr(chunk, "choices", None) or []
                truncated = truncated or bool(choices) and getattr(choices[0], "finish_reason", None) == "length"
                if not choices or getattr(choices[0], "delta", None) is None:
                    continue
                delta = choices[0].delta
                thinking = _first_text(delta, "reasoning_content", "reasoning")
                content = getattr(delta, "content", None) or ""
                full_text += content
                full_thinking += thinking
                tool_pieces = getattr(delta, "tool_calls", None) or []
                for piece in tool_pieces:
                    self._collect_tool_call(pending, piece)
                if (thinking or content or tool_pieces) and first_token_at is None:
                    first_token_at = time.perf_counter()
                if thinking:
                    generated_chars += len(thinking)
                    yield StreamEvent(thinking=thinking)
                if content:
                    generated_chars += len(content)
                    yield StreamEvent(content=content)
        except ProviderError:
            raise
        except Exception as exc:
            raise self._wrap_error(exc, model) from exc
        finally:
            close = getattr(sdk_stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        if pending:
            calls = [ToolCallPart(c["id"] or _new_call_id(), c["name"], _parse_arguments(c["arguments"]))
                     for c in pending.values() if c["name"]]
            yield StreamEvent(parts=_assistant_parts(full_thinking, full_text, calls, self.name))
        yield StreamEvent(usage=self._build_usage(usage_obj, started, first_token_at, prompt_chars, generated_chars),
                          truncated=truncated)

    @staticmethod
    def _collect_tool_call(pending: Dict[Any, Dict[str, str]], piece: Any) -> None:
        function = getattr(piece, "function", None)
        index, call_id = getattr(piece, "index", None), getattr(piece, "id", None)
        if index is None:  # bazı uyumlu sunucular index göndermez: yeni id = yeni çağrı, id yoksa sonuncunun devamı
            index = call_id or (next(reversed(pending)) if pending else 0)
        call = pending.setdefault(index, {"id": "", "name": "", "arguments": ""})
        call["id"] = call_id or call["id"]
        call["name"] = getattr(function, "name", None) or call["name"]
        call["arguments"] += getattr(function, "arguments", None) or ""

    def _create(self, params: Dict[str, Any]) -> Any:
        return self._sdk.chat.completions.create(**params)

    @staticmethod
    def _extract_usage(chunk) -> Any:
        usage = getattr(chunk, "usage", None)
        if usage is None:  # Groq: x_groq.usage
            extra = getattr(chunk, "x_groq", None)
            usage = extra.get("usage") if isinstance(extra, dict) else getattr(extra, "usage", None)
        if usage is not None and _num(usage, "prompt_tokens") is not None:
            return usage
        return None

    def _build_usage(self, usage_obj, started, first_token_at, prompt_chars, generated_chars) -> Usage:
        ended = time.perf_counter()
        first = first_token_at if first_token_at is not None else ended
        prompt_tokens = _num(usage_obj, "prompt_tokens") if usage_obj is not None else None
        generation_tokens = _num(usage_obj, "completion_tokens") if usage_obj is not None else None
        estimated = prompt_tokens is None or generation_tokens is None
        if prompt_tokens is None:  # usage dönmeyen sunucularda özetleme tetikleyicisi çalışsın diye kaba tahmin
            prompt_tokens = prompt_chars // 4
        if generation_tokens is None:
            generation_tokens = generated_chars // 4
        return Usage(
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            total_sec=ended - started,
            load_sec=0.0,
            prompt_sec=first - started,
            eval_sec=ended - first,
            raw={"provider": self.name, "usage": usage_obj, "estimated": estimated},
        )

    # ── hata eşleme ──
    def _wrap_error(self, exc: Exception, model: str) -> ProviderError:
        openai = self._openai
        tag = f"[{self.name}]"
        if isinstance(exc, openai.APITimeoutError):
            return ProviderTimeout(t("provider.timeout_detail", tag=tag, error=self.base_url))
        if isinstance(exc, openai.APIConnectionError):
            return ProviderConnectionError(t("provider.connection", tag=tag, target=self.base_url))
        if isinstance(exc, openai.APIStatusError):
            detail = getattr(exc, "message", None) or str(exc)
            if exc.status_code == 401:
                detail += " | " + t("http.401_key", sent=_key_hint(self.api_key), url=self.base_url)
            return _http_error(tag, exc.status_code, detail, model, _retry_after(exc))
        return ProviderError(t("provider.unexpected", tag=tag, error=exc))


# ── Anthropic ─────────────────────────────────────────────────────────────────
ANTHROPIC_DEFAULT_MAX_TOKENS = 8192  # num_predict=-1 iken (Anthropic max_tokens'ı zorunlu tutar)
ANTHROPIC_MODERN_MAX_TOKENS = 16000  # düşünme token'ları da max_tokens'a sayıldığı için daha geniş
ANTHROPIC_THINKING_BUDGET = 2048  # yalnızca eski modellerde (type=enabled); 1024'ten büyük olmalı
ANTHROPIC_EFFORT_BUDGETS = {"low": 1024, "medium": 4096, "high": 8192}  # eski modellerde seviye -> yaklaşık bütçe
_CLAUDE_GEN_RE = re.compile(r"claude-(?:(?:opus|sonnet|haiku)-)?(\d+)(?:[-.](\d{1,2})(?!\d))?")


def claude_generation(model: str) -> Optional[Tuple[int, int]]:
    """Model kimliğinden (major, minor) çıkarır; tarih ekleri ve takma adlar için minor=0. Bilinmiyorsa None."""
    lowered = model.lower()
    if "fable" in lowered or "mythos" in lowered:
        return (5, 0)
    found = _CLAUDE_GEN_RE.search(lowered)
    if not found:
        return None
    return int(found.group(1)), int(found.group(2) or 0)


class AnthropicProvider(Provider):
    """Anthropic Messages API (akışlı).

    Model nesline göre davranış (emin değilsek parametre göndermeyiz):
    - Opus 4.7+ ve Claude 5 serisi: temperature/top_p/top_k gönderilmez (non-default değerler 400 verir).
    - Düşünme (think=True): 4.6+ ve bilinmeyen modellerde {"type": "adaptive", "display": "summarized"};
      daha eski modellerde {"type": "enabled", "budget_tokens": ...}. Düşünme açıkken örnekleme parametreleri gönderilmez.
      Yanlış tahmin 400 verirse diğer biçimle bir kez yeniden denenir.
    - think=False/None: thinking alanı gönderilmez (bazı modellerde düşünme kapatılamaz).
    """
    name = "anthropic"

    def __init__(self, settings: Optional[ProviderSettings] = None):
        settings = settings or ProviderSettings()
        if not settings.api_key:
            raise ValueError(t("provider.no_key", provider="anthropic", env="ANTHROPIC_API_KEY"))
        try:
            import anthropic
        except ImportError as exc:
            raise ProviderPackageMissing(t("provider.package_missing", package="anthropic", extra="anthropic")) from exc
        self._anthropic = anthropic
        kwargs: Dict[str, Any] = {"api_key": settings.api_key, "timeout": settings.timeout or DEFAULT_TIMEOUT,
                                  "http_client": anthropic.DefaultHttpxClient(**_http_hooks())}
        if settings.base_url:
            kwargs["base_url"] = settings.base_url
        self._sdk = anthropic.Anthropic(**kwargs)

    def list_models(self) -> List[str]:
        try:
            return [m.id for m in self._sdk.with_options(timeout=LIST_TIMEOUT, max_retries=0).models.list(limit=1000)]
        except Exception as exc:
            raise self._wrap_error(exc, "") from exc

    @staticmethod
    def thinking_mode(model: str, think: Any) -> Optional[str]:
        if ThinkingOptions.coerce(think).enabled is not True:
            return None
        generation = claude_generation(model)
        return "adaptive" if generation is None or generation >= (4, 6) else "budget"

    def build_params(self, model, messages, options=None, thinking_mode=None, effort=None) -> Dict[str, Any]:
        opts = options if options is not None else GenerationOptions.unset()
        system, rest = split_system(normalize_messages(messages, strict=True, keep_tools=bool(opts.tools)))
        generation = claude_generation(model)
        modern = generation is None or generation >= (4, 6)

        if opts.max_output_tokens:
            max_tokens = opts.max_output_tokens
        else:
            max_tokens = ANTHROPIC_MODERN_MAX_TOKENS if modern else ANTHROPIC_DEFAULT_MAX_TOKENS

        params: Dict[str, Any] = {"model": model, "messages": [self._to_native(m) for m in rest]}
        if system:
            params["system"] = system
        if thinking_mode == "adaptive":
            params["thinking"] = {"type": "adaptive", "display": "summarized"}
        elif thinking_mode == "budget":
            budget = ANTHROPIC_EFFORT_BUDGETS.get(effort, ANTHROPIC_THINKING_BUDGET)  # eski modellerde seviye = token bütçesi
            params["thinking"] = {"type": "enabled", "budget_tokens": budget}
            max_tokens = max(max_tokens, budget + 1024)
        output_config: Dict[str, Any] = {}
        if effort and modern:  # output_config.effort: 4.6+ (derinlik ayarı; düşünce metni göstermeden de çalışır)
            output_config["effort"] = effort
        fmt = opts.response_format
        if fmt is not None and modern:
            output_config["format"] = {"type": "json_schema", "schema": dict(fmt.schema)}
        elif fmt is not None and "thinking" not in params and fmt.schema.get("type") == "object":
            # eski modeller: zorunlu araç çağrısı; aracın girdisi (JSON) cevap metni olarak akıtılır
            params["tools"] = [{"name": fmt.name, "description": get_prompt("schema_tool"), "input_schema": dict(fmt.schema)}]
            params["tool_choice"] = {"type": "tool", "name": fmt.name}
        if output_config:
            params["output_config"] = output_config
        if opts.tools:
            params["tools"] = [{"name": s.name, "description": s.description, "input_schema": dict(s.parameters)}
                               for s in opts.tools]
            if opts.tool_choice:
                params["tool_choice"] = {"type": opts.tool_choice}

        sampling_ok = generation is not None and generation < (4, 7) and "thinking" not in params
        if sampling_ok:
            if opts.temperature is not None:  # temperature ve top_p birlikte gönderilmez
                params["temperature"] = min(max(float(opts.temperature), 0.0), 1.0)
            if opts.top_k:
                params["top_k"] = opts.top_k
        if opts.stop:
            params["stop_sequences"] = list(opts.stop)
        params["max_tokens"] = max_tokens
        params.update(opts.extra)  # açıkça yazılmış ham parametreler
        # SDK 1.0 örnekleme alanlarını imzadan kaldırdı (TypeError); API eski modellerde hâlâ kabul eder.
        sampling = {key: params.pop(key) for key in ("temperature", "top_p", "top_k") if key in params}
        if sampling:
            params["extra_body"] = {**sampling, **(params.get("extra_body") or {})}
            # Yeni SDK'nın istediği API sürümü (2026-10-21) bu alanları 400 ile reddeder; 2023-06-01 kabul eder.
            params["extra_headers"] = {"anthropic-version": "2023-06-01", **(params.get("extra_headers") or {})}
        return params

    @staticmethod
    def _to_native(message: Message) -> Dict[str, Any]:
        if message.is_text_only:
            return {"role": message.role, "content": message.text}
        blocks: List[Dict[str, Any]] = []
        for p in message.parts:
            if isinstance(p, TextPart):
                blocks.append({"type": "text", "text": p.text})
            elif isinstance(p, ToolCallPart):
                blocks.append({"type": "tool_use", "id": p.id, "name": p.name, "input": dict(p.arguments)})
            elif isinstance(p, ToolResultPart):
                blocks.append({"type": "tool_result", "tool_use_id": p.call_id, "content": p.content,
                               "is_error": p.is_error})
            elif isinstance(p, ThinkingPart):  # imzalı düşünme bloğu araç sonuçlarıyla birlikte aynen dönmeli
                if p.provider == "anthropic-redacted":
                    blocks.append({"type": "redacted_thinking", "data": p.signature})
                elif p.signature:
                    blocks.append({"type": "thinking", "thinking": p.text, "signature": p.signature})
            elif p.url:
                blocks.append({"type": "image", "source": {"type": "url", "url": p.url}})
            else:
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": p.mime_type, "data": p.base64()}})
        return {"role": "user" if message.role == "tool" else message.role, "content": blocks}

    @staticmethod
    def _final_parts(message: Any) -> List[Any]:
        """Biten mesajın blokları -> parçalar (araç çağrısı varsa geri gönderilecek)."""
        parts: List[Any] = []
        for block in message.content:
            if block.type == "text" and block.text.strip():
                parts.append(TextPart(block.text))
            elif block.type == "thinking":
                parts.append(ThinkingPart(block.thinking, signature=block.signature, provider="anthropic"))
            elif block.type == "redacted_thinking":
                parts.append(ThinkingPart("", signature=block.data, provider="anthropic-redacted"))
            elif block.type == "tool_use":
                arguments = block.input if isinstance(block.input, dict) else {INVALID_ARGUMENTS: str(block.input)}
                parts.append(ToolCallPart(block.id, block.name, dict(arguments)))
        return parts

    def stream(self, model, messages, options=None, think=None):
        thinking = ThinkingOptions.coerce(think)
        has_tools = bool(options is not None and options.tools)
        final_parts: List[Any] = []
        mode = self.thinking_mode(model, thinking)
        retried = False
        while True:
            params = self.build_params(model, messages, options, mode, thinking.effort)
            prompt_chars = _char_count(normalize_messages(messages))
            started = time.perf_counter()
            first_token_at: Optional[float] = None
            generated_chars = 0
            input_tokens: Optional[int] = None
            output_tokens: Optional[int] = None
            emitted = truncated = False
            try:
                with self._sdk.messages.stream(**params) as sdk_stream:
                    for event in sdk_stream:
                        etype = getattr(event, "type", "")
                        if etype == "message_start":
                            usage = getattr(event.message, "usage", None)
                            if usage is not None:
                                input_tokens = (
                                    (getattr(usage, "input_tokens", 0) or 0)
                                    + (getattr(usage, "cache_read_input_tokens", 0) or 0)
                                    + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
                                )
                                # akış yarıda kalırsa girdi yine maliyete katılsın
                                yield StreamEvent(usage=Usage(prompt_tokens=input_tokens, partial=True))
                        elif etype == "message_delta":
                            usage = getattr(event, "usage", None)
                            if usage is not None and getattr(usage, "output_tokens", None) is not None:
                                output_tokens = usage.output_tokens
                            stop_reason = getattr(getattr(event, "delta", None), "stop_reason", None)
                            truncated = stop_reason in ("max_tokens", "model_context_window_exceeded")
                        elif etype == "content_block_start":  # düşünme ve araç çağrısı da üretimdir
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                        elif etype == "content_block_delta":
                            delta = event.delta
                            dtype = getattr(delta, "type", "")
                            text = getattr(delta, "text", "") if dtype == "text_delta" else ""
                            if dtype == "input_json_delta" and not has_tools:  # zorunlu araçla yapılandırılmış çıktı
                                text = getattr(delta, "partial_json", "") or ""
                            thought = getattr(delta, "thinking", "") if dtype == "thinking_delta" else ""
                            if (text or thought) and first_token_at is None:
                                first_token_at = time.perf_counter()
                            if thought:
                                generated_chars += len(thought)
                                emitted = True
                                yield StreamEvent(thinking=thought)
                            if text:
                                generated_chars += len(text)
                                emitted = True
                                yield StreamEvent(content=text)
                    if has_tools:
                        final_parts = self._final_parts(sdk_stream.get_final_message())
                break
            except ProviderError:
                raise
            except Exception as exc:
                if mode and not emitted and not retried and self._is_thinking_rejection(exc):
                    mode, retried = ("budget" if mode == "adaptive" else "adaptive"), True
                    continue
                raise self._wrap_error(exc, model) from exc

        if any(isinstance(p, ToolCallPart) for p in final_parts):
            yield StreamEvent(parts=final_parts)
        ended = time.perf_counter()
        first = first_token_at if first_token_at is not None else ended
        estimated = input_tokens is None or output_tokens is None
        yield StreamEvent(usage=Usage(
            prompt_tokens=input_tokens if input_tokens is not None else prompt_chars // 4,
            generation_tokens=output_tokens if output_tokens is not None else generated_chars // 4,
            total_sec=ended - started,
            load_sec=0.0,
            prompt_sec=first - started,
            eval_sec=ended - first,
            raw={"provider": self.name, "estimated": estimated},
        ), truncated=truncated)

    def _is_thinking_rejection(self, exc: Exception) -> bool:
        return isinstance(exc, self._anthropic.BadRequestError) and "thinking" in str(exc).lower()

    def _wrap_error(self, exc: Exception, model: str) -> ProviderError:
        anthropic = self._anthropic
        if isinstance(exc, anthropic.APITimeoutError):
            return ProviderTimeout(t("provider.timeout", tag="[anthropic]"))
        if isinstance(exc, anthropic.APIConnectionError):
            return ProviderConnectionError(t("provider.connection", tag="[anthropic]", target="api.anthropic.com"))
        if isinstance(exc, anthropic.APIStatusError):
            return _http_error("[anthropic]", exc.status_code, getattr(exc, "message", None) or str(exc), model, _retry_after(exc))
        return ProviderError(t("provider.unexpected", tag="[anthropic]", error=exc))


# ── Gemini ────────────────────────────────────────────────────────────────────
GEMINI_EFFORT_BUDGETS = {"low": 1024, "medium": 8192, "high": 24576}  # Gemini 2.5 için yaklaşık token bütçeleri
_GEMINI_GEN_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")


def gemini_generation(model: str) -> Optional[Tuple[int, int]]:
    found = _GEMINI_GEN_RE.search(model.lower())
    return (int(found.group(1)), int(found.group(2) or 0)) if found else None


class GeminiProvider(Provider):
    """Google Gemini (google-genai SDK, akışlı).

    Düşünme: enabled=True -> include_thoughts (düşünce özetleri thought=True parçalarında gelir). effort ->
    Gemini 3+ için thinking_level, 2.5 için thinking_budget (ikisi aynı istekte gönderilmez). enabled=False/None ->
    include_thoughts gönderilmez (modern modellerde düşünme varsayılan olarak açık, kapatılamayabilir).
    Ceza parametreleri bazı Gemini modellerinde 400 verdiği için hiç gönderilmez.
    """
    name = "gemini"

    def __init__(self, settings: Optional[ProviderSettings] = None):
        settings = settings or ProviderSettings()
        if not settings.api_key:
            raise ValueError(t("provider.no_key", provider="gemini", env="GEMINI_API_KEY"))
        try:
            from google import genai
            from google.genai import errors, types
        except ImportError as exc:
            raise ProviderPackageMissing(t("provider.package_missing", package="google-genai", extra="gemini")) from exc
        self._types, self._errors, self._base_url = types, errors, settings.base_url
        http: Dict[str, Any] = {"timeout": int((settings.timeout or DEFAULT_TIMEOUT) * 1000)}  # milisaniye
        if settings.base_url:
            http["base_url"] = settings.base_url
        if "client_args" in types.HttpOptions.model_fields:  # eski SDK'da yok: iptal ilk parçayı bekler
            http["client_args"] = _http_hooks()
        self._sdk = genai.Client(api_key=settings.api_key, http_options=types.HttpOptions(**http))

    def list_models(self) -> List[str]:
        try:
            found = list(self._sdk.models.list(config={"page_size": 1000, "http_options": {"timeout": int(LIST_TIMEOUT * 1000)}}))
        except Exception as exc:
            raise self._wrap_error(exc, "") from exc
        names = [str(m.name).split("/")[-1] for m in found if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])]
        return [name for name in names if not _NOT_CHAT.search(name.lower())]

    def build_request(self, model, messages, options=None, think=None):
        types = self._types
        opts = options if options is not None else GenerationOptions.unset()
        system, rest = split_system(normalize_messages(messages, strict=True, keep_tools=bool(opts.tools)))
        contents = [
            types.Content(role="model" if m.role == "assistant" else "user", parts=[self._to_part(p) for p in m.parts
                                                                                        if not isinstance(p, ThinkingPart)])
            for m in rest
        ]
        cfg: Dict[str, Any] = {}
        if system:
            cfg["system_instruction"] = system
        if opts.temperature is not None:
            cfg["temperature"] = min(max(float(opts.temperature), 0.0), 2.0)
        if opts.top_p is not None:
            cfg["top_p"] = opts.top_p
        if opts.top_k:
            cfg["top_k"] = opts.top_k
        if opts.max_output_tokens:
            cfg["max_output_tokens"] = opts.max_output_tokens
        if opts.seed is not None:
            cfg["seed"] = opts.seed
        if opts.stop:
            cfg["stop_sequences"] = list(opts.stop)
        thinking = ThinkingOptions.coerce(think)
        thinking_cfg: Dict[str, Any] = {}
        if thinking.enabled is True:
            thinking_cfg["include_thoughts"] = True
        if thinking.effort:
            family = gemini_generation(model)
            if family is not None and family[0] >= 3:  # Gemini 3+: seviye (thinking_budget ile birlikte gönderilemez)
                thinking_cfg["thinking_level"] = getattr(types.ThinkingLevel, thinking.effort.upper())
            elif family is not None and family >= (2, 5):  # Gemini 2.5: token bütçesi
                thinking_cfg["thinking_budget"] = GEMINI_EFFORT_BUDGETS[thinking.effort]
        if thinking_cfg:
            cfg["thinking_config"] = types.ThinkingConfig(**thinking_cfg)
        if opts.tools:
            cfg["tools"] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=s.name, description=s.description, parameters_json_schema=dict(s.parameters))
                for s in opts.tools])]
            if opts.tool_choice:
                cfg["tool_config"] = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode=opts.tool_choice.upper()))
        if opts.response_format is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = dict(opts.response_format.schema)
        cfg.update(opts.extra)  # açıkça yazılmış ham GenerateContentConfig alanları
        return contents, types.GenerateContentConfig(**cfg)

    def _to_part(self, part):
        types = self._types
        if isinstance(part, TextPart):
            return types.Part.from_text(text=part.text)
        if isinstance(part, ToolCallPart):
            own_id = None if part.id.startswith("zc_") else part.id
            signature = base64.b64decode(part.signature) if part.signature else None  # Gemini 3+: eksikse 400
            return types.Part(function_call=types.FunctionCall(id=own_id, name=part.name, args=dict(part.arguments)),
                              thought_signature=signature)
        if isinstance(part, ToolResultPart):
            own_id = None if part.call_id.startswith("zc_") else part.call_id
            return types.Part(function_response=types.FunctionResponse(
                id=own_id, name=part.name, response={"error" if part.is_error else "result": part.content}))
        if part.url:
            return types.Part.from_uri(file_uri=part.url, mime_type=part.mime_type)
        return types.Part.from_bytes(data=part.data, mime_type=part.mime_type)

    def stream(self, model, messages, options=None, think=None):
        contents, config = self.build_request(model, messages, options, think)
        prompt_chars = _char_count(normalize_messages(messages, strict=True))
        started = time.perf_counter()
        first_token_at: Optional[float] = None
        generated_chars = 0
        meta = None
        full_text, calls, truncated = "", [], False
        try:
            for chunk in self._sdk.models.generate_content_stream(model=model, contents=contents, config=config):
                if getattr(chunk, "usage_metadata", None) is not None:
                    meta = chunk.usage_metadata
                feedback = getattr(chunk, "prompt_feedback", None)
                if feedback is not None and getattr(feedback, "block_reason", None):
                    raise ProviderBlocked(t("gemini.blocked", reason=feedback.block_reason))
                candidates = getattr(chunk, "candidates", None) or []
                finish = getattr(candidates[0], "finish_reason", None) if candidates else None
                truncated = truncated or getattr(finish, "name", finish) == "MAX_TOKENS"
                content = getattr(candidates[0], "content", None) if candidates else None
                for part in getattr(content, "parts", None) or []:
                    call = getattr(part, "function_call", None)
                    if call is not None:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        signature = getattr(part, "thought_signature", None)
                        calls.append(ToolCallPart(
                            call.id or _new_call_id(), call.name, dict(call.args or {}),
                            signature=base64.b64encode(signature).decode("ascii") if signature else None))
                        continue
                    text = getattr(part, "text", None)
                    if not text:
                        continue
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    generated_chars += len(text)
                    if getattr(part, "thought", False):
                        yield StreamEvent(thinking=text)
                    else:
                        full_text += text
                        yield StreamEvent(content=text)
            if calls:
                yield StreamEvent(parts=_assistant_parts("", full_text, calls, self.name))
        except ProviderError:
            raise
        except Exception as exc:
            raise self._wrap_error(exc, model) from exc

        ended = time.perf_counter()
        first = first_token_at if first_token_at is not None else ended
        prompt_tokens = getattr(meta, "prompt_token_count", None)
        candidate_tokens = getattr(meta, "candidates_token_count", None)
        thought_tokens = getattr(meta, "thoughts_token_count", None) or 0
        estimated = prompt_tokens is None or candidate_tokens is None
        yield StreamEvent(usage=Usage(
            prompt_tokens=prompt_tokens if prompt_tokens is not None else prompt_chars // 4,
            generation_tokens=(candidate_tokens + thought_tokens) if candidate_tokens is not None else generated_chars // 4,
            total_sec=ended - started,
            load_sec=0.0,
            prompt_sec=first - started,
            eval_sec=ended - first,
            raw={"provider": self.name, "estimated": estimated},
        ), truncated=truncated)

    def _wrap_error(self, exc: Exception, model: str) -> ProviderError:
        if isinstance(exc, self._errors.APIError):
            status, detail = getattr(exc, "code", 0) or 0, getattr(exc, "message", None) or str(exc)
            if status == 404 and self._base_url:  # yanlış adres de 404 verir: nereye gidildiği görünsün
                detail = f"{detail} (GEMINI_BASE_URL: {self._base_url})"
            return _http_error("[gemini]", status, detail, model, _retry_after(exc))
        name = type(exc).__name__
        if "Timeout" in name:
            return ProviderTimeout(t("provider.timeout", tag="[gemini]"))
        if type(exc).__module__.startswith(("httpx", "httpcore")):
            return ProviderConnectionError(t("provider.connection", tag="[gemini]", target="generativelanguage.googleapis.com"))
        return ProviderError(t("provider.unexpected", tag="[gemini]", error=exc))



# ── Ayarlardan (cfg) sağlayıcı girdileri: anahtar/adres, üretim seçenekleri, düşünme ─────────────────────────
def _env_api_key(name: str) -> Optional[str]:
    """Config'te anahtar yoksa ortam değişkeni: <AD>_API_KEY (gemini için GOOGLE_API_KEY de)."""
    candidates = [f"{name.upper()}_API_KEY"] + (["GOOGLE_API_KEY"] if name == "gemini" else [])
    return next((os.environ[c] for c in candidates if os.environ.get(c)), None)


def _clean_key(key: Any) -> Any:
    """Kopyalarken eklenen boşluk ve tırnakları atar (Windows'ta set AD="..." tırnağı da değere yazar)."""
    return key.strip().strip("\"'").strip() if isinstance(key, str) else key


def _key_hint(key: Optional[str]) -> str:
    """Hangi anahtarın gittiğini tanımaya yetecek kadarı: sk-or-v1…1a2b (73)."""
    key = key or ""
    return f"{key[:9]}…{key[-4:]} ({len(key)})" if len(key) >= 24 else f"({len(key)})"


def provider_settings(cfg: Config, name: str) -> ProviderSettings:
    """API anahtarı ve base_url: cfg.provider.api_keys / base_urls, yoksa <AD>_API_KEY / <AD>_BASE_URL."""
    api_key = _clean_key(cfg.provider.api_keys.get(name) or _env_api_key(name))
    base_url = cfg.provider.base_urls.get(name) or os.environ.get(f"{name.upper()}_BASE_URL")
    return ProviderSettings(api_key=api_key or None, base_url=base_url or None, timeout=cfg.provider.timeout or None,
                            auto_start=name == "ollama" and cfg.ollama.auto_start)


def default_model(cfg: Config, name: str) -> str:
    """Sağlayıcının varsayılan modeli: cfg.provider.models, yoksa (yalnızca ollama) cihazda yüklü olan; yoksa ""."""
    model = cfg.provider.models.get(name) or ""
    if not model and name == "ollama":
        model = get_provider(name, provider_settings(cfg, name)).default_model()
    return model


def build_options(cfg: Config, provider_name: str, overrides: Optional[Dict[str, Any]] = None) -> GenerationOptions:
    """Etkin GenerationOptions: cfg.gen > (Ollama ise cfg.ollama) > cfg.provider.options[sağlayıcı] > overrides.

    - Ollama dışı sağlayıcılarda presence/frequency penalty 0'dan başlar (Ollama için ayarlanmış değerler taşınmasın).
    - cfg.provider.options içinde ortak alan adları (eski num_predict dahil) alanlara, diğer anahtarlar ham `extra`'ya gider.
    - None olmayan overrides (ör. temperature=0.3) en son uygulanır.
    """
    base = cfg.gen
    fields = {name: getattr(base, name) for name in GenerationOptions.field_names()}
    extra = dict(base.extra)
    if provider_name == "ollama":
        extra.update(cfg.ollama.as_dict())
    else:
        fields["presence_penalty"] = 0.0
        fields["frequency_penalty"] = 0.0
    layers = [dict(cfg.provider.options.get(provider_name) or {}), dict(overrides or {})]
    for layer in layers:
        for key, value in layer.items():
            if value is None:
                continue
            key = FIELD_ALIASES.get(key, key)
            if key in fields:
                fields[key] = tuple(value) if key == "stop" and value else value
            else:
                extra[key] = value  # ortak olmayan, sağlayıcıya özgü ham ayar
    return GenerationOptions(**fields, extra=extra)


def options_to_overrides(options: Any) -> Dict[str, Any]:
    """send(options=...) için: dict ya da GenerationOptions -> yalnızca belirtilen (None olmayan) alanlar."""
    if options is None:
        return {}
    if isinstance(options, GenerationOptions):
        data = {n: getattr(options, n) for n in GenerationOptions.field_names() if getattr(options, n) is not None}
        for name in ("stop", "tools"):  # boş = belirtilmedi
            if not data.get(name):
                data.pop(name, None)
        data.update(dict(options.extra))
        return data
    return dict(options)


def thinking_options(cfg: Config, call_value: Any = None, warn: Optional[Callable[[str], None]] = None) -> ThinkingOptions:
    """Çağrı (bool | "low"/"medium"/"high" | ThinkingOptions) > cfg.thinking (enabled + effort)."""
    if isinstance(call_value, ThinkingOptions):
        return call_value
    if isinstance(call_value, str):  # think_override="high": açık + seviye
        return ThinkingOptions.coerce(call_value)
    enabled = bool(cfg.thinking.enabled if call_value is None else call_value)
    try:
        return ThinkingOptions(enabled=enabled, effort=cfg.thinking.effort or None)
    except ValueError as err:
        if warn is not None:
            warn(t("engine.effort_ignored", error=err))
        return ThinkingOptions(enabled=enabled)

# ── Sağlayıcı kaydı ───────────────────────────────────────────────────────────
# Fabrikalar ProviderSettings alır.
PROVIDER_FACTORIES: Dict[str, Callable[[ProviderSettings], Provider]] = {
    "ollama": lambda settings: OllamaProvider(settings),
    "anthropic": lambda settings: AnthropicProvider(settings),
    "gemini": lambda settings: GeminiProvider(settings),
    **{
        name: (lambda settings, _spec=spec: OpenAICompatibleProvider(_spec, settings))
        for name, spec in OPENAI_COMPAT_SPECS.items()
    },
}
_BUILTIN_FACTORIES = dict(PROVIDER_FACTORIES)
_PROVIDER_CACHE: Dict[Any, Provider] = {}


def register_provider(name: str, factory: Callable[[ProviderSettings], Provider]) -> None:
    """Yeni (ya da test için sahte) sağlayıcı kaydeder; aynı adla önbelleğe alınmış örnekler atılır."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError(t("provider.empty_name"))
    PROVIDER_FACTORIES[key] = factory
    for cache_key in [k for k in _PROVIDER_CACHE if k[0] == key]:
        del _PROVIDER_CACHE[cache_key]


def unregister_provider(name: str) -> None:
    key = (name or "").strip().lower()
    PROVIDER_FACTORIES.pop(key, None)
    for cache_key in [k for k in _PROVIDER_CACHE if k[0] == key]:
        del _PROVIDER_CACHE[cache_key]


def available_providers() -> List[str]:
    return sorted(PROVIDER_FACTORIES)


def provider_needs_key(name: str) -> bool:
    """Sağlayıcı API anahtarı gerektiriyor mu (yerel Ollama ve vLLM gerektirmez)."""
    key = (name or "").strip().lower()
    spec = OPENAI_COMPAT_SPECS.get(key)
    if spec is not None:
        return spec.key_required
    return key in ("anthropic", "gemini")


def runs_locally(cfg: Config, name: str, model: str = "", ask_server: bool = True) -> bool:
    """İstek bu cihazda mı kalır (cfg.local_only ve arayüzün geçiş onayı buna bakar).

    Hazır sağlayıcılarda adrese bakılır, SDK ve anahtar gerekmez. Ollama'nın bulut modelleri yerel sayılmaz; ask_server=True
    bunu sunucuya sorar (gerekirse başlatır), ulaşılamazsa ConnectionError. Eklenen sağlayıcılarda Provider.local.
    """
    key = (name or "").strip().lower()
    settings = provider_settings(cfg, key)
    if key not in _BUILTIN_FACTORIES or PROVIDER_FACTORIES.get(key) is not _BUILTIN_FACTORIES[key]:
        return bool(getattr(get_provider(key, settings), "local", False))
    if key == "ollama":
        host = settings.base_url
        auto_start = settings.auto_start and ask_server
        return ollama_server.with_auto_start(lambda: ollama_server.runs_here(host, model, ask_server), host, auto_start)
    spec = OPENAI_COMPAT_SPECS.get(key)
    return spec is not None and ollama_server.is_local_address(settings.base_url or spec.base_url)


def get_provider(name: str, settings: Optional[ProviderSettings] = None) -> Provider:
    """Ada ve ayarlara göre (önbellekli) sağlayıcı örneği döndürür; bilinmeyen ad ValueError verir."""
    key = (name or "").strip().lower()
    if key not in PROVIDER_FACTORIES:
        raise ValueError(
            t("provider.unsupported", provider=name, available=", ".join(available_providers()))
        )
    settings = settings or ProviderSettings()
    cache_key = (key, settings)
    if cache_key not in _PROVIDER_CACHE:
        _PROVIDER_CACHE[cache_key] = PROVIDER_FACTORIES[key](settings)
    return _PROVIDER_CACHE[cache_key]
