"""Test yardımcıları: ağ ya da model olmadan iş akışlarını test etmek için sahte sağlayıcı.

    from zincir.testing import FakeProvider, use_fake_provider

    fake = FakeProvider(["ilk cevap", "ikinci cevap"])
    with use_fake_provider(fake):
        s = new_session(provider="fake", model="fake-model")
        assert send(s, "selam", use_rag=False).text == "ilk cevap"
    assert fake.calls[0].messages[-1].text == "selam"
"""
from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Union

from .providers import PROVIDER_FACTORIES, Provider, StreamEvent, Usage, register_provider, unregister_provider
from .settings import GenerationOptions, ThinkingOptions
from .messages import Message, TextPart, ToolCallPart, as_messages

FAKE_PROVIDER_NAME = "fake"


@dataclass
class Reply:
    """Tek bir senaryolu cevap.

    text       : cevap metni (parçalara bölünerek akıtılır)
    thinking   : önce akıtılacak düşünme metni
    error      : verilirse akış başlamadan (ya da raise_after parçadan sonra) fırlatılır
    raise_after: error'ı kaç içerik parçasından sonra fırlatacağı (None = hemen)
    usage      : son parçadaki kullanım bilgisi (None -> karakter/4 tahmini)
    chunk_size : akış parça boyutu (karakter)
    delay      : her parçadan önce bekleme (sn) — iptal/eşzamanlılık testleri için
    truncated  : cevap token sınırında kesilmiş gibi bitsin
    hook       : hook(n) her içerik parçasından (n = 0, 1, ...) önce çağrılır
    """
    text: str = ""
    thinking: str = ""
    error: BaseException | None = None
    raise_after: int | None = None
    usage: Usage | None = None
    chunk_size: int = 4
    delay: float = 0.0
    hook: Callable[[int], None] | None = None
    tool_calls: list = field(default_factory=list)  # [("işlev_adı", {"arg": 1}), ...]: model bu araçları ister
    truncated: bool = False


def sample_for_schema(schema: Any, root: Any = None) -> Any:
    """JSON şemasına uyan basit örnek değer (testler ve örnekler için; $defs/$ref, anyOf, enum desteklenir)."""
    root = root if root is not None else schema
    if not isinstance(schema, dict):
        return None
    if "$ref" in schema:
        target: Any = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            target = target.get(part, {}) if isinstance(target, dict) else {}
        return sample_for_schema(target, root)
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = [o for o in schema[key] if o.get("type") != "null"] or schema[key]
            return sample_for_schema(options[0], root)
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "null")
    if kind == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        return {k: sample_for_schema(v, root) for k, v in props.items()}
    if kind == "array":
        items = schema.get("prefixItems")
        if items:
            return [sample_for_schema(i, root) for i in items]
        return [sample_for_schema(schema.get("items") or {"type": "string"}, root)]
    return {"string": "örnek", "integer": 1, "number": 1.0, "boolean": True, "null": None}.get(kind, "örnek")


@dataclass
class Call:
    model: str
    messages: list[Message]
    options: GenerationOptions | None
    think: ThinkingOptions | bool | None


Script = Union[str, Reply, BaseException]


@dataclass
class FakeProvider(Provider):
    """Senaryolu cevaplar veren sağlayıcı. Senaryo biterse `default` (varsayılan "ok") döner.

    replies: str | Reply | istisna listesi, ya da callable(Call) -> str | Reply | istisna | None (None: varsayılan)
    """
    replies: Union[Iterable[Script], Callable[[Call], Script]] = field(default_factory=list)
    default: Script = "ok"
    auto_json: bool = True  # kuyruk boşken şema istenirse şemaya uyan örnek JSON döndür
    name: str = FAKE_PROVIDER_NAME
    can_disable_thinking: bool = True
    local: bool = True  # False: bulut sağlayıcısı gibi (local_only engeller)
    calls: list[Call] = field(default_factory=list)
    unloaded: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._queue = None if callable(self.replies) else list(self.replies)

    def _next(self, call: Call) -> Reply:
        item = None
        if self._queue is None:
            item = self.replies(call)  # type: ignore[operator]  # None -> varsayılan davranış
        elif self._queue:
            item = self._queue.pop(0)
        if item is None:
            fmt = getattr(call.options, "response_format", None)
            # senaryo bitti ve şema isteniyorsa: şemaya uyan örnek JSON (auto_json=True)
            item = json.dumps(sample_for_schema(fmt.schema), ensure_ascii=False) if (fmt and self.auto_json) else self.default
        if isinstance(item, BaseException):
            return Reply(error=item)
        if isinstance(item, str):
            return Reply(text=item)
        return item

    def stream(self, model, messages, options=None, think=None) -> Iterator[StreamEvent]:
        call = Call(model=model, messages=as_messages(messages), options=options, think=think)
        self.calls.append(call)
        reply = self._next(call)
        if reply.error is not None and reply.raise_after is None:
            raise reply.error
        size = max(1, reply.chunk_size)
        for i in range(0, len(reply.thinking), size):
            yield StreamEvent(thinking=reply.thinking[i:i + size])
        for n, i in enumerate(range(0, len(reply.text), size)):
            if reply.error is not None and n == reply.raise_after:
                raise reply.error
            if reply.hook is not None:
                reply.hook(n)
            if reply.delay:
                time.sleep(reply.delay)
            yield StreamEvent(content=reply.text[i:i + size])
        if reply.error is not None:
            raise reply.error
        if reply.tool_calls:
            calls = [ToolCallPart(f"call_{len(self.calls)}_{n}", name, args) for n, (name, args) in enumerate(reply.tool_calls)]
            yield StreamEvent(parts=([TextPart(reply.text)] if reply.text else []) + calls)
        prompt_chars = sum(len(m.text) for m in call.messages)
        yield StreamEvent(usage=reply.usage or Usage(
            prompt_tokens=prompt_chars // 4,
            generation_tokens=len(reply.text) // 4,
            total_sec=0.01, eval_sec=0.01,
        ), truncated=reply.truncated)

    def unload(self, model: str) -> None:
        self.unloaded.append(model)


@contextlib.contextmanager
def use_fake_provider(fake: FakeProvider | None = None, name: str = FAKE_PROVIDER_NAME):
    """Sahte sağlayıcıyı `name` adıyla kaydeder; çıkışta eski hâline döner (name="openai" gerçek adaptörü örtebilir)."""
    fake = fake or FakeProvider()
    fake.name = name
    previous = PROVIDER_FACTORIES.get(name)
    register_provider(name, lambda settings: fake)
    try:
        yield fake
    finally:
        unregister_provider(name)
        if previous is not None:
            register_provider(name, previous)


class HashEmbedder:
    """Ağsız, belirlenimci gömücü (testler ve çevrimdışı denemeler için): sözcük karma torbası.
    Anlamsal benzerlik YAKALAMAZ; yalnızca ortak sözcükleri olan metinler benzer çıkar."""
    suggested_min_score = 0.2

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash:{dim}"
        self.calls: list[tuple[str, int]] = []  # (kind, metin sayısı)

    def embed(self, texts, kind="document"):
        import hashlib
        import math
        import re

        self.calls.append((kind, len(texts)))
        out = []
        for text in texts:
            vector = [0.0] * self.dim
            lowered = text.replace("İ", "i").replace("I", "ı").lower()  # Türkçe küçük harf
            for word in re.findall(r"\w+", lowered):
                digest = hashlib.md5(word[:5].encode("utf-8")).digest()
                vector[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            out.append([v / norm for v in vector])
        return out
