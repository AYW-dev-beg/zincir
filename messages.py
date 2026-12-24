"""Mesaj modeli: rol + içerik parçaları (content parts).

Çekirdek modüldür (settings gibi): proje içinden hiçbir şey import etmez, herkes import edebilir.

    from zincir.messages import Message, TextPart, ImagePart

    msg = Message("user", [TextPart("Bu görselde ne var?"), ImagePart.from_path("kedi.png")])
    msg.text            # "Bu görselde ne var?"
    Message.of("assistant", "Bir kedi.")

Parçalar:
    TextPart        düz metin
    ImagePart       görsel girdi (bayt ya da URL)
    ToolCallPart    modelin araç çağrısı (native tool calling için; adaptörler şimdilik metne çevirir)
    ToolResultPart  aracın sonucu (aynı şekilde)
    ThinkingPart    düşünme metni; `signature`/`provider` sağlayıcıya özel opak veridir (ör. Anthropic'in düşünme
                    bloğunu araç çağrılarında imzasıyla geri göndermek gerekir)

Kalıcı biçim (to_dict/from_dict): yalnızca metin içeren mesajlar eski biçimde {"role", "content"} yazılır;
başka parça varsa {"role", "parts": [...]}. Eski {"role", "content"} sözlükleri her yerde kabul edilir.
"""
from __future__ import annotations

from .i18n import t

import datetime
import base64
import mimetypes
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping, Union

Role = Literal["system", "user", "assistant", "tool"]
ROLES = ("system", "user", "assistant", "tool")


@dataclass(frozen=True)
class TextPart:
    text: str
    type: Literal["text"] = field(default="text", init=False, repr=False)


@dataclass(frozen=True)
class ImagePart:
    """Görsel girdi. data (ham bayt) ya da url'den biri verilmelidir."""
    data: bytes | None = field(default=None, repr=False)
    url: str | None = None
    mime_type: str = "image/png"
    type: Literal["image"] = field(default="image", init=False, repr=False)

    def __post_init__(self) -> None:
        if (self.data is None) == (self.url is None):
            raise ValueError(t("msg.image_source"))
        if not str(self.mime_type).startswith("image/"):
            raise ValueError(t("msg.not_image", mime=self.mime_type))

    @classmethod
    def from_path(cls, path: str | os.PathLike, mime_type: str | None = None) -> ImagePart:
        guessed = mime_type or mimetypes.guess_type(str(path))[0] or "image/png"
        with open(path, "rb") as fh:
            return cls(data=fh.read(), mime_type=guessed)

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: str = "image/png") -> ImagePart:
        return cls(data=bytes(data), mime_type=mime_type)

    @classmethod
    def from_url(cls, url: str, mime_type: str | None = None) -> ImagePart:
        return cls(url=url, mime_type=mime_type or mimetypes.guess_type(url)[0] or "image/png")

    def base64(self) -> str:
        if self.data is None:
            raise ValueError(t("msg.url_no_bytes"))
        return base64.b64encode(self.data).decode("ascii")

    def data_url(self) -> str:
        """URL varsa o, yoksa data:<mime>;base64,... biçimi."""
        return self.url or f"data:{self.mime_type};base64,{self.base64()}"


@dataclass(frozen=True)
class ToolCallPart:
    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    signature: str | None = field(default=None, repr=False)  # Gemini thought_signature (base64); aynen geri gönderilir
    type: Literal["tool_call"] = field(default="tool_call", init=False, repr=False)


@dataclass(frozen=True)
class ToolResultPart:
    call_id: str
    content: str
    name: str | None = None
    is_error: bool = False
    type: Literal["tool_result"] = field(default="tool_result", init=False, repr=False)


@dataclass(frozen=True)
class ThinkingPart:
    text: str
    signature: str | None = field(default=None, repr=False)
    provider: str | None = None
    type: Literal["thinking"] = field(default="thinking", init=False, repr=False)


# Model geçersiz JSON argüman ürettiyse arguments = {INVALID_ARGUMENTS: ham metin} (araç çalışmaz, model uyarılır)
INVALID_ARGUMENTS = "__invalid_json__"

Part = Union[TextPart, ImagePart, ToolCallPart, ToolResultPart, ThinkingPart]
PART_TYPES = (TextPart, ImagePart, ToolCallPart, ToolResultPart, ThinkingPart)


@dataclass
class Message:
    role: str
    parts: list[Part] = field(default_factory=list)
    time: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # provider, model, kind ("summary", "code_result"...)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(t("msg.bad_role", role=repr(self.role), expected=", ".join(ROLES)))
        self.parts = [coerce_part(p) for p in self.parts]

    @classmethod
    def of(cls, role: str, text: str, **kwargs: Any) -> Message:
        """Tek metin parçalı mesaj."""
        return cls(role, [TextPart(text)] if text else [], **kwargs)

    # ── okuma ──
    @property
    def text(self) -> str:
        """Metin parçalarının birleşimi (düşünme ve görsel parçaları hariç)."""
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))

    @property
    def images(self) -> list[ImagePart]:
        return [p for p in self.parts if isinstance(p, ImagePart)]

    @property
    def is_text_only(self) -> bool:
        return all(isinstance(p, TextPart) for p in self.parts)

    def is_empty(self) -> bool:
        return not any(not isinstance(p, TextPart) or p.text.strip() for p in self.parts)

    def replace_text(self, text: str) -> Message:
        """Metin parçaları yerine tek bir metin parçası (başta); diğer parçalar korunur."""
        others = [p for p in self.parts if not isinstance(p, TextPart)]
        return Message(self.role, ([TextPart(text)] if text else []) + others, time=self.time, meta=dict(self.meta))

    # ── kalıcı biçim ──
    def to_dict(self, *, with_time: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role}
        if self.is_text_only:
            data["content"] = self.text
        else:
            data["parts"] = [part_to_dict(p) for p in self.parts]
        if with_time and self.time:
            data["time"] = self.time
        if self.meta:
            data["meta"] = dict(self.meta)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        if "parts" in data and data["parts"] is not None:
            parts = [part_from_dict(p) for p in data["parts"]]
        else:
            content = data.get("content")
            parts = [TextPart(content if isinstance(content, str) else str(content))] if content else []
        return cls(str(data.get("role")), parts, time=data.get("time"), meta=dict(data.get("meta") or {}))


# ── dönüştürücüler ──
def coerce_part(value: Any) -> Part:
    if isinstance(value, PART_TYPES):
        return value
    if isinstance(value, str):
        return TextPart(value)
    if isinstance(value, Mapping):
        return part_from_dict(value)
    raise TypeError(t("msg.bad_part", type=type(value).__name__))


def now_str() -> str:
    """Yerel saatle zaman damgası (sağlayıcılara GİTMEZ: adaptörler yalnızca rol ve parçaları gönderir)."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def to_message(value: Any, role: str = "user") -> Message:
    """str | Message | parça | parça listesi | {"role", "content"/"parts"} -> Message."""
    if isinstance(value, Message):
        return value
    if isinstance(value, str):
        return Message.of(role, value)
    if isinstance(value, Mapping):
        return Message.from_dict({"role": role, **value})
    if isinstance(value, PART_TYPES):
        return Message(role, [value])
    if isinstance(value, Iterable):
        return Message(role, list(value))
    raise TypeError(t("msg.bad_message", type=type(value).__name__))


def as_messages(items: Iterable[Any]) -> list[Message]:
    """Message ya da eski {"role", "content"} sözlüklerinden oluşan listeyi Message listesine çevirir."""
    return [to_message(m, role=(m.get("role") if isinstance(m, Mapping) else "user") or "user") for m in items or []]


def part_to_dict(part: Part) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, ImagePart):
        data = {"type": "image", "mime_type": part.mime_type}
        if part.url:
            data["url"] = part.url
        else:
            data["data"] = part.base64()
        return data
    if isinstance(part, ToolCallPart):
        return {"type": "tool_call", "id": part.id, "name": part.name, "arguments": dict(part.arguments),
                **({"signature": part.signature} if part.signature else {})}
    if isinstance(part, ToolResultPart):
        return {"type": "tool_result", "call_id": part.call_id, "content": part.content,
                "name": part.name, "is_error": part.is_error}
    if isinstance(part, ThinkingPart):
        return {"type": "thinking", "text": part.text, "signature": part.signature, "provider": part.provider}
    raise TypeError(t("msg.unknown_part", part=repr(part)))


def part_from_dict(data: Mapping[str, Any]) -> Part:
    kind = data.get("type", "text")
    if kind == "text":
        return TextPart(str(data.get("text", "")))
    if kind == "image":
        mime = data.get("mime_type") or "image/png"
        if data.get("url"):
            return ImagePart(url=data["url"], mime_type=mime)
        return ImagePart(data=base64.b64decode(data["data"]), mime_type=mime)
    if kind == "tool_call":
        return ToolCallPart(id=str(data["id"]), name=str(data["name"]), arguments=dict(data.get("arguments") or {}),
                            signature=data.get("signature"))
    if kind == "tool_result":
        return ToolResultPart(call_id=str(data["call_id"]), content=str(data.get("content", "")),
                              name=data.get("name"), is_error=bool(data.get("is_error")))
    if kind == "thinking":
        return ThinkingPart(text=str(data.get("text", "")), signature=data.get("signature"), provider=data.get("provider"))
    raise ValueError(t("msg.unknown_part_type", kind=repr(kind)))


def part_as_text(part: Part) -> str:
    """Parçayı metin olarak (native desteklemeyen adaptörler ve dökümler için)."""
    if isinstance(part, TextPart):
        return part.text
    if isinstance(part, ImagePart):
        return t("msg.image_placeholder")
    if isinstance(part, ToolCallPart):
        return t("msg.tool_call", name=part.name, args=dict(part.arguments), id=part.id)
    if isinstance(part, ToolResultPart):
        return t("msg.tool_error" if part.is_error else "msg.tool_result", name=part.name or part.call_id, content=part.content)
    if isinstance(part, ThinkingPart):
        return ""
    return str(part)


__all__ = [
    "Role", "Message", "Part", "TextPart", "ImagePart", "ToolCallPart", "ToolResultPart", "ThinkingPart",
    "to_message", "as_messages", "coerce_part", "part_to_dict", "part_from_dict", "part_as_text",
]
