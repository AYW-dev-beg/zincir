"""Yapılandırılmış çıktı: şema -> JSON şeması + doğrulayıcı.

Çekirdek modüldür: proje içinden yalnızca settings (ResponseFormat) import eder.

Desteklenen şema türleri:
    - dataclass sınıfı          -> r.data o sınıfın örneği (bağımlılık gerektirmez)
    - pydantic BaseModel sınıfı -> r.data model örneği (pydantic kuruluysa)
    - JSON şeması (dict)        -> r.data ayrıştırılmış JSON (jsonschema kuruluysa tam doğrulama, değilse temel denetim)
    - str, int, list[X], dict[str, X] gibi tipler -> r.data o tipte değer ({"value": ...} sarmalıyla istenir)

    from dataclasses import dataclass

    @dataclass
    class Fatura:
        firma: str
        toplam: float
        kalemler: list[str]

    r = send(s, "Bu faturayı oku: ...", schema=Fatura)
    r.data.toplam
"""
from __future__ import annotations

import dataclasses
import enum
import json
import re
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .i18n import t
from .prompts import get_prompt
from .settings import ResponseFormat

_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]")


class SchemaValidationError(ValueError):
    """Model çıktısı şemaya uymadı. message modele geri bildirim olarak da gönderilir."""


@dataclass(frozen=True)
class SchemaSpec:
    name: str
    json_schema: Mapping[str, Any]
    validate: Callable[[Any], Any]  # ayrıştırılmış JSON -> r.data (uymazsa SchemaValidationError)
    strict: bool = False
    wrapped: bool = False  # nesne olmayan tipler {"value": ...} ile istenir

    def response_format(self) -> ResponseFormat:
        return ResponseFormat(name=self.name, schema=self.json_schema, strict=self.strict)

    def parse(self, text: str) -> Any:
        """Model metninden r.data üretir; uymazsa SchemaValidationError."""
        raw = extract_json(text, "[" if self.json_schema.get("type") == "array" else "{")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as err:
            raise SchemaValidationError(t("schema.invalid_json", error=err.msg, pos=err.pos)) from err
        if self.wrapped:
            if not isinstance(value, dict) or "value" not in value:
                raise SchemaValidationError(t("schema.wrapped_value"))
            value = value["value"]
        return self.validate(value)

    def instruction(self) -> str:
        return get_prompt("schema", schema=json.dumps(self.json_schema, ensure_ascii=False))


# ── JSON ayıklama ──
_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)\n\s*```", re.DOTALL)


def extract_json(text: str, opening: str = "{") -> str:
    """Model metninden JSON kısmını ayıklar: kod bloğu varsa içi, yoksa dengeli {...}/[...] bloklarından geçerli JSON olup
    `opening` ile başlayan ilki ("Kaynak [1]: {...}" içinde nesne). Öylesi yoksa ilk blok."""
    text = (text or "").strip()
    fenced = _FENCE.search(text)
    if fenced:
        return fenced.group(1).strip()
    blocks = _balanced_blocks(text)
    for block in blocks:
        if block.startswith(opening) and _is_json(block):
            return block
    return blocks[0] if blocks else text


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _balanced_blocks(text: str) -> list[str]:
    """En dıştaki {...}/[...] blokları; sonuncusu kapanmamış olabilir."""
    blocks: list[str] = []
    start, depth, in_str, escape = 0, 0, False, False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch in "{[":
            if depth == 0:
                start = i
            depth += 1
        elif depth == 0:
            continue  # blok dışındaki tırnak ve kapanışlar düz metindir
        elif ch == '"':
            in_str = True
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                blocks.append(text[start:i + 1])
    if depth:
        blocks.append(text[start:])
    return blocks


# ── şema -> SchemaSpec ──
def to_spec(schema: Any, name: str | None = None) -> SchemaSpec:
    if isinstance(schema, SchemaSpec):
        return schema
    if _is_pydantic_model(schema):
        return _pydantic_spec(schema, name)
    if isinstance(schema, Mapping):
        return _dict_spec(dict(schema), name)
    if dataclasses.is_dataclass(schema) and isinstance(schema, type):
        json_schema, strict = _type_schema(schema, set())
        return SchemaSpec(_clean_name(name or schema.__name__), json_schema,
                          lambda value: _convert(schema, value, "$"), strict=strict)
    if _is_type_like(schema):
        inner, strict = _type_schema(schema, set())
        wrapper = {"type": "object", "properties": {"value": inner}, "required": ["value"],
                   "additionalProperties": False}
        return SchemaSpec(_clean_name(name or "value"), wrapper,
                          lambda value: _convert(schema, value, "$"), strict=strict, wrapped=True)
    raise TypeError(t("schema.unsupported", schema=repr(schema)))


def _clean_name(name: str) -> str:
    return (_NAME_RE.sub("_", name) or "response")[:64]


def _is_pydantic_model(obj: Any) -> bool:
    return isinstance(obj, type) and hasattr(obj, "model_json_schema") and hasattr(obj, "model_validate")


def _pydantic_spec(model: Any, name: str | None) -> SchemaSpec:
    def validate(value: Any) -> Any:
        try:
            return model.model_validate(value)
        except Exception as err:  # pydantic.ValidationError
            raise SchemaValidationError(str(err)) from err

    return SchemaSpec(_clean_name(name or model.__name__), model.model_json_schema(), validate, strict=False)


def _dict_spec(schema: dict, name: str | None) -> SchemaSpec:
    def validate(value: Any) -> Any:
        try:
            import jsonschema  # type: ignore
        except ImportError:
            _basic_validate(schema, value, "$")
            return value
        try:
            jsonschema.validate(value, schema)
        except jsonschema.ValidationError as err:
            path = "$" + "".join(f"[{p!r}]" for p in err.absolute_path)
            raise SchemaValidationError(f"{path}: {err.message}") from err
        return value

    wrapped = schema.get("type") not in (None, "object")
    json_schema = schema
    if wrapped:  # yerel yapılandırılmış çıktı çoğu sağlayıcıda kök nesne ister
        json_schema = {"type": "object", "properties": {"value": schema}, "required": ["value"],
                       "additionalProperties": False}
    return SchemaSpec(_clean_name(name or schema.get("title") or "response"), json_schema, validate, wrapped=wrapped)


_JSON_TYPES = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
    "array": (list,), "object": (dict,), "null": (type(None),),
}


def _basic_validate(schema: Mapping, value: Any, path: str) -> None:
    """jsonschema yokken temel denetim: type, enum, required, properties, items."""
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else ([kind] if kind else [])
    if kinds:
        ok = any(isinstance(value, _JSON_TYPES.get(k, object)) and not (k in ("integer", "number") and isinstance(value, bool))
                 for k in kinds)
        if not ok:
            raise SchemaValidationError(t("schema.expected", path=path, expected="/".join(kinds), got=type(value).__name__))
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaValidationError(t("schema.enum", path=path, options=schema["enum"]))
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaValidationError(t("schema.missing_field", path=path, field=key))
        for key, sub in (schema.get("properties") or {}).items():
            if key in value and isinstance(sub, Mapping):
                _basic_validate(sub, value[key], f"{path}.{key}")
    if isinstance(value, list) and isinstance(schema.get("items"), Mapping):
        for i, item in enumerate(value):
            _basic_validate(schema["items"], item, f"{path}[{i}]")


# ── Python tipleri -> JSON şeması ──
def _is_type_like(obj: Any) -> bool:
    return isinstance(obj, type) or typing.get_origin(obj) is not None or obj is typing.Any


def _type_schema(tp: Any, seen: set) -> tuple[dict, bool]:
    """(JSON şeması, OpenAI strict uyumlu mu). Strict: tüm alanlar zorunlu, ek alan yok."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp is typing.Any:
        return {}, False
    if tp is type(None):
        return {"type": "null"}, True
    if tp is str:
        return {"type": "string"}, True
    if tp is bool:
        return {"type": "boolean"}, True
    if tp is int:
        return {"type": "integer"}, True
    if tp is float:
        return {"type": "number"}, True
    if origin is typing.Literal:
        return {"enum": list(args)}, True
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return {"enum": [m.value for m in tp]}, True
    if origin in (typing.Union, types.UnionType):
        subs = [_type_schema(a, seen) for a in args]
        return {"anyOf": [s for s, _ in subs]}, all(ok for _, ok in subs)
    if origin in (list, set, frozenset, tuple) or tp in (list, set, frozenset, tuple):
        if origin is tuple and args and not (len(args) == 2 and args[1] is Ellipsis):
            items = [_type_schema(a, seen) for a in args]
            return ({"type": "array", "prefixItems": [s for s, _ in items], "minItems": len(args),
                     "maxItems": len(args)}, False)
        item = args[0] if args else typing.Any
        sub, ok = _type_schema(item, seen)
        return {"type": "array", "items": sub}, ok
    if origin is dict or tp is dict:
        sub, _ = _type_schema(args[1] if len(args) == 2 else typing.Any, seen)
        return {"type": "object", "additionalProperties": sub}, False
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        if tp in seen:
            raise TypeError(t("schema.recursive", name=tp.__name__))
        seen = seen | {tp}
        hints = typing.get_type_hints(tp)
        props, required, strict = {}, [], True
        for f in dataclasses.fields(tp):
            sub, ok = _type_schema(hints.get(f.name, typing.Any), seen)
            props[f.name] = sub
            strict = strict and ok
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                required.append(f.name)
            else:
                strict = False  # strict modda varsayılanlı (isteğe bağlı) alan yok
        schema = {"type": "object", "title": tp.__name__, "properties": props, "required": required,
                  "additionalProperties": False}
        if tp.__doc__ and not tp.__doc__.startswith(f"{tp.__name__}("):
            schema["description"] = tp.__doc__.strip()
        return schema, strict
    raise TypeError(t("schema.untranslatable", type=repr(tp)))


def schema_for_type(tp: Any) -> dict:
    """Python tipinin JSON şeması (araç parametreleri için)."""
    return _type_schema(tp, set())[0]


def convert_value(tp: Any, value: Any, path: str) -> Any:
    """JSON değerini tipe çevirir/doğrular; uymazsa SchemaValidationError."""
    return _convert(tp, value, path)


def validate_json(schema: Mapping[str, Any], value: Any) -> Any:
    """Değeri JSON şemasına göre doğrular (jsonschema kuruluysa tam, değilse temel denetim)."""
    return _dict_spec({"type": "object", **schema}, None).validate(value)


def _type_name(tp: Any) -> str:
    return getattr(tp, "__name__", None) or str(tp).replace("typing.", "")


def _convert(tp: Any, value: Any, path: str) -> Any:
    """Ayrıştırılmış JSON değerini tipe çevirir/doğrular; uymazsa yol bilgisiyle SchemaValidationError."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    fail = lambda expected: SchemaValidationError(  # noqa: E731
        t("schema.expected_value", path=path, expected=t(expected) if expected.startswith("type.") else expected,
          got=type(value).__name__, value=json.dumps(value, ensure_ascii=False)[:60])
    )
    if tp is typing.Any:
        return value
    if tp is type(None):
        if value is not None:
            raise fail("null")
        return None
    if tp is str:
        if not isinstance(value, str):
            raise fail("type.string")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise fail("type.boolean")
        return value
    if tp is int:
        if isinstance(value, bool) or not (isinstance(value, int) or (isinstance(value, float) and value.is_integer())):
            raise fail("type.integer")
        return int(value)
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise fail("type.number")
        return float(value)
    if origin is typing.Literal:
        if value not in args:
            raise SchemaValidationError(t("schema.enum_got", path=path, options=list(args), got=repr(value)))
        return value
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        try:
            return tp(value)
        except ValueError:
            raise SchemaValidationError(t("schema.enum_got", path=path, options=[m.value for m in tp], got=repr(value)))
    if origin in (typing.Union, types.UnionType):
        errors = []
        for option in args:
            try:
                return _convert(option, value, path)
            except SchemaValidationError as err:
                errors.append(str(err))
        raise SchemaValidationError(t("schema.no_option", path=path, options=" | ".join(_type_name(a) for a in args)))
    if origin in (list, set, frozenset, tuple) or tp in (list, set, frozenset, tuple):
        if not isinstance(value, list):
            raise fail("type.array")
        container = origin or tp
        if container is tuple and args and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                raise SchemaValidationError(t("schema.tuple_length", path=path, expected=len(args), got=len(value)))
            return tuple(_convert(a, v, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, value)))
        item = args[0] if args else typing.Any
        items = [_convert(item, v, f"{path}[{i}]") for i, v in enumerate(value)]
        return items if container is list else container(items)
    if origin is dict or tp is dict:
        if not isinstance(value, dict):
            raise fail("type.object")
        sub = args[1] if len(args) == 2 else typing.Any
        return {str(k): _convert(sub, v, f"{path}.{k}") for k, v in value.items()}
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        if not isinstance(value, dict):
            raise fail(t("type.named_object", name=tp.__name__))
        hints = typing.get_type_hints(tp)
        names = {f.name for f in dataclasses.fields(tp)}
        unknown = set(value) - names
        if unknown:
            raise SchemaValidationError(t("schema.unknown_fields", path=path, fields=", ".join(sorted(unknown))))
        kwargs = {}
        for f in dataclasses.fields(tp):
            if f.name in value:
                kwargs[f.name] = _convert(hints.get(f.name, typing.Any), value[f.name], f"{path}.{f.name}")
            elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise SchemaValidationError(t("schema.missing_field", path=path, field=f.name))
        try:
            return tp(**kwargs)
        except Exception as err:  # __post_init__ doğrulaması
            raise SchemaValidationError(f"{path}: {err}") from err
    raise SchemaValidationError(t("schema.unsupported_type", path=path, type=repr(tp)))


def enforce(spec: SchemaSpec, text: str, retries: int, repair, *, cancelled=lambda: False, on_retry=None):
    """(metin, data, hata). Uymazsa repair(son_metin, hata) -> yeni metin ile en fazla `retries` kez düzeltme
    ister. repair modele hatayı bildirip yeniden üretir (engine verir); on_retry(hata, deneme) bilgilendirme içindir."""
    attempt = 0
    while True:
        try:
            return text, spec.parse(text), None
        except SchemaValidationError as err:
            if attempt >= max(int(retries), 0) or cancelled():
                return text, None, err
            attempt += 1
            if on_retry is not None:
                on_retry(err, attempt)
            text = repair(text, err)


__all__ = ["SchemaSpec", "SchemaValidationError", "to_spec", "extract_json", "enforce", "schema_for_type", "convert_value", "validate_json"]
