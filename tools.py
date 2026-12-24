"""Araçlar (tool calling): Python işlevlerini modele tanıtma ve modelin istediği çağrıları çalıştırma.

    def hava(sehir: str, gun: int = 0) -> dict:
        \"\"\"Bir şehrin hava durumunu verir. gun: 0 = bugün.\"\"\"
        ...

    r = send(s, "Yarın Ankara'da şemsiye gerekir mi?", tools=[hava])
    r.text; r.tool_runs       # son cevap; çalışan araçlar (ToolRun)

Şema imzadan (tip ipuçları), açıklama docstring'den gelir. Elle tanımlamak için Tool(işlev, name=..., parameters=...).
Onay: approve=callable(çağrı) -> bool her çağrıdan önce sorulur (çağrı.name, çağrı.arguments). Güvenilmeyen turda
(trusted=False ya da bağlamda güvenilmeyen içerik) approve verilmediyse hiçbir araç çalışmaz. Ayarlar: cfg.tools.

Araç hatası turu düşürmez: hata metni modele sonuç olarak gider. Engine yalnızca ToolRunner.run'ı çağırır.
"""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import inspect
import json
import re
import threading
import time
import typing
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from . import tracing
from .context import CallContext
from .events import ToolCalled, ToolFinished
from .i18n import t
from .messages import INVALID_ARGUMENTS, ToolCallPart, ToolResultPart
from .prompts import get_prompt
from .settings import ToolsConfig, ToolSpec
from .structured import SchemaValidationError, convert_value, schema_for_type, validate_json

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _ascii_name(name: str) -> str:
    """Sağlayıcılar araç adında yalnızca ASCII kabul eder: sipariş_bul -> siparis_bul."""
    text = unicodedata.normalize("NFKD", name.replace("ı", "i"))
    return re.sub(r"[^A-Za-z0-9_-]", "", "".join(c for c in text if not unicodedata.combining(c)))[:64]


@dataclass(frozen=True)
class Tool:
    """Modele tanıtılan işlev. parameters verilmezse imzadan çıkarılır; verilirse (JSON şeması) argümanlar ona göre
    denetlenip olduğu gibi geçirilir."""
    function: Callable[..., Any]
    name: str = ""
    description: str = ""
    parameters: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise TypeError(t("tool.not_callable", value=repr(self.function)))
        name = self.name or _ascii_name(getattr(self.function, "__name__", type(self.function).__name__))
        if not _NAME.fullmatch(name):
            raise ValueError(t("tool.bad_name", name=name or repr(self.function)))
        hints = {} if self.parameters is not None else _signature(self.function, name)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "description", self.description or inspect.getdoc(self.function) or name)
        object.__setattr__(self, "_params", hints)
        if self.parameters is None:
            object.__setattr__(self, "parameters", _schema(hints))

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters or {})

    def bind(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Modelin verdiği argümanları tiplere çevirir; uymazsa SchemaValidationError (metni modele gider)."""
        if INVALID_ARGUMENTS in arguments:
            raise SchemaValidationError(t("tool.invalid_json", raw=str(arguments[INVALID_ARGUMENTS])[:200]))
        params = self._params  # type: ignore[attr-defined]
        if not params:
            if (self.parameters or {}).get("properties") is not None or arguments:
                validate_json(self.parameters or {}, dict(arguments))
            return dict(arguments)
        unknown = sorted(set(arguments) - set(params))
        if unknown:
            raise SchemaValidationError(t("tool.unknown_args", names=", ".join(unknown), expected=", ".join(params)))
        missing = [n for n, (_tp, _desc, required) in params.items() if required and n not in arguments]
        if missing:
            raise SchemaValidationError(t("tool.missing_args", names=", ".join(missing)))
        return {n: convert_value(params[n][0], value, n) for n, value in arguments.items()}


def _signature(function: Callable, tool_name: str) -> dict[str, tuple[Any, str | None, bool]]:
    """ad -> (tip, açıklama | None, zorunlu mu). Açıklama için Annotated[str, "..."] kullanılabilir."""
    target = function if inspect.isroutine(function) else type(function).__call__
    try:
        hints = typing.get_type_hints(target, include_extras=True)
    except Exception:  # çözülemeyen ileri başvuru: tipsiz say
        hints = {}
    out = {}
    for param in inspect.signature(function).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD, param.POSITIONAL_ONLY):
            raise TypeError(t("tool.bad_signature", name=tool_name, param=str(param)))
        tp, note = hints.get(param.name, Any), None
        if typing.get_origin(tp) is typing.Annotated:
            tp, *extras = typing.get_args(tp)
            note = next((e for e in extras if isinstance(e, str)), None)
        out[param.name] = (tp, note, param.default is param.empty)
    return out


def _schema(params: Mapping[str, tuple[Any, str | None, bool]]) -> dict[str, Any]:
    props = {}
    for name, (tp, note, _required) in params.items():
        props[name] = {**schema_for_type(tp), **({"description": note} if note else {})}
    return {"type": "object", "properties": props, "required": [n for n, p in params.items() if p[2]],
            "additionalProperties": False}


@dataclass
class ToolRun:
    """Bir araç çağrısının kaydı (r.tool_runs)."""
    name: str
    arguments: dict[str, Any]
    ok: bool = False
    output: str = ""  # modele giden metin (hata/ret açıklaması dahil)
    value: Any = field(default=None, repr=False)  # işlevin ham dönüş değeri
    blocked_by: str | None = None  # "approve" | "untrusted" | "arguments" | "unknown" | "cancelled" (çalışmadı)
    exception: BaseException | None = field(default=None, repr=False)
    duration: float = 0.0


def to_tools(tools: Iterable[Any] | None) -> dict[str, Tool]:
    """İşlev ya da Tool listesi -> ad: Tool."""
    out: dict[str, Tool] = {}
    if tools is None:
        return out
    for item in ([tools] if callable(tools) or isinstance(tools, Tool) else tools):
        tool = item if isinstance(item, Tool) else Tool(item)
        if tool.name in out:
            raise ValueError(t("tool.duplicate", name=tool.name))
        out[tool.name] = tool
    return out


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    elif callable(getattr(value, "model_dump", None)):  # pydantic
        value = value.model_dump()
    return json.dumps(value, ensure_ascii=False, default=str)


def _call(function: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    """İşlevi çalıştırır; async ise sonucu bekler (çağıran thread'de event loop olsa da)."""
    result = function(**arguments)
    if not inspect.isawaitable(result):
        return result

    async def wait() -> Any:
        return await result

    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(wait())
        except BaseException as err:
            box["error"] = err

    thread = threading.Thread(target=contextvars.copy_context().run, args=(runner,), name="zincir-tool")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


class ToolRunner:
    """Bir turun araçları: çağrıları sırayla çalıştırır, sonuçları modele gidecek parçalara çevirir."""

    def __init__(self, tools: dict[str, Tool], cfg: ToolsConfig, emit: Callable[[str, str], None],
                 approve: Callable[[ToolCallPart], bool] | None = None):
        self.tools, self.cfg, self._emit, self.approve = tools, cfg, emit, approve

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(tool.spec() for tool in self.tools.values())

    def run(self, ctx: CallContext, calls: Iterable[ToolCallPart]) -> list[ToolResultPart]:
        results = []
        for call in calls:
            run = ToolRun(call.name, dict(call.arguments))
            ctx.send(ToolCalled(call.name, dict(call.arguments)))
            started = time.perf_counter()
            attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call.name,
                          "gen_ai.tool.call.id": call.id}
            if tracing.capture_content():
                attributes["gen_ai.tool.call.arguments"] = json.dumps(call.arguments, ensure_ascii=False, default=str)
            with tracing.span(f"execute_tool {call.name}", attributes) as current:
                self._run_one(ctx, call, run)
                tracing.set_attributes(current, {"zincir.tool.ok": run.ok, "zincir.tool.blocked_by": run.blocked_by,
                                                 "gen_ai.tool.call.result": run.output})
                if run.exception is not None:
                    tracing.mark_error(current, type(run.exception).__name__, str(run.exception))
            run.duration = time.perf_counter() - started
            limit = max(int(self.cfg.max_output_chars), 1)
            if len(run.output) > limit:
                run.output = run.output[:limit] + get_prompt("tool_truncated", total=len(run.output))
            ctx.tool_runs.append(run)
            ctx.send(ToolFinished(run))
            results.append(ToolResultPart(call.id, run.output, name=call.name, is_error=not run.ok))
        return results

    def _run_one(self, ctx: CallContext, call: ToolCallPart, run: ToolRun) -> None:
        tool = self.tools.get(call.name)
        if ctx.cancelled():
            run.blocked_by, run.output = "cancelled", get_prompt("tool_cancelled")
            return
        if tool is None:
            run.blocked_by, run.output = "unknown", get_prompt("tool_unknown", name=call.name, names=", ".join(self.tools))
            return
        try:
            arguments = tool.bind(call.arguments)
        except SchemaValidationError as err:
            run.blocked_by, run.output = "arguments", get_prompt("tool_bad_arguments", error=err)
            return
        if not self._approved(ctx, call, run):
            return
        try:
            run.value = _call(tool.function, arguments)
            run.output = _as_text(run.value)
            run.ok = True
        except Exception as err:
            run.exception = err
            run.output = get_prompt("tool_failed", error=f"{type(err).__name__}: {err}")
            self._emit("warn", t("tool.failed", name=call.name, error=f"{type(err).__name__}: {err}"))

    def _approved(self, ctx: CallContext, call: ToolCallPart, run: ToolRun) -> bool:
        if self.approve is None:
            if ctx.trusted:
                return True
            run.blocked_by, run.output = "untrusted", get_prompt("tool_denied")
            self._emit("warn", t("tool.untrusted", name=call.name))
            return False
        try:
            allowed = bool(self.approve(call))
        except Exception as err:  # onay işlevi bozuksa çalıştırma
            allowed = False
            self._emit("warn", t("tool.approve_failed", name=call.name, error=err))
        if not allowed:
            run.blocked_by, run.output = "approve", get_prompt("tool_denied")
        return allowed


def history_note(runs: Iterable[ToolRun], cfg: ToolsConfig) -> str:
    """Geçmişe yazılan kısa not: sonraki turlar araç sonuçlarını bilsin (tam çıktı geçmişi şişirmesin)."""
    limit = max(int(cfg.history_chars), 0)
    lines = []
    for run in runs:
        output = run.output if len(run.output) <= limit else run.output[:limit] + "…"
        lines.append(f"{run.name}({json.dumps(run.arguments, ensure_ascii=False, default=str)}) -> {output}")
    return get_prompt("tool_note", runs="\n".join(lines))


__all__ = ["Tool", "ToolRun", "ToolRunner", "to_tools", "history_note"]
