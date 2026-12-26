"""Araç yönetimi (tool calling): Python işlevlerini modele tanıtma ve modelin istediği çağrıları çalıştırma.
Hazır araçların kendisi tools.py'dedir.

    def hava(sehir: str, gun: int = 0) -> dict:
        \"\"\"Bir şehrin hava durumunu verir. gun: 0 = bugün.\"\"\"
        ...

    r = send(s, "Yarın Ankara'da şemsiye gerekir mi?", tools=[hava])
    r.text; r.tool_runs       # son cevap; çalışan araçlar (ToolRun)

tools listesinde hazır aracın adı, araç dosyasının yolu (.py; yalnızca @tool ile işaretli işlevler alınır) ve işlev
birlikte verilebilir. Listede olmayan hiçbir araç modele tanıtılmaz:

    s = new_session(tools=["current_time", "araclar.py", hava])

Şema imzadan (tip ipuçları), açıklama docstring'den gelir. Elle tanımlamak için Tool(işlev, name=..., parameters=...).
Onay: approve=callable(çağrı) -> bool her çağrıdan önce sorulur (çağrı.name, çağrı.arguments). Güvenilmeyen turda
(trusted=False ya da bağlamda güvenilmeyen içerik) approve verilmediyse hiçbir araç çalışmaz. @tool(approve=True) araç
güvenilir turda da onaysız çalışmaz; @tool(untrusted_output=True) araç çalışınca turun kalanı güvenilmez sayılır. Ayarlar: cfg.tools.

Araç hatası turu düşürmez: hata metni modele sonuç olarak gider. Engine yalnızca ToolRunner.run'ı çağırır.
"""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import hashlib
import importlib.util
import inspect
import json
import os
import re
import sys
import threading
import time
import typing
import unicodedata
from contextvars import ContextVar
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
    denetlenip olduğu gibi geçirilir. approve ve untrusted_output: bkz. tool()."""
    function: Callable[..., Any]
    name: str = ""
    description: str = ""
    parameters: Mapping[str, Any] | None = None
    approve: bool = False
    untrusted_output: bool = False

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
        arguments = self.original_names(arguments)
        unknown = sorted(set(arguments) - set(params))
        if unknown:
            raise SchemaValidationError(t("tool.unknown_args", names=", ".join(unknown),
                                          expected=", ".join(_wire_names(params).values())))
        wire = _wire_names(params)
        missing = [wire[n] for n, (_tp, _desc, required) in params.items() if required and n not in arguments]
        if missing:
            raise SchemaValidationError(t("tool.missing_args", names=", ".join(missing)))
        return {n: convert_value(params[n][0], value, wire[n]) for n, value in arguments.items()}

    def original_names(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Modelin kullandığı ASCII parametre adlarını işlevdeki adlara çevirir: siparis_no -> sipariş_no."""
        back = {wire: name for name, wire in _wire_names(self._params).items()}  # type: ignore[attr-defined]
        return {back.get(name, name): value for name, value in arguments.items()}


_MARK = "__zincir_tool__"


def tool(function: Callable[..., Any] | None = None, *, name: str = "", description: str = "",
         approve: bool = False, untrusted_output: bool = False) -> Any:
    """Araç dosyasındaki işlevi araç olarak işaretler. İşlev değişmez, normal biçimde çağrılmaya devam eder.

        @tool
        def siparis_durumu(no: int) -> dict:
            \"\"\"Numarası verilen siparişin durumunu getirir.\"\"\"

        @tool(name="iade", description="Sipariş için iade başlatır.")   # ad/açıklama elle
        def iade_baslat(no: int) -> str: ...

    approve          : riskli araç (silme, ödeme, yazma): oturumda approve= işlevi yoksa hiç çalışmaz.
    untrusted_output : dışarıdan metin getiren araç (web, e-posta): sonucu gizli talimat taşıyabilir. Çalıştıktan sonra
                       tur güvenilmez sayılır; sonraki araçlar yalnızca approve= işleviyle çalışır.
    """
    if isinstance(function, str):
        raise TypeError(t("tool.bad_decorator"))

    def mark(target: Callable[..., Any]) -> Callable[..., Any]:
        setattr(target, _MARK, {"name": name, "description": description, "approve": approve,
                                "untrusted_output": untrusted_output})
        return target

    return mark if function is None else mark(function)


_FILES: dict[str, tuple[Any, ...]] = {}  # yüklenen araç dosyaları: her turda yeniden çalıştırılmaz (import gibi)
_FILES_LOCK = threading.RLock()


def _marked(module: Any) -> list[Any]:
    """Modüldeki @tool ile işaretli işlevler ve Tool nesneleri."""
    found: list[Any] = []
    for value in vars(module).values():
        marked = inspect.isroutine(value) and isinstance(getattr(value, _MARK, None), dict)
        if (marked or isinstance(value, Tool)) and not any(value is other for other in found):
            found.append(value)
    return found


def _as_tool(item: Any) -> Tool:
    if isinstance(item, Tool):
        return item
    marked = getattr(item, _MARK, None)
    return Tool(item, **marked) if isinstance(marked, dict) else Tool(item)


@functools.lru_cache(maxsize=1)
def builtin_tools() -> dict[str, Tool]:
    """Hazır araçlar (tools.py): ad -> Tool. Yalnızca bir araç adı verildiğinde yüklenir."""
    from . import tools as pool

    found = [_as_tool(item) for item in _marked(pool)]
    by_name = {item.name: item for item in found}
    if len(by_name) != len(found):
        raise ValueError(t("tool.duplicate", name=", ".join(sorted({f.name for f in found if by_name[f.name] is not f}))))
    return by_name


def _from_text(item: str | os.PathLike) -> tuple[Any, ...]:
    """Dosya yolu (.py ya da klasör ayracı içeren) -> dosyanın araçları; değilse hazır aracın adı."""
    if isinstance(item, os.PathLike) or item.lower().endswith(".py") or "/" in item or "\\" in item:
        return load_tool_file(item)
    pool = builtin_tools()
    if item not in pool:
        raise ValueError(t("tool.unknown_name", name=item, available=", ".join(pool)))
    return (pool[item],)


_SETTINGS: ContextVar[ToolsConfig | None] = ContextVar("zincir_tool_settings", default=None)


def tool_settings() -> ToolsConfig:
    """Çalışan aracın oturum ayarları (cfg.tools), ör. tool_settings().folder. Araç işlevinin içinden çağrılır."""
    return _SETTINGS.get() or ToolsConfig()


def load_tool_file(path: str | os.PathLike) -> tuple[Any, ...]:
    """Python dosyasını çalıştırır ve @tool ile işaretli işlevlerini (ve Tool nesnelerini) döndürür.
    Dosya uygulamanın yetkileriyle çalışır; bu yüzden yalnızca açıkça verilen yol yüklenir. Göreli yol çalışma
    klasörüne göredir. Süreç boyunca bir kez yüklenir: dosyadaki değişiklik yeniden başlatınca görülür."""
    full = os.path.realpath(os.path.expanduser(os.fspath(path)))
    with _FILES_LOCK:
        if full in _FILES:
            return _FILES[full]
        if not os.path.isfile(full):
            raise ValueError(t("tool.file_missing", path=full))
        module_name = "zincir_tools_" + hashlib.sha256(full.encode("utf-8")).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(module_name, full)
        if spec is None or spec.loader is None:  # .py değil
            raise ValueError(t("tool.file_not_python", path=full))
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module  # dataclass ve tip ipuçları modülü burada arar
        try:
            spec.loader.exec_module(module)
        except Exception as err:
            del sys.modules[module_name]
            raise ValueError(t("tool.file_failed", path=full, error=f"{type(err).__name__}: {err}")) from err
        found = _marked(module)
        if not found:
            del sys.modules[module_name]
            raise ValueError(t("tool.file_empty", path=full))
        _FILES[full] = tuple(found)
        return _FILES[full]


def expand_tools(tools: Any) -> Any:
    """Listedeki hazır araç adlarının ve dosya yollarının yerine araçları koyar. None olduğu gibi kalır (araç verilmedi)."""
    if tools is None:
        return None
    single = isinstance(tools, (str, os.PathLike, Tool)) or callable(tools)
    out: list[Any] = []
    for item in ([tools] if single else tools):
        out.extend(_from_text(item) if isinstance(item, (str, os.PathLike)) else [item])
    return out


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


def _wire_names(params: Iterable[str]) -> dict[str, str]:
    """işlevdeki ad -> modele giden ad. Bazı sağlayıcılar parametre adında da yalnızca ASCII kabul eder. ASCII karşılığı
    yoksa ya da iki parametre aynı ada düşerse ad olduğu gibi kalır."""
    names = list(params)
    ascii_names = [_ascii_name(name) for name in names]
    return {name: wire if wire and ascii_names.count(wire) == 1 else name for name, wire in zip(names, ascii_names)}


def _schema(params: Mapping[str, tuple[Any, str | None, bool]]) -> dict[str, Any]:
    props, wire = {}, _wire_names(params)
    for name, (tp, note, _required) in params.items():
        props[wire[name]] = {**schema_for_type(tp), **({"description": note} if note else {})}
    return {"type": "object", "properties": props, "required": [wire[n] for n, p in params.items() if p[2]],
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
    """İşlev, Tool, hazır araç adı ya da araç dosyası yolu (listesi) -> ad: Tool."""
    out: dict[str, Tool] = {}
    for item in expand_tools(tools) or ():
        item = _as_tool(item)
        if item.name in out:
            raise ValueError(t("tool.duplicate", name=item.name))
        out[item.name] = item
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
            tool = self.tools.get(call.name)
            if tool is not None:  # onay, olaylar ve kayıt işlevdeki parametre adlarını görür
                call = dataclasses.replace(call, arguments=tool.original_names(call.arguments))
            run = ToolRun(call.name, dict(call.arguments))
            ctx.send(ToolCalled(call.name, dict(call.arguments)))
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
        settings = _SETTINGS.set(self.cfg)
        if tool.untrusted_output:  # hata metni de dışarıdan gelmiş olabilir: sonuca bakmadan işaretle
            ctx.untrusted_sources.append(tool.name)
        ctx.status("tool", call.name)  # onaydan sonra: onay beklerken "çalışıyor" denmesin
        started = time.perf_counter()  # onay bekleme süresi araca yazılmaz
        try:
            run.value = _call(tool.function, arguments)
            run.output = _as_text(run.value)
            run.ok = True
        except Exception as err:
            run.exception = err
            run.output = get_prompt("tool_failed", error=f"{type(err).__name__}: {err}")
            self._emit("warn", t("tool.failed", name=call.name, error=f"{type(err).__name__}: {err}"))
        finally:
            run.duration = time.perf_counter() - started
            _SETTINGS.reset(settings)

    def _approved(self, ctx: CallContext, call: ToolCallPart, run: ToolRun) -> bool:
        if self.approve is None:
            if self.tools[call.name].approve:
                run.blocked_by, run.output = "approve", get_prompt("tool_denied")
                self._emit("warn", t("tool.needs_approval", name=call.name))
                return False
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


__all__ = ["Tool", "ToolRun", "ToolRunner", "tool", "tool_settings", "builtin_tools", "load_tool_file", "expand_tools", "to_tools", "history_note"]
