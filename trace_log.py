"""Yerel izleme dosyası (JSONL): her tur bir satır, adımları (model çağrısı, RAG, araç, kod) içinde. Ek paket gerekmez.

Açmak için make_config(trace={"file": "traces.jsonl"}) ya da ZINCIR_TRACE_FILE=traces.jsonl (göreli yol data_dir
altındadır). Prompt/cevap ve araç verisi yalnızca trace={"content": True} ile yazılır.

    {"time": "...", "session": "3f2a9c1e", "ok": true, "ms": 1840, "provider": "openai", "model": "gpt-5-mini",
     "input_tokens": 812, "output_tokens": 95, "cost": 0.0004, "steps": [{"step": "chat", "at_ms": 3, "ms": 1100, ...}]}

Okumak: `zincir trace data/traces.jsonl` (son turlar) ya da read_traces(yol).
Adımları tracing.span bildirir; aynı kancalar OpenTelemetry'yi de besler (tracing.py). İkisi birbirinden bağımsızdır.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import sys
import threading
import time
from datetime import datetime
from typing import Any, Iterator, Mapping

_current: contextvars.ContextVar[TurnTrace | None] = contextvars.ContextVar("zincir_trace", default=None)
_write_lock = threading.Lock()

# span özniteliği -> dosyadaki kısa ad; None -> yazılmaz. Listede olmayanların yalnızca öneki atılır.
_NAMES = {
    "gen_ai.operation.name": None,
    "gen_ai.tool.call.id": None,
    "gen_ai.provider.name": "provider",
    "gen_ai.request.model": "model",
    "gen_ai.usage.input_tokens": "input_tokens",
    "gen_ai.usage.output_tokens": "output_tokens",
    "gen_ai.input.messages": "input",
    "gen_ai.output.messages": "output",
    "gen_ai.tool.name": "tool",
    "gen_ai.tool.call.arguments": "arguments",
    "gen_ai.tool.call.result": "result",
    "zincir.turn.kind": "kind",
    "zincir.turn.ok": "ok",
    "zincir.cost_usd": "cost",
}


class TurnTrace:
    """Açık turun kaydı."""

    def __init__(self, session_id: str, content: bool):
        self.content = content
        self.started = time.perf_counter()
        self.record: dict[str, Any] = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                                       "session": session_id}
        self.steps: list[dict[str, Any]] = []

    def elapsed_ms(self) -> int:
        return round((time.perf_counter() - self.started) * 1000)


def current() -> TurnTrace | None:
    return _current.get()


def put(target: dict[str, Any], attributes: Mapping[str, Any]) -> None:
    for key, value in attributes.items():
        name = _NAMES.get(key, key.removeprefix("zincir.").removeprefix("gen_ai.").removeprefix("tool.")
                          .removeprefix("code.").removeprefix("rag."))
        if name and value is not None:
            target[name] = value


@contextlib.contextmanager
def turn(path: str | None, session_id: str, content: bool = False, on_error=None) -> Iterator[None]:
    """Bir turu dosyaya yazar; path None ise hiçbir şey yapmaz. Yazılamazsa on_error(hata) çağrılır, tur etkilenmez."""
    trace = TurnTrace(session_id, content) if path else None
    token = _current.set(trace)  # None da atanır: izlenen bir turun aracı içindeki izlenmeyen oturum ona karışmasın
    try:
        yield
    finally:
        _current.reset(token)
        if trace is not None:
            trace.record.update(ms=trace.elapsed_ms(), steps=trace.steps)
            try:
                _append(path, trace.record)
            except (OSError, TypeError, ValueError) as err:
                if on_error is not None:
                    on_error(err)


@contextlib.contextmanager
def step(trace: TurnTrace, name: str, attributes: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Turun bir adımı; "zincir.turn" adımı satırın kendisidir."""
    if name == "zincir.turn":
        record = trace.record
    else:
        record = {"step": _step_name(name), "at_ms": trace.elapsed_ms()}
        trace.steps.append(record)
    put(record, attributes)
    started = time.perf_counter()
    try:
        yield record
    except BaseException as err:
        record.update(error_kind=type(err).__name__, error=str(err)[:200])
        raise
    finally:
        record["ms"] = round((time.perf_counter() - started) * 1000)


def _step_name(name: str) -> str:
    return name.split(" ")[0].removeprefix("zincir.").replace("execute_tool", "tool").replace("code.execute", "code")


def _append(path: str, record: dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with _write_lock, open(path, "a", encoding="utf-8", errors="replace") as file:
        file.write(line)


def read_traces(path: str) -> list[dict[str, Any]]:
    """Dosyadaki turlar, eskiden yeniye. Bozuk (yarım kalmış) satırlar atlanır."""
    records = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def format_trace(record: Mapping[str, Any]) -> str:
    """Bir turun okunur özeti: başlık satırı + adım başına bir satır."""
    def line(item: Mapping[str, Any], *labels: Any) -> str:
        parts = [str(label) for label in labels if label]
        parts.append(f"{item.get('ms', 0)} ms")
        if "input_tokens" in item or "output_tokens" in item:
            parts.append(f"{item.get('input_tokens') or 0}+{item.get('output_tokens') or 0} token")
        if item.get("cost") is not None:
            parts.append(f"${item['cost']:.6f}")
        if item.get("blocked_by"):
            parts.append(f"blocked: {item['blocked_by']}")
        if item.get("error_kind"):
            parts.append(f"{item['error_kind']}: {item.get('error', '')}")
        return "  ".join(parts)

    head = line(record, record.get("time", "")[:19], record.get("session"), "ok" if record.get("ok") else "FAIL",
                f"{record.get('provider')}/{record.get('model')}")
    steps = [f"  +{s.get('at_ms', 0)} ms  " + line(s, s.get("step"), s.get("tool") or s.get("phase"))
             for s in record.get("steps", [])]
    return "\n".join([head, *steps])


def main(args: list[str]) -> int:
    if not args or args[0] in ("-h", "--help"):
        print("zincir trace FILE [N=20]")
        return 0 if args else 2
    try:
        records = read_traces(args[0])
        count = max(int(args[1]), 1) if len(args) > 1 else 20
    except (OSError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    for record in records[-count:]:
        print(format_trace(record))
    return 0


__all__ = ["read_traces", "format_trace"]
