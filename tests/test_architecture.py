"""Import kuralları (engine.py başındaki "Kurallar"): mimari yeniden iç içe geçmesin.

Yeni bir dosya eklenince ALLOWED'a girmesi gerekir; bir özellik dosyası başka bir özelliği import ederse test düşer.
"""
from __future__ import annotations

import ast
from pathlib import Path

import zincir

ROOT = Path(zincir.__file__).parent

CORE = {"i18n_messages", "i18n", "interfaces", "settings", "prompts", "messages", "events", "context", "structured",
        "tracing", "trace_log"}
FEATURES = {"providers", "streaming", "memory", "recording", "metrics", "pricing", "code_runner", "knowledge", "rag",
            "commands", "console", "tool_runner"}
# alt modül -> sahibi (ondan başkası import edemez)
OWNED = {
    "session_store": {"recording"},
    "tools": {"tool_runner"},  # hazır araç deposu: ad verilince yüklenir
    "executors": {"code_runner"},
    "sandbox": {"code_runner", "executors"},
    "code_check": {"code_runner"},
    "code_helpers": set(),  # yalnızca çalıştırılan model kodunun prelude'u kullanır
    "documents": {"knowledge", "vectorstores", "ui"},
    "embeddings": {"knowledge"},
    "vectorstores": {"knowledge"},
    "bm25_index": {"knowledge"},
    "ollama_server": {"providers", "embeddings", "ui"},
}
SURFACE = {
    "tools": {"tool_runner"},
    "engine": FEATURES,
    "session": {"engine", "api"},  # api: s.send kısayolları, yalnızca çağrı anında
    "cli": {"session"},
    "api": {"session", "cli"},
    "aio": {"api"},
    "evals": {"api"},
    "testing": {"providers"},
    "ui": {"api", "engine", "tool_runner"},  # zincir ui: başka hiçbir modül bunu import etmez (__main__ hariç)
    "__main__": {"api", "ui"},
}


def _is_type_checking(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING"


def _imports(tree: ast.AST, names: set[str], lazy: bool = True) -> set[str]:
    found: set[str] = set()
    for node in ast.iter_child_nodes(tree):
        if _is_type_checking(node) or (not lazy and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
            continue
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            targets = [node.module] if node.module else [alias.name for alias in node.names]
            found |= {target.split(".")[0] for target in targets} & names
        found |= _imports(node, names, lazy)
    return found


def _graph(lazy: bool) -> dict[str, set[str]]:
    paths = {p.stem: p for p in ROOT.glob("*.py") if p.stem != "__init__"}
    return {name: _imports(ast.parse(path.read_text(encoding="utf-8")), set(paths), lazy) for name, path in paths.items()}


def test_every_module_has_a_layer():
    assert set(_graph(lazy=True)) == CORE | FEATURES | set(OWNED) | set(SURFACE)


def test_import_rules():
    problems = []
    for name, imported in _graph(lazy=True).items():
        allowed = CORE | SURFACE.get(name, set()) | {sub for sub, owners in OWNED.items() if name in owners}
        problems += [f"{name} -> {target}" for target in sorted(imported - allowed)]
    assert not problems, "izinsiz import: " + ", ".join(problems)


def test_no_import_cycles():
    graph = _graph(lazy=False)
    done: set[str] = set()

    def visit(name: str, path: tuple[str, ...]) -> None:
        assert name not in path, "döngü: " + " -> ".join((*path, name))
        if name in done:
            return
        for target in graph[name]:
            visit(target, (*path, name))
        done.add(name)

    for name in graph:
        visit(name, ())
