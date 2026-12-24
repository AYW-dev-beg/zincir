"""Model kodunun statik (AST) denetimi: çalıştırmadan önce izin listesine göre reddeder ve nedenini söyler.

İzinli importlar ve yasak çağrılar ayardır: cfg.code (settings.py). Buradaki listeler algılama kuralıdır.

ÖNEMLİ: Bu bir GÜVENLİK SINIRI DEĞİLDİR. Python'un dinamik yapısı nedeniyle statik denetim atlatılabilir.
Görevi: (1) açıkça tehlikeli ya da izin dışı kodu erkenden durdurmak, (2) modele ne yapması gerektiğini
söyleyip düzeltme döngüsünü hızlandırmak, (3) yeteneklerini (dosya yazma, ağ...) çıkararak korumayı
ARTIRMAK (ör. onay istemek). Denetimin sonucu hiçbir zaman korumayı DÜŞÜRMEK için kullanılmaz; çalıştırıcı
seçimi kodun nasıl göründüğüne değil, girdinin güvenilirliğine göre yapılır (bkz. SECURITY.md).

    report = check_code("import os\\nos.listdir('.')", allowed_imports={"math"})
    report.ok           # False
    report.feedback()   # modele gönderilecek açıklama
"""
from __future__ import annotations

from .i18n import t
from .settings import DEFAULT_FORBIDDEN_CALLS

import ast
from dataclasses import dataclass, field
from typing import Iterable

ALLOWED_DUNDER_NAMES = frozenset({"__name__"})

# yetenek çıkarımı (korumayı artırmak için; tam değildir)
WRITE_METHODS = frozenset({
    "to_csv", "to_excel", "to_json", "to_parquet", "to_pickle", "to_feather", "to_html", "to_sql",
    "savefig", "save", "write_text", "write_bytes", "mkdir", "unlink", "rmdir", "rename", "replace",
})
READ_METHODS = frozenset({
    "read_csv", "read_excel", "read_json", "read_parquet", "read_pickle", "read_feather", "read_html",
    "read_sql", "read_table", "load", "loadtxt", "genfromtxt", "load_workbook", "read_text", "read_bytes",
})
CAPABILITIES = ("file_read", "file_write", "network")


@dataclass(frozen=True)
class Violation:
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return t("check.line", line=self.line, message=self.message)


@dataclass
class CheckReport:
    violations: list[Violation] = field(default_factory=list)
    capabilities: set[str] = field(default_factory=set)
    imports: set[str] = field(default_factory=set)

    @property
    def ok(self) -> bool:
        return not self.violations

    def feedback(self, allowed_imports: Iterable[str] = (), helper_names: Iterable[str] = ()) -> str:
        """Modele gönderilecek açıklama (neden reddedildi + ne kullanılabilir)."""
        lines = [t("check.rejected")]
        lines += [f"- {v}" for v in self.violations]
        allowed = sorted(allowed_imports)
        helpers = sorted(helper_names)
        if allowed:
            lines.append(t("check.allowed", modules=", ".join(allowed)))
        if helpers:
            lines.append(t("check.helpers", helpers=", ".join(helpers)))
        lines.append(t("check.rewrite"))
        return "\n".join(lines)


class _Checker(ast.NodeVisitor):
    def __init__(self, allowed_imports: frozenset[str], forbidden_calls: frozenset[str]):
        self.allowed = allowed_imports
        self.forbidden = forbidden_calls
        self.report = CheckReport()

    def _flag(self, node: ast.AST, rule: str, message: str) -> None:
        self.report.violations.append(Violation(getattr(node, "lineno", 0), rule, message))

    # importlar
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(node, alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._flag(node, "relative_import", t("check.relative_import"))
        else:
            self._check_module(node, node.module or "")
        self.generic_visit(node)

    def _check_module(self, node: ast.AST, name: str) -> None:
        top = name.split(".")[0]
        self.report.imports.add(top)
        if top not in self.allowed:
            self._flag(node, "import", t("check.import", module=name))
        if top in ("urllib", "http", "socket", "requests", "httpx", "aiohttp", "ftplib", "smtplib"):
            self.report.capabilities.add("network")

    # öznitelik ve adlar
    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self._flag(node, "private_attr", t("check.private_attr", name="." + node.attr))
        if node.attr in WRITE_METHODS:
            self.report.capabilities.add("file_write")
        elif node.attr in READ_METHODS:
            self.report.capabilities.add("file_read")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__") and node.id not in ALLOWED_DUNDER_NAMES:
            self._flag(node, "dunder_name", t("check.dunder_name", name=node.id))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else None
        if name in self.forbidden:
            self._flag(node, "forbidden_call", t("check.forbidden_call", name=name))
        elif name in ("getattr", "hasattr"):
            attr = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(attr, ast.Constant) and isinstance(attr.value, str)):
                self._flag(node, "dynamic_getattr", t("check.dynamic_getattr", name=name))
            elif attr.value.startswith("_"):
                self._flag(node, "private_attr", t("check.private_attr", name=attr.value))
        elif name == "open":
            mode = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"), None)
            mode_text = mode.value if isinstance(mode, ast.Constant) and isinstance(mode.value, str) else "r"
            if not isinstance(mode, (ast.Constant, type(None))):
                mode_text = "w"  # değişken mod: yazma varsay
            self.report.capabilities.add("file_write" if any(c in mode_text for c in "wax+") else "file_read")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and node.value.lstrip().lower().startswith(("http://", "https://", "ftp://")):
            self.report.capabilities.add("network")

    # dil özellikleri
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._flag(node, "async", t("check.async"))
        self.generic_visit(node)


def check_code(code: str, allowed_imports: Iterable[str],
               forbidden_calls: Iterable[str] = DEFAULT_FORBIDDEN_CALLS) -> CheckReport:
    """Kodu çalıştırmadan denetler. allowed_imports: model kodunun import edebileceği üst modüller;
    forbidden_calls: çağrılması reddedilen yerleşik işlevler."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as err:
        report = CheckReport()
        report.violations.append(Violation(err.lineno or 0, "syntax", t("check.syntax", error=err.msg)))
        return report
    checker = _Checker(frozenset(allowed_imports), frozenset(forbidden_calls))
    checker.visit(tree)
    return checker.report


__all__ = ["check_code", "CheckReport", "Violation", "CAPABILITIES"]

