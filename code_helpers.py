"""Model kodunun sandbox içinde kullandığı proje inceleme yardımcıları.

Hazırlık kodu (`from code_helpers import *`) yalnızca __all__'daki adları verir; model kodu bu modülü kendisi
import edemez. Kök klasör ZINCIR_PROJECT_DIR ortam değişkenidir (çalıştırıcı, proje klasörü açıkça
verildiyse ayarlar); yoksa çalışma klasörü. Çıktıların dili ZINCIR_LANG ("tr" ya da "en").

Bu modül sandbox'ta tek başına yüklenir: zincir paketinden hiçbir şey import etmez.

    get_definition("Sinif.metot")   # fonksiyon/sınıf/metodun tam kaynağı (dekoratörler dahil)
    outline("pkg/")                 # sınıf, fonksiyon ve metotların satır no + imza + docstring özeti
    read_file("a.py", 10, 40)       # dosya ya da satır aralığı (proje klasörü dışına çıkılamaz)
    search("TODO")                  # 'dosya:satır: içerik' satırları
    find_usages("hesapla")          # adın kullanıldığı yerler (AST tabanlı, tanımlar hariç)
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Iterator

MAX_OUTPUT = 20_000
SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", "node_modules"}
DEFAULT_EXTENSIONS = (".py", ".txt", ".md")

_TEXTS = {
    "truncated": {"en": "\n... [truncated: {n} more characters]", "tr": "\n... [kısaltıldı: {n} karakter daha var]"},
    "no_definitions": {"en": "No Python definitions found.", "tr": "Python tanımı bulunamadı."},
    "outside": {"en": "Error: '{path}' is outside the project folder.", "tr": "Hata: '{path}' proje klasörü dışında."},
    "not_found": {"en": "Error: '{path}' not found.", "tr": "Hata: '{path}' bulunamadı."},
    "ambiguous": {"en": "Error: more than one match: {items}", "tr": "Hata: birden çok eşleşme: {items}"},
    "unreadable": {"en": "Error: could not read ({error})", "tr": "Hata: okunamadı ({error})"},
    "first_n": {"en": "\n... (first {n} results)", "tr": "\n... (ilk {n} sonuç)"},
    "no_match": {"en": "No matches.", "tr": "Eşleşme yok."},
    "unused": {"en": "'{name}' is not used.", "tr": "'{name}' kullanılmıyor."},
}


def _text(key: str, **values) -> str:
    lang = (os.environ.get("ZINCIR_LANG") or "en")[:2].lower()
    entry = _TEXTS[key]
    return entry.get(lang, entry["en"]).format(**values)


def _root() -> Path:
    return Path(os.environ.get("ZINCIR_PROJECT_DIR") or ".").resolve()


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    return text[:MAX_OUTPUT] + _text("truncated", n=len(text) - MAX_OUTPUT)


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(_root()))
    except ValueError:
        return str(path)


class CodeIndex:
    """Bir klasördeki dosyaları listeler (gizli/venv/node_modules klasörleri hariç), en yeni önce."""

    def __init__(self, folder: str | os.PathLike):
        self.folder = Path(folder)

    def list_files(self, extensions=DEFAULT_EXTENSIONS) -> list[Path]:
        if not self.folder.is_dir():
            return []
        wanted = {e.lower() for e in extensions}
        found = []
        for path in self.folder.rglob("*"):
            if any(part in SKIP_DIRS for part in path.relative_to(self.folder).parts):
                continue
            if path.is_file() and path.suffix.lower() in wanted:
                found.append((path.stat().st_mtime, path.resolve()))
        return [p for _, p in sorted(found, reverse=True)]


def _python_files(folder: str | None = None) -> list[Path]:
    root = Path(folder) if folder else _root()
    if not root.is_absolute():
        root = _root() / root  # göreli yollar proje köküne göre
    root = root.resolve()
    if root.is_file():
        return [root]
    return CodeIndex(root).list_files({".py"})


def _parse(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
        return text, ast.parse(text)
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None, None


def _definitions(tree, prefix: str = "") -> Iterator[tuple[str, ast.AST]]:
    """(nitelikli_ad, düğüm): fonksiyonlar, sınıflar ve metotlar ('Sinif.metot')."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{prefix}{node.name}"
            yield name, node
            yield from _definitions(node, prefix=f"{name}.")


def _source(node, lines: list[str]) -> str:
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return "\n".join(lines[start - 1:node.end_lineno])


def _signature(node) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    keyword = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{keyword} {node.name}({ast.unparse(node.args)}){returns}"


def get_definition(target: str, folder: str | None = None) -> str | None:
    """Fonksiyon, sınıf ya da metodun tam kaynağı. target: 'fonk', 'Sinif' ya da 'Sinif.metot'. Yalnızca ad
    verilirse tüm eşleşmeler 'dosya:satır' başlığıyla döner. Bulunamazsa None."""
    found = []
    for path in _python_files(folder):
        text, tree = _parse(path)
        if tree is None:
            continue
        lines = text.splitlines()
        for name, node in _definitions(tree):
            if name == target or ("." not in target and name.rsplit(".", 1)[-1] == target):
                found.append((path, node.lineno, name, _source(node, lines)))
    if not found:
        return None
    exact = [f for f in found if f[2] == target] or found
    if len(exact) == 1:
        return _clip(exact[0][3])
    return _clip("\n\n".join(f"# {_relative(path)}:{line} ({name})\n{source}" for path, line, name, source in exact))


def outline(path: str | None = None) -> str:
    """Dosya ya da klasörün ana hattı: sınıflar, fonksiyonlar, metotlar (satır no, imza, docstring ilk satırı)."""
    out: list[str] = []
    for file in _python_files(path):
        text, tree = _parse(file)
        if tree is None:
            continue
        out.append(f"## {_relative(file)}")
        for name, node in _definitions(tree):
            doc = (ast.get_docstring(node) or "").splitlines()
            summary = f"  # {doc[0]}" if doc else ""
            out.append(f"{'  ' * name.count('.')}{node.lineno}: {_signature(node)}{summary}")
    return _clip("\n".join(out)) if out else _text("no_definitions")


def read_file(path: str, start: int = 1, end: int | None = None, line_numbers: bool = True) -> str:
    """Proje klasöründeki bir dosyanın (isteğe bağlı satır aralığının) içeriği. Klasör dışına çıkılamaz."""
    root = _root()
    target = (root / path).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return _text("outside", path=path)
    if not target.is_file():
        matches = [p for p in CodeIndex(root).list_files((".py", ".txt", ".md", ".json", ".toml", ".cfg", ".ini"))
                   if p.name == os.path.basename(path)]
        if len(matches) != 1:
            return _text("ambiguous", items=", ".join(str(p) for p in matches[:5])) if matches else _text("not_found", path=path)
        target = matches[0]
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as err:
        return _text("unreadable", error=err)
    start = max(1, int(start))
    end = len(lines) if end is None else min(int(end), len(lines))
    chosen = lines[start - 1:end]
    return _clip("\n".join(f"{i}: {line}" if line_numbers else line for i, line in enumerate(chosen, start=start)))


def search(text: str, extensions=DEFAULT_EXTENSIONS, limit: int = 50, whole_word: bool = False) -> str:
    """Proje dosyalarında metin arar; 'dosya:satır: içerik' satırları döndürür."""
    pattern = re.compile(rf"(?<!\w){re.escape(text)}(?!\w)" if whole_word else re.escape(text), re.IGNORECASE)
    results: list[str] = []
    for path in CodeIndex(_root()).list_files(set(extensions)):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(lines, start=1):
            if pattern.search(line):
                results.append(f"{_relative(path)}:{number}: {line.strip()}")
                if len(results) >= limit:
                    return _clip("\n".join(results) + _text("first_n", n=limit))
    return _clip("\n".join(results)) if results else _text("no_match")


def find_usages(name: str) -> str:
    """Bir fonksiyon/sınıf/değişken adının KULLANILDIĞI yerler (tanım satırları hariç), AST tabanlı:
    yorumlardaki ve metinlerdeki geçişler sayılmaz."""
    results: list[str] = []
    for path in _python_files():
        text, tree = _parse(path)
        if tree is None:
            continue
        lines = text.splitlines()
        definition_lines = {node.lineno for _, node in _definitions(tree) if node.name == name}
        seen: set[int] = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Name) and node.id == name) or (isinstance(node, ast.Attribute) and node.attr == name):
                if node.lineno in definition_lines or node.lineno in seen:
                    continue
                seen.add(node.lineno)
                results.append(f"{_relative(path)}:{node.lineno}: {lines[node.lineno - 1].strip()}")
    return _clip("\n".join(sorted(results))) if results else _text("unused", name=name)


# Eski (Türkçe) adlar: önceki sistem prompt'larıyla yazılmış kodlar çalışmaya devam etsin.
def dosya_getir(yol: str, bas: int = 1, son: int | None = None, satir_no: bool = True) -> str:
    return read_file(yol, bas, son, satir_no)


def ara(aranan: str, uzantilar=DEFAULT_EXTENSIONS, limit: int = 50, tam_kelime: bool = False) -> str:
    return search(aranan, uzantilar, limit, tam_kelime)


tanim_getir = fonk_getir = get_definition
ana_hat = outline
kullanim_yerleri = find_usages

__all__ = [
    "get_definition", "outline", "read_file", "search", "find_usages", "CodeIndex",
    "tanim_getir", "fonk_getir", "ana_hat", "dosya_getir", "ara", "kullanim_yerleri",
]

