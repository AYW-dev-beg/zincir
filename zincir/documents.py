"""Belgeler, yükleyiciler ve parçalayıcılar (knowledge.py'nin alt modülü; proje içinden import yok).

    from zincir.documents import load_path, RecursiveChunker

    docs = load_path("belgeler/")                     # .txt .md .html .pdf .docx .csv .json ...
    chunks = RecursiveChunker(chunk_size=800, overlap=120).split_all(docs)

Document : bir kaynaktan okunan metin (PDF'de sayfa başına bir Document; metadata["page"]).
Chunk    : gömülen/aranan parça. metadata belgeden miras alınır, start/end karakter konumu eklenir.
"""
from __future__ import annotations

from .i18n import t
from .interfaces import Chunker

import csv
import hashlib
import html.parser
import io
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Document:
    text: str
    id: str = ""  # boşsa kaynak (+ sayfa) ya da içerik özetinden türetilir
    metadata: dict[str, Any] = field(default_factory=dict)  # source, title, page...

    def __post_init__(self) -> None:
        if not self.id:
            source = self.metadata.get("source")
            page = self.metadata.get("page")
            self.id = f"{source}#p{page}" if source and page is not None else (source or f"text:{content_hash(self.text)}")

    @property
    def title(self) -> str:
        return str(self.metadata.get("title") or Path(str(self.metadata.get("source") or "")).name or "")


@dataclass
class Chunk:
    text: str
    doc_id: str
    index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = f"{self.doc_id}::{self.index}::{content_hash(self.text)[:8]}"

    @property
    def source(self) -> str:
        """Atıf için kısa kaynak: dosya adı (+ sayfa)."""
        src = self.metadata.get("source")
        name = Path(str(src)).name if src else self.doc_id
        page = self.metadata.get("page")
        return f"{name} s.{page}" if page is not None else name

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "doc_id": self.doc_id, "index": self.index, "text": self.text, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(text=data["text"], doc_id=data["doc_id"], index=int(data.get("index", 0)),
                   metadata=dict(data.get("metadata") or {}), id=data.get("id", ""))


# ── parçalayıcılar ──
class _Splitter:
    def split_all(self, docs: Iterable[Document]) -> list[Chunk]:
        return [chunk for doc in docs for chunk in self.split(doc)]  # type: ignore[attr-defined]


class LineChunker(_Splitter):
    """Her boş olmayan satır bir parça (eski davranış: load_files_to_rag.txt)."""

    def split(self, doc: Document) -> list[Chunk]:
        chunks, offset, index = [], 0, 0
        for line in doc.text.splitlines(keepends=True):
            text = line.strip()
            if text:
                start = offset + line.index(text[0])
                chunks.append(Chunk(text, doc.id, index, {**doc.metadata, "start": start, "end": start + len(text)}))
                index += 1
            offset += len(line)
        return chunks


class RecursiveChunker(_Splitter):
    """Metni önce paragraflardan, sığmazsa satır, cümle ve sözcüklerden bölerek chunk_size karakteri aşmayan
    parçalar üretir. overlap: ardışık parçalar arasında tekrar eden karakter (sözcük sınırına yuvarlanır)."""

    def __init__(self, chunk_size: int = 800, overlap: int = 120,
                 separators: Sequence[str] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")):
        if chunk_size < 50:
            raise ValueError(t("docs.chunk_size"))
        if not 0 <= overlap < chunk_size // 2:
            raise ValueError(t("docs.overlap"))
        self.chunk_size, self.overlap, self.separators = chunk_size, overlap, tuple(separators)

    def _pieces(self, text: str, start: int, seps: tuple[str, ...]) -> list[tuple[int, int]]:
        """(başlangıç, bitiş) aralıkları; her biri chunk_size'ı aşmaz."""
        if len(text) <= self.chunk_size:
            return [(start, start + len(text))]
        sep = next((s for s in seps if s in text), None)
        if sep is None:  # ayraç yok: sert bölme
            return [(start + i, start + min(i + self.chunk_size, len(text))) for i in range(0, len(text), self.chunk_size)]
        rest = seps[seps.index(sep) + 1:]
        out, pos = [], 0
        for part in text.split(sep):
            segment = part + sep  # ayraç parçanın sonunda kalır
            seg_start = start + pos
            pos += len(segment)
            if not part:
                continue
            if len(segment) <= self.chunk_size:
                out.append((seg_start, seg_start + len(segment)))
            else:
                out.extend(self._pieces(segment, seg_start, rest))
        return out

    def split(self, doc: Document) -> list[Chunk]:
        text = doc.text
        if not text.strip():
            return []
        spans = self._pieces(text, 0, self.separators)
        windows: list[tuple[int, int]] = []
        cur_start, cur_end = spans[0]
        for s, e in spans[1:]:
            if e - cur_start <= self.chunk_size:
                cur_end = e
            else:
                windows.append((cur_start, cur_end))
                cur_start, cur_end = s, e
        windows.append((cur_start, cur_end))

        chunks: list[Chunk] = []
        for index, (s, e) in enumerate(windows):
            if index and self.overlap:
                back = max(windows[index - 1][0], s - self.overlap)
                space = text.find(" ", back, s)
                s = space + 1 if 0 <= space < s else back  # sözcük ortasından başlamasın
                s = max(s, e - self.chunk_size)
            raw = text[s:e]
            body = raw.strip()
            if not body:
                continue
            lead = len(raw) - len(raw.lstrip())
            begin = s + lead
            chunks.append(Chunk(body, doc.id, len(chunks), {**doc.metadata, "start": begin, "end": begin + len(body)}))
        return chunks


# ── yükleyiciler ──
class _HTMLText(html.parser.HTMLParser):
    _SKIP = {"script", "style", "noscript", "template"}
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "pre"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1254", "latin-1"):  # cp1254: Türkçe Windows
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_text(path: Path) -> list[Document]:
    return [Document(_normalize(_read_text(path)), metadata={"source": str(path), "title": path.name})]


def load_html(path: Path) -> list[Document]:
    parser = _HTMLText()
    parser.feed(_read_text(path))
    return [Document(_normalize("".join(parser.parts)),
                     metadata={"source": str(path), "title": parser.title.strip() or path.name})]


def load_csv(path: Path) -> list[Document]:
    """Her satır 'başlık: değer' çiftleriyle bir satır metne çevrilir (tablo aramada sözcüklerle bulunur)."""
    text = _read_text(path)
    try:
        dialect: Any = csv.Sniffer().sniff(text[:2048], delimiters=",;\t|")
    except csv.Error:  # tek sütun ya da boş dosya: ayraç yok
        dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    lines = ["; ".join(f"{k}: {v}" for k, v in row.items() if k) for row in reader]
    return [Document("\n".join(lines), metadata={"source": str(path), "title": path.name})]


def load_json(path: Path) -> list[Document]:
    text = _read_text(path)
    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in text.split("\n") if line.strip()]
        body = "\n".join(json.dumps(i, ensure_ascii=False) for i in items)
    else:
        body = json.dumps(json.loads(text), ensure_ascii=False, indent=1)
    return [Document(body, metadata={"source": str(path), "title": path.name})]


def load_pdf(path: Path) -> list[Document]:
    """Sayfa başına bir Document (metadata["page"], 1'den başlar). pypdf gerekir: pip install zincir[docs]."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(t("docs.needs_package", format="PDF", package="pypdf")) from exc
    reader = PdfReader(str(path))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else None) or path.name
    docs = []
    for number, page in enumerate(reader.pages, start=1):
        text = _normalize(page.extract_text() or "")
        if text:
            docs.append(Document(text, metadata={"source": str(path), "title": title, "page": number}))
    return docs


def load_docx(path: Path) -> list[Document]:
    """Word belgesi (paragraflar + tablolar). python-docx gerekir: pip install zincir[docs]."""
    try:
        import docx
    except ImportError as exc:
        raise ImportError(t("docs.needs_package", format="DOCX", package="python-docx")) from exc
    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    title = document.core_properties.title or path.name
    return [Document(_normalize("\n".join(parts)), metadata={"source": str(path), "title": title})]


LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".pdf": load_pdf, ".docx": load_docx, ".html": load_html, ".htm": load_html,
    ".csv": load_csv, ".tsv": load_csv, ".json": load_json, ".jsonl": load_json,
}
DEFAULT_PATTERNS = ("*.txt", "*.md", "*.rst", "*.html", "*.htm", "*.pdf", "*.docx", "*.csv", "*.json", "*.jsonl")
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}


def load_file(path: str | os.PathLike) -> list[Document]:
    """Uzantıya göre yükleyici seçer; bilinmeyen uzantılar düz metin olarak okunur."""
    p = Path(path)
    loader = LOADERS.get(p.suffix.lower(), load_text)
    return [d for d in loader(p) if d.text.strip()]


def load_path(path: str | os.PathLike, patterns: Sequence[str] = DEFAULT_PATTERNS, recursive: bool = True,
              on_error: Callable[[Path, Exception], None] | None = None) -> list[Document]:
    """Dosya ya da klasör. Klasörde patterns'a uyan dosyalar (gizli/.git/venv klasörleri hariç).
    on_error(dosya, hata): verilirse okunamayan dosya atlanır; verilmezse hata yükselir. Eksik paket (ImportError)
    her durumda yükselir."""
    def load(file: Path) -> list[Document]:
        try:
            return load_file(file)
        except ImportError:
            raise
        except Exception as err:
            if on_error is None:
                raise
            on_error(file, err)
            return []

    p = Path(path)
    if p.is_file():
        return load(p)
    if not p.is_dir():
        raise FileNotFoundError(t("docs.not_found", path=p))
    files: set[Path] = set()
    for pattern in patterns:
        files.update(p.rglob(pattern) if recursive else p.glob(pattern))
    docs: list[Document] = []
    for file in sorted(files):
        rel = file.relative_to(p).parts
        if any(part in _SKIP_DIRS or part.startswith(".") for part in rel[:-1]) or not file.is_file():
            continue
        docs.extend(load(file))
    return docs


__all__ = [
    "Document", "Chunk", "Chunker", "RecursiveChunker", "LineChunker",
    "load_file", "load_path", "load_text", "load_html", "load_pdf", "load_docx", "load_csv", "load_json",
    "LOADERS", "content_hash",
]
