"""Bilgi bankası: belge yükleme + parçalama + gömme + vektör deposu + hibrit (vektör + BM25) arama.

    from zincir import new_session, send
    from zincir.knowledge import KnowledgeBase
    from zincir.embeddings import OllamaEmbedder

    kb = KnowledgeBase(OllamaEmbedder())
    kb.add_files("belgeler/")                  # .md .txt .pdf .docx .html .csv ...
    kb.save("veri/kb")                         # sonra: KnowledgeBase.load("veri/kb", OllamaEmbedder())

    s = new_session("openai", "gpt-5-mini", knowledge=kb)
    r = send(s, "İade süresi kaç gün?")        # bağlam kaynak adlarıyla birlikte eklenir

Alt modüller: documents (yükleyici/parçalayıcı), embeddings (gömücüler), vectorstores (depolar), bm25_index.
Bileşenler protokoldür: kendi gömücünüzü (Embedder), deponuzu (VectorStore) ya da parçalayıcınızı (Chunker) verin.

RAG bağlamı varsayılan olarak GÜVENİLMEYEN içeriktir (prompt injection); bkz. SECURITY.md (cfg.rag.trusted).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .i18n import t
from .settings import Config
from .bm25_index import WeightedBM25Index, parse_query
from .documents import (
    DEFAULT_PATTERNS, Chunk, Chunker, Document, RecursiveChunker, content_hash, load_path,
)
from .embeddings import Embedder
from .vectorstores import InMemoryVectorStore, VectorStore

FORMAT_VERSION = 1


@dataclass
class RetrievedChunk:
    """Arama sonucu. score: RRF sıralama skoru (mutlak alaka ölçüsü değildir); alaka için vector_score/
    bm25_coverage ya da `relevant` (bilgi bankasının eşiğiyle verilen karar) kullanılır."""
    chunk: Chunk
    rank: int
    score: float
    vector_score: float | None = None
    bm25_score: float = 0.0
    bm25_coverage: float = 0.0
    matched_phrases: list[str] = field(default_factory=list)
    relevant: bool | None = None

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def source(self) -> str:
        return self.chunk.source

    def to_dict(self) -> dict[str, Any]:
        """rag.is_relevant / retrieve_and_format_context'in beklediği sözlük biçimi."""
        data: dict[str, Any] = {
            "id": self.chunk.id, "rank": self.rank, "text": self.chunk.text, "source": self.chunk.source,
            "metadata": self.chunk.metadata, "rrf_score": round(self.score, 6),
            "vector_score": None if self.vector_score is None else round(self.vector_score, 4),
            "bm25_score": self.bm25_score, "bm25_coverage": self.bm25_coverage,
            "matched_phrases": list(self.matched_phrases),
        }
        if self.relevant is not None:
            data["relevant"] = self.relevant
        return data


@dataclass
class AddReport:
    added: list[str] = field(default_factory=list)  # yeni belge kimlikleri
    updated: list[str] = field(default_factory=list)  # içeriği değişip yeniden gömülenler
    skipped: list[str] = field(default_factory=list)  # değişmediği için atlananlar
    removed: list[str] = field(default_factory=list)  # sync_files: listede artık olmadığı için silinenler
    missing: list[str] = field(default_factory=list)  # sync_files: bulunamayan yollar
    failed: dict[str, str] = field(default_factory=dict)  # okunamadığı için atlanan dosya -> hata
    chunks: int = 0  # gömülen yeni parça sayısı


class KnowledgeBase:
    """embedder         : Embedder (zorunlu; bkz. embeddings.py)
    store            : VectorStore (varsayılan InMemoryVectorStore)
    chunker          : Chunker (varsayılan RecursiveChunker(800, 120))
    keyword_search   : BM25 sözcük araması da yapılsın mı (Türkçe küçük harf + hafif kök bulma)
    min_vector_score : "alakalı" sayılmak için kosinüs eşiği; None -> embedder.suggested_min_score
                       (o da None ise karar oturumun cfg.rag.min_vector/min_coverage ayarlarına kalır)
    min_coverage     : yalnızca sözcükle eşleşen sonuçlar için sorgu terimlerinin eşleşme oranı eşiği
    weights          : (bm25, vektör) RRF ağırlıkları; tırnaklı ifade içeren sorgularda phrase_weights
    candidate_k      : vektör ve BM25 aday havuzu (None -> max(20, 4*k))
    """

    def __init__(
        self,
        embedder: Embedder,
        *,
        store: VectorStore | None = None,
        chunker: Chunker | None = None,
        keyword_search: bool = True,
        min_vector_score: float | None = None,
        min_coverage: float = 0.5,
        weights: tuple[float, float] = (0.5, 0.5),
        phrase_weights: tuple[float, float] = (0.75, 0.25),
        rrf_k: int = 60,
        stem_len: int = 5,
        title_weight: float = 1.0,
        text_weight: float = 1.0,
        phrase_boost: float = 1.5,
        candidate_k: int | None = None,
    ):
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.store: VectorStore = store if store is not None else InMemoryVectorStore()
        self.chunker: Chunker = chunker or RecursiveChunker()
        self.keyword_search = keyword_search
        self.min_vector_score = (
            min_vector_score if min_vector_score is not None else getattr(embedder, "suggested_min_score", None)
        )
        self.min_coverage = min_coverage
        self.weights, self.phrase_weights, self.rrf_k = weights, phrase_weights, rrf_k
        self.bm25_params = dict(stem_len=stem_len, title_weight=title_weight, text_weight=text_weight,
                                phrase_boost=phrase_boost)
        self._docs: dict[str, dict[str, Any]] = {}  # doc_id -> {"hash", "chunk_ids", "metadata"}
        self._lock = threading.RLock()
        self._bm25: tuple[WeightedBM25Index, list[Chunk]] | None = None
        self._rebuild_keyword_index()

    def configure(self, **settings: Any) -> None:
        """Arama ayarlarını değiştirir (min_vector_score, min_coverage, candidate_k, weights, phrase_weights,
        rrf_k, stem_len, title_weight, text_weight, phrase_boost). Gömülü vektörler değişmez."""
        with self._lock:
            rebuild = False
            for name, value in settings.items():
                if name in self.bm25_params:
                    rebuild = rebuild or self.bm25_params[name] != value
                    self.bm25_params[name] = value
                elif name in ("min_vector_score", "min_coverage", "candidate_k", "rrf_k", "keyword_search"):
                    rebuild = rebuild or (name == "keyword_search" and value != self.keyword_search)
                    setattr(self, name, value)
                elif name in ("weights", "phrase_weights"):
                    setattr(self, name, tuple(value))
                else:
                    raise TypeError(t("kb.unknown_setting", name=name))
            if rebuild:
                self._rebuild_keyword_index()

    # ── ekleme / silme ──
    def __len__(self) -> int:
        return len(self.store)

    def documents(self) -> dict[str, dict[str, Any]]:
        """doc_id -> {"hash", "chunks", "metadata"} (kopya)."""
        with self._lock:
            return {k: {"hash": v["hash"], "chunks": len(v["chunk_ids"]), "metadata": dict(v["metadata"])}
                    for k, v in self._docs.items()}

    def add_documents(self, docs: Iterable[Document]) -> AddReport:
        """Belgeleri ekler. Aynı kimlik + aynı içerik -> atlanır; içerik değişmişse eski parçalar silinip
        yeniden gömülür. Gömme isteği tek seferde (gömücünün kendi toplu boyutlarıyla) yapılır."""
        report = AddReport()
        pending: list[tuple[Document, str, list[Chunk]]] = []
        with self._lock:
            for doc in docs:
                digest = content_hash(doc.text)
                known = self._docs.get(doc.id)
                if known is not None and known["hash"] == digest:
                    report.skipped.append(doc.id)
                    continue
                pending.append((doc, digest, self.chunker.split(doc)))
            texts = [c.text for _, _, chunks in pending for c in chunks]
            vectors = self.embedder.embed(texts, kind="document") if texts else []
            if len(vectors) != len(texts):
                raise ValueError(t("kb.vector_count", texts=len(texts), vectors=len(vectors)))
            position = 0
            for doc, digest, chunks in pending:
                known = self._docs.get(doc.id)
                if known is not None:
                    self.store.delete(known["chunk_ids"])
                    report.updated.append(doc.id)
                else:
                    report.added.append(doc.id)
                if chunks:
                    self.store.add(chunks, vectors[position:position + len(chunks)])
                position += len(chunks)
                self._docs[doc.id] = {"hash": digest, "chunk_ids": [c.id for c in chunks], "metadata": dict(doc.metadata)}
                report.chunks += len(chunks)
            if pending:
                self._rebuild_keyword_index()
        return report

    def add_files(self, paths: str | os.PathLike | Sequence[str | os.PathLike],
                  patterns: Sequence[str] = DEFAULT_PATTERNS, recursive: bool = True) -> AddReport:
        """Dosya ve klasörleri ekler. Klasördeki okunamayan dosya atlanır: uyarı (warnings) verilir ve report.failed'a
        yazılır. Adı açıkça verilen dosya okunamazsa hata yükselir."""
        items = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
        docs: list[Document] = []
        failed: dict[str, str] = {}

        def skip(file: Path, err: Exception) -> None:
            failed[str(file)] = f"{type(err).__name__}: {err}"

        for item in items:
            docs.extend(load_path(item, patterns=patterns, recursive=recursive,
                                  on_error=skip if os.path.isdir(item) else None))
        report = self.add_documents(docs)
        report.failed = failed
        for path, error in failed.items():
            warnings.warn(t("kb.file_failed", path=path, error=error), stacklevel=2)
        return report

    def sync_files(self, paths: Sequence[str | os.PathLike], patterns: Sequence[str] = DEFAULT_PATTERNS,
                   recursive: bool = True) -> AddReport:
        """Bilgi bankasını tam olarak bu dosya/klasörlere eşitler: yeni ve değişen dosyalar gömülür, değişmeyenler
        atlanır, listede artık olmayan dosyaların belgeleri silinir. Bulunamayan yollar report.missing'e, okunamayan dosyalar report.failed'a
        yazılır; okunamayan dosyanın daha önce gömülmüş hâli silinmez."""
        docs: list[Document] = []
        missing: list[str] = []
        failed: dict[str, str] = {}

        def skip(file: Path, err: Exception) -> None:
            failed[str(file)] = f"{type(err).__name__}: {err}"

        for item in paths:
            try:
                docs.extend(load_path(item, patterns=patterns, recursive=recursive, on_error=skip))
            except FileNotFoundError:
                missing.append(str(item))
        report = self.add_documents(docs)
        report.missing, report.failed = missing, failed
        keep = {d.id for d in docs}
        with self._lock:
            stale = [doc_id for doc_id, known in self._docs.items()
                     if doc_id not in keep and known["metadata"].get("source") not in failed]
        for doc_id in stale:
            if self.remove(doc_id):
                report.removed.append(doc_id)
        return report

    def add_texts(self, texts: Sequence[str], metadatas: Sequence[dict] | None = None,
                  ids: Sequence[str] | None = None) -> AddReport:
        metadatas = metadatas or [{} for _ in texts]
        ids = ids or ["" for _ in texts]
        return self.add_documents(Document(t, id=i, metadata=dict(m)) for t, m, i in zip(texts, metadatas, ids))

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            known = self._docs.pop(doc_id, None)
            if known is None:
                return False
            self.store.delete(known["chunk_ids"])
            self._rebuild_keyword_index()
            return True

    def _rebuild_keyword_index(self) -> None:
        if not self.keyword_search:
            self._bm25 = None
            return
        chunks = self.store.chunks()
        structured = [
            {"id": i, "title": str(c.metadata.get("title") or c.source), "text": c.text}
            for i, c in enumerate(chunks)
        ]
        self._bm25 = (WeightedBM25Index(structured, **self.bm25_params), chunks)

    # ── arama ──
    def retrieve(self, query: str, k: int = 5, candidate_k: int | None = None) -> list[RetrievedChunk]:
        """Vektör ve BM25 sonuçlarını RRF ile birleştirir; en iyi k sonucu döndürür."""
        with self._lock:
            if not len(self.store) or not query.strip():
                return []
            bm25 = self._bm25
            store = self.store
        stem_len = self.bm25_params["stem_len"]
        _, phrases = parse_query(query, stem_len)
        bm25_w, vec_w = self.phrase_weights if phrases else self.weights
        pool = candidate_k or self.candidate_k or max(20, k * 4)

        query_vector = self.embedder.embed([query], kind="query")[0]
        merged: dict[str, dict[str, Any]] = {}
        for rank, (chunk, score) in enumerate(store.search(query_vector, pool), start=1):
            merged[chunk.id] = {"chunk": chunk, "rrf": vec_w / (self.rrf_k + rank), "vector": score,
                                "bm25": 0.0, "coverage": 0.0, "phrases": []}
        if bm25 is not None:
            index, chunks = bm25
            for rank, hit in enumerate(index.search(query)[:pool], start=1):
                chunk = chunks[hit["id"]]
                entry = merged.setdefault(chunk.id, {"chunk": chunk, "rrf": 0.0, "vector": None,
                                                     "bm25": 0.0, "coverage": 0.0, "phrases": []})
                entry["rrf"] += bm25_w / (self.rrf_k + rank)
                entry.update(bm25=hit["bm25_score"], coverage=hit["bm25_coverage"], phrases=hit["matched_phrases"])

        ranked = sorted(merged.values(), key=lambda e: e["rrf"], reverse=True)[:k]
        results = []
        for rank, e in enumerate(ranked, start=1):
            relevant = None
            if self.min_vector_score is not None:
                relevant = bool(
                    (e["vector"] is not None and e["vector"] >= self.min_vector_score)
                    or e["phrases"]
                    or (e["bm25"] > 0 and e["coverage"] >= self.min_coverage)
                )
            results.append(RetrievedChunk(e["chunk"], rank, e["rrf"], e["vector"], e["bm25"], e["coverage"],
                                          list(e["phrases"]), relevant))
        return results

    def hybrid_search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Oturumların kullandığı SearchEngine arayüzü (sözlük biçiminde sonuçlar)."""
        return [r.to_dict() for r in self.retrieve(query, k=top_k)]

    # ── kayıt ──
    def save(self, directory: str | os.PathLike) -> None:
        """Belge kaydı + ayarlar + (InMemoryVectorStore ise) vektörler. Harici depolar kendi kalıcılığını yönetir."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        with self._lock:
            save_store = getattr(self.store, "save", None)
            if callable(save_store):
                save_store(path / "store")
            meta = {
                "format": FORMAT_VERSION,
                "embedder": getattr(self.embedder, "name", type(self.embedder).__name__),
                "docs": self._docs,
                "settings": {
                    "keyword_search": self.keyword_search, "min_vector_score": self.min_vector_score,
                    "min_coverage": self.min_coverage, "weights": list(self.weights),
                    "phrase_weights": list(self.phrase_weights), "rrf_k": self.rrf_k,
                    "candidate_k": self.candidate_k, **self.bm25_params,
                },
            }
            # Geçici ad benzersiz: aynı klasöre yazan iki süreç birbirinin dosyasını taşımasın
            fd, tmp = tempfile.mkstemp(prefix=".knowledge.", suffix=".tmp", dir=path)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(meta, fh, ensure_ascii=False, indent=1)
                os.replace(tmp, path / "knowledge.json")
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise

    @classmethod
    def load(cls, directory: str | os.PathLike, embedder: Embedder, *, store: VectorStore | None = None,
             chunker: Chunker | None = None, allow_different_embedder: bool = False) -> KnowledgeBase:
        """Kaydedilmiş bilgi bankasını açar. Farklı bir gömücüyle açmak vektörleri anlamsız kılar: hata verir."""
        path = Path(directory)
        meta = json.loads((path / "knowledge.json").read_text(encoding="utf-8"))
        saved = meta.get("embedder")
        current = getattr(embedder, "name", type(embedder).__name__)
        if saved != current and not allow_different_embedder:
            raise ValueError(t("kb.embedder_mismatch", saved=saved, current=current))
        if store is None:
            store = InMemoryVectorStore.load(path / "store") if (path / "store").exists() else InMemoryVectorStore()
        settings = dict(meta.get("settings") or {})
        settings["weights"] = tuple(settings.get("weights", (0.5, 0.5)))
        settings["phrase_weights"] = tuple(settings.get("phrase_weights", (0.75, 0.25)))
        kb = cls(embedder, store=store, chunker=chunker, **settings)
        kb._docs = {k: dict(v) for k, v in (meta.get("docs") or {}).items()}
        return kb


def read_doc_list(list_path: str) -> list[str]:
    """Liste dosyasındaki yollar (boş ve # ile başlayan satırlar atlanır); göreli yollar liste dosyasının
    klasörüne göre çözülür."""
    base = os.path.dirname(os.path.abspath(list_path))
    paths = []
    with open(list_path, encoding="utf-8-sig") as fh:  # -sig: Not Defteri BOM ekleyebilir
        for line in fh:
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            entry = os.path.expanduser(entry)
            paths.append(os.path.abspath(entry if os.path.isabs(entry) else os.path.join(base, entry)))
    return paths


_KB_LOCKS: dict[str, threading.Lock] = {}  # kayıt klasörü -> kilit


def kb_from_list_file(cfg: Config, report=None) -> KnowledgeBase:
    """Dosya tabanlı RAG (knowledge verilmeyen oturumlar): data_dir/cfg.rag.doc_file bir LİSTEDİR; her satırı
    gömülecek bir dosya ya da klasör yoludur. Bilgi bankası listeye eşitlenir (yeni/değişen dosyalar gömülür,
    listeden çıkarılanlar silinir) ve data_dir/cfg.rag.kb_dir klasörüne kaydedilir. Gömme modeli
    cfg.rag.embedder/embed_model; değişirse bilgi bankası baştan gömülür. Liste dosyası yoksa FileNotFoundError (RAG kapalı; paketler hiç yüklenmez).
    """
    rag = cfg.rag
    list_path = cfg.paths.resolve(rag.doc_file)
    if not list_path or not os.path.exists(list_path):
        raise FileNotFoundError(t("rag.doc_missing", path=list_path))
    from .embeddings import embedder_from_config

    embedder = embedder_from_config(cfg)
    params = dict(
        min_vector_score=embedder.suggested_min_score if rag.min_vector is None else float(rag.min_vector),
        min_coverage=float(rag.min_coverage),
        stem_len=int(rag.stem_len),
        title_weight=float(rag.title_weight),
        text_weight=float(rag.text_weight),
        phrase_boost=float(rag.phrase_boost),
        candidate_k=int(rag.candidate_k),
    )
    kb_dir = cfg.paths.resolve(rag.kb_dir)
    if not kb_dir:
        return _synced_kb(embedder, params, None, list_path, report)
    # Paralel oturumlar (batch) aynı klasörü kullanır: ilki gömüp kaydeder, diğerleri hazır kaydı açar.
    with _KB_LOCKS.setdefault(os.path.realpath(kb_dir), threading.Lock()):
        return _synced_kb(embedder, params, kb_dir, list_path, report)


def _synced_kb(embedder: Embedder, params: dict[str, Any], kb_dir: str | None, list_path: str, report) -> KnowledgeBase:
    """Kayıtlı bilgi bankasını açar (yoksa kurar), listeye eşitler ve değiştiyse kaydeder."""
    kb = None
    if kb_dir and os.path.exists(os.path.join(kb_dir, "knowledge.json")):
        try:
            kb = KnowledgeBase.load(kb_dir, embedder)
            kb.configure(**params)
        except (ValueError, OSError, KeyError):
            kb = None  # farklı model / bozuk kayıt: yeniden kur
    if kb is None:
        kb = KnowledgeBase(embedder, **params)
    synced = kb.sync_files(read_doc_list(list_path))
    if report is not None:
        for path in synced.missing:
            report("warn", t("rag.list_missing", path=path, list=list_path))
        for path, error in synced.failed.items():
            report("warn", t("kb.file_failed", path=path, error=error))
    if kb_dir and (synced.added or synced.updated or synced.removed):
        kb.save(kb_dir)
    return kb


__all__ = ["KnowledgeBase", "RetrievedChunk", "AddReport", "kb_from_list_file", "read_doc_list"]
