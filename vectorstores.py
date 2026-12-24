"""Vektör depoları (knowledge.py'nin alt modülü).

VectorStore protokolünü uygulayan her depo (Chroma, Qdrant, pgvector, ...) KnowledgeBase'e verilebilir.
Varsayılan InMemoryVectorStore: numpy varsa onunla, yoksa saf Python ile kosinüs araması yapar; klasöre
kaydedilip yüklenebilir. Birkaç yüz bin parçaya kadar uygundur; daha büyük veri için harici bir depo kullanın.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .i18n import t
from .interfaces import VectorStore
from .documents import Chunk


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._index: dict[str, int] = {}
        self._matrix = None  # numpy önbelleği
        self._lock = threading.RLock()
        self.dim: int | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks, vectors) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(t("store.length_mismatch"))
        with self._lock:
            for chunk, vector in zip(chunks, vectors):
                vector = [float(x) for x in vector]
                if self.dim is None:
                    self.dim = len(vector)
                elif len(vector) != self.dim:
                    raise ValueError(t("store.dim_mismatch", got=len(vector), expected=self.dim))
                if chunk.id in self._index:
                    position = self._index[chunk.id]
                    self._chunks[position], self._vectors[position] = chunk, vector
                else:
                    self._index[chunk.id] = len(self._chunks)
                    self._chunks.append(chunk)
                    self._vectors.append(vector)
            self._matrix = None

    def delete(self, chunk_ids) -> None:
        remove = set(chunk_ids)
        with self._lock:
            keep = [(c, v) for c, v in zip(self._chunks, self._vectors) if c.id not in remove]
            self._chunks = [c for c, _ in keep]
            self._vectors = [v for _, v in keep]
            self._index = {c.id: i for i, c in enumerate(self._chunks)}
            self._matrix = None
            if not self._chunks:
                self.dim = None

    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    def search(self, vector, k: int) -> list[tuple[Chunk, float]]:
        with self._lock:
            if not self._chunks or k <= 0:
                return []
            np = _numpy()
            if np is not None:
                if self._matrix is None:
                    self._matrix = np.asarray(self._vectors, dtype=np.float32)
                scores = self._matrix @ np.asarray(vector, dtype=np.float32)
                k = min(k, len(self._chunks))
                top = np.argpartition(-scores, k - 1)[:k]
                order = top[np.argsort(-scores[top])]
                return [(self._chunks[int(i)], float(scores[int(i)])) for i in order]
            scored = [(sum(a * b for a, b in zip(v, vector)), i) for i, v in enumerate(self._vectors)]
            scored.sort(reverse=True)
            return [(self._chunks[i], float(s)) for s, i in scored[:k]]

    # ── kayıt ──
    def save(self, directory: str | os.PathLike) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(path / "chunks.jsonl", "w", encoding="utf-8") as fh:
                for chunk in self._chunks:
                    fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            np = _numpy()
            if np is not None:
                np.save(path / "vectors.npy", np.asarray(self._vectors, dtype=np.float32))
                (path / "vectors.json").unlink(missing_ok=True)
            else:
                (path / "vectors.json").write_text(json.dumps(self._vectors), encoding="utf-8")
                (path / "vectors.npy").unlink(missing_ok=True)

    @classmethod
    def load(cls, directory: str | os.PathLike) -> InMemoryVectorStore:
        path = Path(directory)
        chunks = [Chunk.from_dict(json.loads(line))
                  for line in (path / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if (path / "vectors.npy").exists():
            np = _numpy()
            if np is None:
                raise ImportError(t("store.needs_numpy"))
            vectors = np.load(path / "vectors.npy").tolist()
        else:
            vectors = json.loads((path / "vectors.json").read_text(encoding="utf-8"))
        store = cls()
        if chunks:
            store.add(chunks, vectors)
        return store


__all__ = ["VectorStore", "InMemoryVectorStore"]
