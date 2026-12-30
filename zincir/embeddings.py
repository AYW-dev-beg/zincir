"""Gömme (embedding) sağlayıcıları (knowledge.py'nin alt modülü; proje içinden yalnızca çekirdek modüller).

    from zincir.embeddings import OllamaEmbedder, OpenAIEmbedder, GeminiEmbedder

Her gömücü vektörleri birim uzunluğa normalize eder (kosinüs benzerliği = iç çarpım).
`kind`: "document" (belge parçaları) ya da "query" (arama sorgusu). Bazı modeller ikisi için farklı önek/görev
türü ister; gömücü bunu kendisi uygular.

Model adları ve önerilen eşikler başlangıç değerleridir; sağlayıcıların güncel model listesine bakın.
`suggested_min_score`: bu modelde "alakalı" saymak için önerilen başlangıç kosinüs eşiği (veriyle ayarlayın).
"""
from __future__ import annotations

from .i18n import t
from .interfaces import Embedder
from .ollama_server import is_local_address, with_auto_start
from .settings import Config

import math
import os
from typing import Any, Sequence


def normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [float(x) / norm for x in vector]


def _batches(items: Sequence[str], size: int):
    for start in range(0, len(items), size):
        yield list(items[start:start + size])


class OllamaEmbedder:
    """Yerel Ollama (pip install zincir[ollama]). nomic modelleri için belge/sorgu önekleri varsayılan.

    dimensions: Matryoshka modellerinde vektörü bu boyuta kısaltır (ör. 256) ve yeniden normalize eder.
    auto_start: yerel sunucu kapalıysa başlatır (ollama_server.py).
    """
    suggested_min_score = 0.5

    def __init__(self, model: str = "nomic-embed-text", *, host: str | None = None,
                 document_prefix: str | None = None, query_prefix: str | None = None,
                 dimensions: int | None = None, batch_size: int = 64, client: Any = None,
                 auto_start: bool = True):
        self.model, self.dimensions, self.batch_size = model, dimensions, batch_size
        nomic = "nomic" in model.lower()
        self.document_prefix = document_prefix if document_prefix is not None else ("search_document: " if nomic else "")
        self.query_prefix = query_prefix if query_prefix is not None else ("search_query: " if nomic else "")
        self._client = client
        self._host, self._auto_start = host, auto_start and client is None
        self.name = f"ollama:{model}" + (f":{dimensions}" if dimensions else "")

    @property
    def local(self) -> bool:
        """Metinler bu cihazda mı kalıyor (cfg.local_only bunu ister)."""
        return is_local_address(self._host or "")

    def _sdk(self):
        if self._client is None:
            try:
                import ollama
            except ImportError as exc:
                raise ImportError(t("embed.needs_package", cls="OllamaEmbedder", package="ollama", extra="ollama")) from exc
            self._client = ollama.Client(host=self._host) if self._host else ollama
        return self._client

    def embed(self, texts, kind="document"):
        prefix = self.query_prefix if kind == "query" else self.document_prefix
        out: list[list[float]] = []
        for batch in _batches([prefix + text for text in texts], self.batch_size):
            try:
                response = with_auto_start(lambda batch=batch: self._sdk().embed(model=self.model, input=batch),
                                           self._host, self._auto_start)
            except Exception as err:
                if getattr(err, "status_code", None) == 404:  # gömme modeli sohbet modelinden ayrı indirilir
                    raise ValueError(t("ollama.model_missing", model=self.model)) from err
                raise
            vectors = response["embeddings"] if isinstance(response, dict) else response.embeddings
            out.extend(vectors)
        if self.dimensions:
            out = [v[: self.dimensions] for v in out]
        return [normalize(v) for v in out]


class OpenAIEmbedder:
    """OpenAI ve OpenAI uyumlu uç noktalar (vLLM, Together, ...). pip install zincir[openai].

    api_key: verilmezse OPENAI_API_KEY. base_url: uyumlu sunucular için. dimensions: text-embedding-3 serisinde
    vektörü kısaltır.
    """
    suggested_min_score = 0.3

    def __init__(self, model: str = "text-embedding-3-small", *, api_key: str | None = None,
                 base_url: str | None = None, dimensions: int | None = None, batch_size: int = 128,
                 client: Any = None):
        self.model, self.dimensions, self.batch_size = model, dimensions, batch_size
        self._client = client
        self._api_key, self._base_url = api_key, base_url
        self.name = f"openai:{model}" + (f":{dimensions}" if dimensions else "")

    @property
    def local(self) -> bool:
        url = self._base_url or os.environ.get("OPENAI_BASE_URL")
        return bool(url) and is_local_address(url)

    def _sdk(self):
        if self._client is None:
            try:
                import openai
            except ImportError as exc:
                raise ImportError(t("embed.needs_package", cls="OpenAIEmbedder", package="openai", extra="openai")) from exc
            key = self._api_key or os.environ.get("OPENAI_API_KEY")
            if not key and not self._base_url:
                raise ValueError(t("embed.no_key", cls="OpenAIEmbedder", env="OPENAI_API_KEY"))
            self._client = openai.OpenAI(api_key=key or "EMPTY", base_url=self._base_url)
        return self._client

    def embed(self, texts, kind="document"):
        out: list[list[float]] = []
        for batch in _batches(list(texts), self.batch_size):
            kwargs: dict[str, Any] = {"model": self.model, "input": batch}
            if self.dimensions:
                kwargs["dimensions"] = self.dimensions
            response = self._sdk().embeddings.create(**kwargs)
            out.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return [normalize(v) for v in out]


class GeminiEmbedder:
    """Google Gemini (pip install zincir[gemini]). Belge/sorgu için ayrı görev türleri kullanılır.

    api_key: verilmezse GEMINI_API_KEY / GOOGLE_API_KEY. dimensions: output_dimensionality.
    """
    suggested_min_score = 0.5
    local = False

    def __init__(self, model: str = "gemini-embedding-001", *, api_key: str | None = None,
                 dimensions: int | None = None, batch_size: int = 100, client: Any = None):
        self.model, self.dimensions, self.batch_size = model, dimensions, batch_size
        self._client = client
        self._api_key = api_key
        self.name = f"gemini:{model}" + (f":{dimensions}" if dimensions else "")

    def _sdk(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise ImportError(t("embed.needs_package", cls="GeminiEmbedder", package="google-genai", extra="gemini")) from exc
            key = self._api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise ValueError(t("embed.no_key", cls="GeminiEmbedder", env="GEMINI_API_KEY"))
            self._client = genai.Client(api_key=key)
        return self._client

    def embed(self, texts, kind="document"):
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT",
            output_dimensionality=self.dimensions,
        )
        out: list[list[float]] = []
        for batch in _batches(list(texts), self.batch_size):
            response = self._sdk().models.embed_content(model=self.model, contents=batch, config=config)
            out.extend(e.values for e in response.embeddings)
        return [normalize(v) for v in out]


DEFAULT_MODELS = {"ollama": "nomic-embed-text-v2-moe", "openai": "text-embedding-3-small", "gemini": "gemini-embedding-001"}


def embedder_from_config(cfg: Config) -> Embedder:
    """cfg.rag.embedder / embed_model. Anahtar ve adres sohbetle ortaktır: cfg.provider.api_keys / base_urls."""
    kind = str(cfg.rag.embedder or "").strip().lower()
    if kind not in DEFAULT_MODELS:
        raise ValueError(t("embed.unknown", name=cfg.rag.embedder, expected=", ".join(DEFAULT_MODELS)))
    model = cfg.rag.embed_model or DEFAULT_MODELS[kind]
    key, url = cfg.provider.api_keys.get(kind), cfg.provider.base_urls.get(kind)
    if kind == "openai":
        embedder = OpenAIEmbedder(model, api_key=key, base_url=url)
    elif kind == "gemini":
        embedder = GeminiEmbedder(model, api_key=key)
    else:
        embedder = OllamaEmbedder(model, host=url or os.environ.get("OLLAMA_BASE_URL"), auto_start=cfg.ollama.auto_start)
    if cfg.local_only and not embedder.local:
        raise ValueError(t("embed.not_local", name=embedder.name))
    return embedder


__all__ = ["embedder_from_config", "DEFAULT_MODELS", "Embedder", "OllamaEmbedder", "OpenAIEmbedder", "GeminiEmbedder", "normalize"]
