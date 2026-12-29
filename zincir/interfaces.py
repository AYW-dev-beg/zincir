"""Değiştirilebilir parçaların arayüzleri. Bir parçayı kendi dosyanızla değiştirmek için ilgili arayüze uyan bir
nesne yazıp verin; miras almak gerekmez, diğer dosyalar değişmez.

    Arayüz        Nereye verilir                                 Hazır olanlar
    Memory        new_session(memory=...)                        memory.ChatMemory
    SearchEngine  new_session(knowledge=...)                     knowledge.KnowledgeBase
    Executor      new_session(executor=...)                      executors.LocalExecutor, DockerExecutor
    Embedder      KnowledgeBase(embedder)                        embeddings.Ollama/OpenAI/GeminiEmbedder
    VectorStore   KnowledgeBase(..., store=...)                  vectorstores.InMemoryVectorStore
    Chunker       KnowledgeBase(..., chunker=...)                documents.*Chunker
    Provider      providers.register_provider("ad", kurucu)      providers.* (ortak kod taşıdığı için taban sınıf orada)

Çekirdek modüldür: çalışırken proje içinden yalnızca i18n'i import eder.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, Sequence, runtime_checkable

from .i18n import t

if TYPE_CHECKING:  # yalnızca tip bilgisi
    from .documents import Chunk, Document
    from .executors import ExecutionResult
    from .messages import Message


# ── Hafıza ──
class Memory(Protocol):
    """Oturumun konuşma geçmişi.

    messages_history: modele gönderilecek bağlam (Message listesi; varsa sistem prompt'u ilk mesajdır). Okunur ve
    kayıtlı oturum açılırken atanır.
    Eklenen mesajları değiştirirseniz meta'larını koruyun ("untrusted" işareti kod çalıştırma güvenliğinde kullanılır).

    İsteğe bağlı üyeler (yoksa ilgili özellik atlanır):
        should_summarize() ve summarize_and_reset(complete, summary_prompt)   otomatik özetleme
        total_token, max_token_limit                                          engine her turda günceller
        total_history                                                         kırpılmamış ham geçmiş
        report(seviye, mesaj), on_event(olay)                                 engine kendi işlevlerini atar;
            on_event'i olan hafıza olayları kendisi bildirir (bkz. ChatMemory), olmayanınkini engine kaydeder
    """
    messages_history: list[Message]

    def set_system_prompt(self, system_prompt: str) -> None:
        """Her turda çağrılır: sistem prompt'unu ekler ya da yenisiyle değiştirir (ikinci kez eklemez)."""
        ...

    def add(self, message: Message) -> Any:
        """Geçmişe ekler. message.role: "user" | "assistant" | "system" (ara not: kod sonucu vb.); time dolu gelir."""
        ...

    def clear_history(self) -> None: ...


_MEMORY_MEMBERS = ("messages_history", "set_system_prompt", "add", "clear_history")


def resolve_memory(memory: Any) -> Any:
    """new_session(memory=...) değeri: hazır nesne ya da onu kuran sınıf/işlev. Eksik üye varsa TypeError."""
    if isinstance(memory, type) or (callable(memory) and not hasattr(memory, "add")):
        memory = memory()
    missing = [name for name in _MEMORY_MEMBERS if not hasattr(memory, name)]
    if missing:
        raise TypeError(t("memory.bad_object", type=type(memory).__name__, names=", ".join(missing)))
    return memory


# ── RAG ──
class SearchEngine(Protocol):
    def hybrid_search(self, query: str, top_k: int) -> list[dict[str, Any]]: ...


@runtime_checkable
class Embedder(Protocol):
    name: str  # model kimliği; kayıtlı bilgi bankası farklı bir gömücüyle açılırsa hata verilir
    suggested_min_score: float | None

    def embed(self, texts: Sequence[str], kind: str = "document") -> list[list[float]]: ...


@runtime_checkable
class Chunker(Protocol):
    def split(self, doc: Document) -> list[Chunk]: ...


@runtime_checkable
class VectorStore(Protocol):
    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...

    def search(self, vector: Sequence[float], k: int) -> list[tuple[Chunk, float]]:
        """En benzer k parça ve kosinüs benzerliği (vektörler normalize: iç çarpım)."""
        ...

    def delete(self, chunk_ids: Sequence[str]) -> None: ...

    def chunks(self) -> list[Chunk]:
        """Tüm parçalar (BM25 indeksi ve kayıt için)."""
        ...

    def __len__(self) -> int: ...


# ── Kod çalıştırma ──
@runtime_checkable
class Executor(Protocol):
    name: str

    def run(
        self,
        code: str,
        *,
        timeout: float = 10,
        input_files: Sequence[str] | None = None,
        output_dir: str | None = None,
        prelude: str = "",
    ) -> ExecutionResult:
        """Kodu çalıştırır; istisna fırlatmaz, hatayı ExecutionResult(success=False) olarak döndürür.
        prelude: modelin kodundan önce çalışan güvenilir hazırlık kodu (ör. `from code_helpers import *`)."""
        ...


# ── Motor (session'ın engine'den beklediği) ──
class AssistantEngine(Protocol):
    model_name: str
    provider_name: str

    def ask(
        self,
        prompt: str,
        think_override: Any = None,
        stream_output: bool | None = None,
        on_content: Any = None,
        history_prompt: str | None = None,
        model_name: str | None = None,
        provider_name: str | None = None,
        options: Any = None,
    ) -> str | None: ...

    def ask_result(self, prompt: str, *args: Any, **kwargs: Any) -> Any: ...

    def set_model(self, new_model_name: str, unload_previous: bool | None = None) -> None: ...

    def set_provider(
        self,
        provider_name: str,
        model_name: str | None = None,
        unload_previous: bool | None = None,
    ) -> None: ...

    def clear_history(self) -> None: ...

    def available_providers(self) -> list[str]: ...

    def provider_needs_key(self, name: str) -> bool: ...

    def provider_has_key(self, name: str) -> bool: ...

    def price_label(self, provider: str | None = None, model: str | None = None) -> str: ...

    def session_info(self) -> dict: ...

    def set_session_title(self, title: str | None) -> None: ...


__all__ = ["Memory", "SearchEngine", "Embedder", "Chunker", "VectorStore", "Executor", "AssistantEngine",
           "resolve_memory"]
