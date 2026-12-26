"""Bilgi bankası: belgeleri yükle, kaydet, RAG ile soru sor (cevapta kaynak gösterilir)."""
import os
from pathlib import Path

from zincir import new_session, send
from zincir.knowledge import KnowledgeBase


def make_embedder():
    kind = os.environ.get("ZINCIR_EMBEDDER", "ollama")
    if kind == "openai":
        from zincir.embeddings import OpenAIEmbedder
        return OpenAIEmbedder()
    if kind == "gemini":
        from zincir.embeddings import GeminiEmbedder
        return GeminiEmbedder()
    if kind == "hash":  # ağsız deneme (anlamsal değil; yalnızca ortak sözcükler)
        from zincir.testing import HashEmbedder
        return HashEmbedder()
    from zincir.embeddings import OllamaEmbedder
    return OllamaEmbedder("nomic-embed-text")


here = Path(__file__).parent
store_dir = Path(os.environ.get("ZINCIR_DATA_DIR", "data")) / "ornek_kb"
embedder = make_embedder()

if (store_dir / "knowledge.json").exists():
    kb = KnowledgeBase.load(store_dir, embedder)
else:
    kb = KnowledgeBase(embedder)
report = kb.add_files(here / "data", patterns=("*.md",))  # değişmeyen belgeler yeniden gömülmez
kb.save(store_dir)
print(f"eklenen={len(report.added)} güncellenen={len(report.updated)} atlanan={len(report.skipped)} parça={len(kb)}")

s = new_session(knowledge=kb)
for soru in ["300 TL'lik siparişte kargo ücreti ne kadar?", "Açılmış kozmetik ürünü iade edebilir miyim?"]:
    r = send(s, soru + " Cevabında kaynağı belirt.")
    print(f"\nS: {soru}\nC: {r.text if r.ok else r.error_kind}")
    # r.trusted False: RAG bağlamı güvenilmez içerik sayılır (bkz. SECURITY.md)
