"""RAG arayüzleri: yükleyiciler, parçalayıcılar, gömücüler, vektör deposu, KnowledgeBase ve oturum entegrasyonu."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from zincir import new_session, send
from zincir import vectorstores
from zincir.documents import Chunk, Document, LineChunker, RecursiveChunker, load_file, load_path
from zincir.embeddings import GeminiEmbedder, OllamaEmbedder, OpenAIEmbedder
from zincir.knowledge import KnowledgeBase, RetrievedChunk, read_doc_list
from zincir.testing import HashEmbedder
from zincir.vectorstores import InMemoryVectorStore

LOREM = ("Zincir bir kütüphanedir. " * 10 + "\n\n") * 6


# ── parçalayıcılar ──
def test_recursive_chunker_limits_and_overlap():
    doc = Document(LOREM, metadata={"source": "a.md"})
    chunks = RecursiveChunker(chunk_size=200, overlap=40).split(doc)
    assert len(chunks) > 1 and all(len(c.text) <= 200 for c in chunks)
    for c in chunks:
        assert doc.text[c.metadata["start"]:c.metadata["end"]] == c.text  # konumlar doğru
    starts = [c.metadata["start"] for c in chunks]
    ends = [c.metadata["end"] for c in chunks]
    assert any(s < e for s, e in zip(starts[1:], ends[:-1]))  # örtüşme var
    assert chunks[0].metadata["source"] == "a.md" and [c.index for c in chunks] == list(range(len(chunks)))


def test_recursive_chunker_keeps_small_paragraphs_together():
    doc = Document("Birinci paragraf.\n\nİkinci paragraf.")
    [chunk] = RecursiveChunker(chunk_size=200, overlap=0).split(doc)
    assert chunk.text == "Birinci paragraf.\n\nİkinci paragraf."


def test_recursive_chunker_hard_splits_long_words():
    chunks = RecursiveChunker(chunk_size=60, overlap=0).split(Document("x" * 150))
    assert [len(c.text) for c in chunks] == [60, 60, 30]


def test_chunker_validation():
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=10)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, overlap=60)


def test_line_chunker_legacy_behaviour():
    chunks = LineChunker().split(Document("bir\n\n  iki  \nüç"))
    assert [c.text for c in chunks] == ["bir", "iki", "üç"]


# ── yükleyiciler ──
def test_text_html_csv_json_loaders(tmp_path):
    (tmp_path / "a.md").write_text("# Başlık\n\nİçerik", encoding="utf-8")
    (tmp_path / "b.html").write_text("<html><head><title>Sayfa</title><style>x{}</style></head>"
                                     "<body><p>Merhaba</p><script>kötü()</script><p>dünya</p></body></html>",
                                     encoding="utf-8")
    (tmp_path / "c.csv").write_text("ad;fiyat\nkalem;5\n", encoding="utf-8")
    (tmp_path / "d.json").write_text('{"anahtar": "değer"}', encoding="utf-8")
    (tmp_path / "e.txt").write_bytes("Türkçe ığüşöç".encode("cp1254"))
    html_doc = load_file(tmp_path / "b.html")[0]
    assert html_doc.text == "Merhaba\n\ndünya" and html_doc.title == "Sayfa"
    assert load_file(tmp_path / "c.csv")[0].text == "ad: kalem; fiyat: 5"
    assert "değer" in load_file(tmp_path / "d.json")[0].text
    assert load_file(tmp_path / "e.txt")[0].text == "Türkçe ığüşöç"  # cp1254 yedek kodlama


def test_load_path_directory_skips_hidden(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "alt").mkdir()
    (tmp_path / "alt" / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.txt").write_text("gizli", encoding="utf-8")
    (tmp_path / "resim.png").write_bytes(b"\x89PNG")
    assert sorted(d.text for d in load_path(tmp_path)) == ["a", "b"]
    with pytest.raises(FileNotFoundError):
        load_path(tmp_path / "yok")


def test_docx_loader(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("İade süresi 14 gündür.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Kargo", "Ücretsiz"
    document.save(tmp_path / "politika.docx")
    text = load_file(tmp_path / "politika.docx")[0].text
    assert "İade süresi 14 gündür." in text and "Kargo | Ücretsiz" in text


def test_pdf_loader_pages(monkeypatch, tmp_path):
    pages = [SimpleNamespace(extract_text=lambda: "Birinci sayfa"), SimpleNamespace(extract_text=lambda: ""),
             SimpleNamespace(extract_text=lambda: "Üçüncü sayfa")]
    fake = SimpleNamespace(PdfReader=lambda path: SimpleNamespace(pages=pages, metadata=None))
    monkeypatch.setitem(sys.modules, "pypdf", fake)
    (tmp_path / "k.pdf").write_bytes(b"%PDF")
    docs = load_file(tmp_path / "k.pdf")
    assert [(d.text, d.metadata["page"]) for d in docs] == [("Birinci sayfa", 1), ("Üçüncü sayfa", 3)]
    assert docs[0].id.endswith("#p1")
    chunk = Chunk("x", docs[1].id, metadata=docs[1].metadata)
    assert chunk.source == "k.pdf s.3"


def test_pdf_loader_missing_dependency(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    (tmp_path / "k.pdf").write_bytes(b"%PDF")
    with pytest.raises(ImportError, match="zincir\\[docs\\]"):
        load_file(tmp_path / "k.pdf")


# ── vektör deposu ──
@pytest.mark.parametrize("use_numpy", [True, False])
def test_in_memory_store(monkeypatch, tmp_path, use_numpy):
    if not use_numpy:
        monkeypatch.setattr(vectorstores, "_numpy", lambda: None)
    store = InMemoryVectorStore()
    chunks = [Chunk("a", "d"), Chunk("b", "d", 1), Chunk("c", "d", 2)]
    store.add(chunks, [[1, 0], [0, 1], [0.6, 0.8]])
    assert [c.text for c, _ in store.search([1, 0], 2)] == ["a", "c"]
    store.delete([chunks[0].id])
    assert len(store) == 2 and store.search([1, 0], 1)[0][0].text == "c"
    with pytest.raises(ValueError):
        store.add([Chunk("x", "d", 9)], [[1, 0, 0]])
    store.save(tmp_path / "s")
    loaded = InMemoryVectorStore.load(tmp_path / "s")
    assert [c.text for c in loaded.chunks()] == ["b", "c"] and loaded.dim == 2


# ── KnowledgeBase ──
FAQ = {
    "iade": "İade süresi teslimattan itibaren 14 gündür. Ürün kullanılmamış olmalıdır.",
    "kargo": "Kargo 500 TL üzeri siparişlerde ücretsizdir, altında 49 TL ücret alınır.",
    "garanti": "Elektronik ürünlerde garanti süresi 2 yıldır ve fatura gereklidir.",
}


def make_kb(**kwargs) -> KnowledgeBase:
    kb = KnowledgeBase(HashEmbedder(), **kwargs)
    kb.add_texts(list(FAQ.values()), metadatas=[{"source": f"{k}.md"} for k in FAQ], ids=list(FAQ))
    return kb


def test_retrieve_finds_relevant_chunk():
    kb = make_kb()
    results = kb.retrieve("iade süresi kaç gün", k=2)
    assert isinstance(results[0], RetrievedChunk) and results[0].chunk.doc_id == "iade"
    assert results[0].relevant is True and results[0].source == "iade.md"
    assert results[0].bm25_coverage > 0 and results[0].vector_score is not None


def test_phrase_query_boosts_keyword_match():
    kb = make_kb()
    [top] = kb.retrieve('"fatura gereklidir"', k=1)
    assert top.chunk.doc_id == "garanti" and top.matched_phrases == ["fatur gerek"]  # stem_len=5


def test_add_is_incremental():
    emb = HashEmbedder()
    kb = KnowledgeBase(emb)
    first = kb.add_texts(["bir", "iki"], ids=["a", "b"])
    assert first.added == ["a", "b"] and first.chunks == 2
    again = kb.add_texts(["bir", "iki değişti"], ids=["a", "b"])
    assert again.skipped == ["a"] and again.updated == ["b"]
    assert emb.calls[-1] == ("document", 1)  # yalnızca değişen gömüldü
    assert len(kb) == 2 and kb.remove("a") and not kb.remove("a") and len(kb) == 1


def test_add_files_and_source(tmp_path):
    (tmp_path / "sss.md").write_text("Kargo ücretsizdir.\n\nİade 14 gün.", encoding="utf-8")
    kb = KnowledgeBase(HashEmbedder())
    report = kb.add_files(tmp_path)
    assert report.added == [str(tmp_path / "sss.md")]
    assert kb.retrieve("kargo")[0].source == "sss.md"


def test_save_and_load(tmp_path):
    kb = make_kb()
    kb.save(tmp_path / "kb")
    loaded = KnowledgeBase.load(tmp_path / "kb", HashEmbedder())
    assert len(loaded) == 3 and loaded.retrieve("garanti süresi")[0].chunk.doc_id == "garanti"
    assert loaded.add_texts([FAQ["iade"]], ids=["iade"]).skipped == ["iade"]  # kayıt hatırlanır
    with pytest.raises(ValueError, match="gömülmüş"):
        KnowledgeBase.load(tmp_path / "kb", HashEmbedder(dim=128))


def test_keyword_search_can_be_disabled():
    kb = make_kb(keyword_search=False)
    assert all(r.bm25_score == 0 for r in kb.retrieve("kargo"))


def test_empty_kb_and_query():
    kb = KnowledgeBase(HashEmbedder())
    assert kb.retrieve("bir şey") == [] and make_kb().retrieve("   ") == []


def test_custom_store_protocol():
    calls = []

    class Store(InMemoryVectorStore):
        def search(self, vector, k):
            calls.append(k)
            return super().search(vector, k)

    kb = make_kb(store=Store())
    kb.retrieve("kargo", k=3)
    assert calls == [20]  # candidate havuzu


# ── gömücüler (sahte istemcilerle; ağ yok) ──
def test_ollama_embedder_prefixes_and_dimensions():
    seen = []
    client = SimpleNamespace(embed=lambda model, input: seen.append((model, input)) or {"embeddings": [[3, 4, 0]] * len(input)})
    emb = OllamaEmbedder("nomic-embed-text", client=client, dimensions=2)
    [vec] = emb.embed(["selam"], kind="query")
    assert seen == [("nomic-embed-text", ["search_query: selam"])] and vec == [0.6, 0.8]
    emb.embed(["belge"])
    assert seen[-1][1] == ["search_document: belge"] and emb.name == "ollama:nomic-embed-text:2"
    assert OllamaEmbedder("bge-m3", client=client).document_prefix == ""


def test_missing_ollama_embedding_model_says_how_to_get_it():
    class Missing(Exception):
        status_code = 404

    def embed(**kwargs):
        raise Missing("model not found")
    with pytest.raises(ValueError, match="ollama pull nomic-embed-text"):
        OllamaEmbedder("nomic-embed-text", client=SimpleNamespace(embed=embed)).embed(["x"])


def test_openai_embedder_batches_and_order():
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        data = [SimpleNamespace(index=i, embedding=[1.0, float(i)]) for i in range(len(kwargs["input"]))]
        return SimpleNamespace(data=list(reversed(data)))  # sıra karışık gelse de düzeltilir

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    vectors = OpenAIEmbedder(client=client, batch_size=2, dimensions=64).embed(["a", "b", "c"])
    assert [len(r["input"]) for r in requests] == [2, 1] and requests[0]["dimensions"] == 64
    assert vectors[0] == [1.0, 0.0]


def test_gemini_embedder_task_types():
    pytest.importorskip("google.genai")
    seen = []

    def embed_content(model, contents, config):
        seen.append(config.task_type)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0]) for _ in contents])

    emb = GeminiEmbedder(client=SimpleNamespace(models=SimpleNamespace(embed_content=embed_content)))
    emb.embed(["d"]), emb.embed(["q"], kind="query")
    assert seen == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


def test_openai_embedder_needs_key(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        OpenAIEmbedder().embed(["x"])


# ── oturum entegrasyonu ──
def test_session_with_knowledge(fake):
    fake._queue.append("14 gün")
    s = new_session("fake", "m", knowledge=make_kb())
    r = send(s, "İade süresi kaç gün?")
    sent = fake.calls[0].messages[-1].text
    assert "kaynak: iade.md" in sent and FAQ["iade"] in sent
    assert "garanti" not in sent.lower() or "kaynak: garanti.md" in sent
    assert not r.trusted  # RAG bağlamı güvenilmez


def test_session_with_retrieve_only_object(fake):
    fake._queue.append("ok")

    class Retriever:
        def retrieve(self, query, k):
            return [RetrievedChunk(Chunk("özel bilgi", "x", metadata={"source": "ozel.txt"}), 1, 1.0, relevant=True)]

    s = new_session("fake", "m", knowledge=Retriever())
    send(s, "soru")
    assert "kaynak: ozel.txt" in fake.calls[0].messages[-1].text


def test_irrelevant_results_are_not_injected(fake):
    fake._queue.append("bilmiyorum")
    s = new_session("fake", "m", knowledge=make_kb(min_vector_score=0.99))
    r = send(s, "uzay mekiği yakıtı")
    assert "<BAĞLAM>" not in fake.calls[0].messages[-1].text and r.trusted


def test_invalid_knowledge_object(fake):
    with pytest.raises(TypeError):
        new_session("fake", "m", knowledge=object())


def test_list_file_embedder_from_config(monkeypatch, tmp_path):
    from zincir import embeddings
    from zincir.knowledge import kb_from_list_file
    from zincir.settings import make_config
    from zincir.testing import HashEmbedder

    calls = []
    for name in ("OllamaEmbedder", "OpenAIEmbedder", "GeminiEmbedder"):
        def embed(self, texts, kind="document"):
            calls.append((self.name, kind))
            return HashEmbedder().embed(texts, kind)
        monkeypatch.setattr(getattr(embeddings, name), "embed", embed)
    (tmp_path / "a.md").write_text("Ankara başkenttir.", encoding="utf-8")
    (tmp_path / "load_files_to_rag.txt").write_text("a.md\n", encoding="utf-8")

    def build(**rag):
        return kb_from_list_file(make_config(env=False, rag=rag, paths={"data_dir": str(tmp_path)},
                                             provider={"api_keys": {"openai": "anahtar"}}))

    first = build()
    assert first.embedder.name == "ollama:nomic-embed-text-v2-moe" and first.min_vector_score == 0.5
    calls.clear()
    second = build(embedder="openai")  # gömücü değişti: baştan gömülür, eşik modele göre
    assert calls == [("openai:text-embedding-3-small", "document")] and second.min_vector_score == 0.3
    assert second.embedder._api_key == "anahtar"
    calls.clear()
    assert build(embedder="openai", min_vector=0.4).min_vector_score == 0.4 and calls == []
    assert build(embedder="gemini", embed_model="ozel").embedder.name == "gemini:ozel"
    with pytest.raises(ValueError, match="uzay"):
        build(embedder="uzay")


# ── bozuk ya da alışılmadık dosyalar ──
def test_line_separator_in_text_survives_save(tmp_path):
    kb = KnowledgeBase(HashEmbedder())
    kb.add_texts(["iade\u2028süresi"])
    kb.save(tmp_path / "kb")
    assert KnowledgeBase.load(tmp_path / "kb", HashEmbedder()).retrieve("iade")[0].text == "iade\u2028süresi"


def test_single_column_and_empty_csv(tmp_path):
    (tmp_path / "a.csv").write_text("isim\nAli\nVeli\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("", encoding="utf-8")
    assert load_file(tmp_path / "a.csv")[0].text == "isim: Ali\nisim: Veli"
    assert load_file(tmp_path / "b.csv") == []


def test_unreadable_file_does_not_stop_the_folder(tmp_path):
    (tmp_path / "iyi.md").write_text("iade 14 gün", encoding="utf-8")
    (tmp_path / "bozuk.json").write_text("{bozuk", encoding="utf-8")
    kb = KnowledgeBase(HashEmbedder())
    with pytest.warns(UserWarning, match="bozuk.json"):
        report = kb.add_files(tmp_path)
    assert len(report.added) == 1 and list(report.failed) == [str(tmp_path / "bozuk.json")]
    with pytest.raises(ValueError):  # adı açıkça verilen dosya: hata gizlenmez
        kb.add_files(tmp_path / "bozuk.json")


def test_sync_keeps_embedded_version_of_unreadable_file(tmp_path):
    path = tmp_path / "a.json"
    path.write_text('{"iade": "14 gün"}', encoding="utf-8")
    kb = KnowledgeBase(HashEmbedder())
    kb.sync_files([tmp_path])
    path.write_text("{yarım", encoding="utf-8")
    report = kb.sync_files([tmp_path])
    assert list(report.failed) == [str(path)] and not report.removed and len(kb) == 1


def test_list_file_with_bom(tmp_path):
    (tmp_path / "liste.txt").write_text("\ufeffa.md\n", encoding="utf-8")
    assert read_doc_list(str(tmp_path / "liste.txt")) == [str(tmp_path / "a.md")]


def test_parallel_sessions_share_list_file_kb(fake, tmp_path, monkeypatch):
    """batch: belgeler bir kez gömülür ve her soru belgeyle cevaplanır (geçici dosyalar çakışmaz)."""
    import time

    from zincir import batch, embeddings

    documents = []

    def embed(self, texts, kind="document"):
        if kind == "document":
            documents.append(len(texts))
            time.sleep(0.05)  # diğer oturumlar da bu sırada başlasın
        return HashEmbedder().embed(texts, kind)

    monkeypatch.setattr(embeddings.OllamaEmbedder, "embed", embed)
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "iade.txt").write_text("iade süresi 14 gün", encoding="utf-8")
    (data / "load_files_to_rag.txt").write_text("iade.txt\n", encoding="utf-8")
    results = batch(["iade süresi kaç gün"] * 8, "fake", "m", concurrency=8)
    assert all(r.ok and not r.warnings for r in results) and documents == [1]
    assert all("14 gün" in call.messages[-1].text for call in fake.calls)
    assert [f.name for f in (data / "rag_kb").glob("*.tmp")] == []


def test_missing_file_inside_rag_is_reported(make_session, tmp_path, monkeypatch):
    """Liste dosyası varken başka bir dosyanın eksikliği "RAG kapalı" sanılmaz."""
    from zincir import knowledge

    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "load_files_to_rag.txt").write_text("a.txt\n", encoding="utf-8")

    def broken(cfg, report=None):
        raise FileNotFoundError("eksik.bin")

    monkeypatch.setattr(knowledge, "kb_from_list_file", broken)
    r = make_session("cevap").send("soru")
    assert r.ok and any("eksik.bin" in w for w in r.warnings)
