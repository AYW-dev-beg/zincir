"""Değerlendirme: JSONL vakalarıyla bilgi bankası destekli asistanı ölç, önceki sonuçla karşılaştır."""
import os
from pathlib import Path

from zincir import new_session
from zincir.evals import EvalReport, load_cases, max_cost, run_eval
from zincir.knowledge import KnowledgeBase

here = Path(__file__).parent
if os.environ.get("ZINCIR_EMBEDDER") == "hash":
    from zincir.testing import HashEmbedder as Embedder
    embedder = Embedder()
else:
    from zincir.embeddings import OllamaEmbedder
    embedder = OllamaEmbedder("nomic-embed-text")

kb = KnowledgeBase(embedder)
kb.add_files(here / "data", patterns=("*.md",))

cases = load_cases(here / "data" / "vakalar.jsonl")
report = run_eval(lambda: new_session(knowledge=kb, language="tr"), cases, checks=[max_cost(0.01)], concurrency=3)
print(report.summary())

results_dir = Path(os.environ.get("ZINCIR_DATA_DIR", "data")) / "evals"
previous = results_dir / "son.jsonl"
if previous.exists():
    regressions = report.compare(EvalReport.load_jsonl(previous))
    print("Gerilemeler:", regressions or "yok")
report.save_jsonl(previous)
