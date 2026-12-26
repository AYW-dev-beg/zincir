from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .i18n import t
from .prompts import get_prompt
from .interfaces import SearchEngine
from .settings import RagConfig


@dataclass(frozen=True)
class RagThresholds:
    top_k: int
    min_rrf: float = 0.0
    min_vector: float = 0.0
    min_coverage: float = 0.5

    @classmethod
    def from_config(cls, rag: RagConfig) -> RagThresholds:
        """cfg.rag bölümünden. Bilgi bankası alaka kararını kendi verir; bu eşikler kendi motorunuz (SearchEngine) içindir."""
        return cls(top_k=int(rag.k), min_rrf=float(rag.min_rrf), min_vector=0.5 if rag.min_vector is None else float(rag.min_vector),
                   min_coverage=float(rag.min_coverage))


def is_relevant(result: dict[str, Any], thresholds: RagThresholds) -> bool:
    """Alaka kararı MUTLAK skorlara dayanır (RRF yalnızca sıralamadır):

    - vektör kosinüs benzerliği >= min_vector, ya da
    - tırnaklı ifade eşleşmesi, ya da
    - sözcük eşleşmesi var ve sorgu terimlerinin en az min_coverage'ı eşleşti.
    min_rrf > 0 verilirse ek bir alt sınır olarak uygulanır (varsayılan kapalı).
    """
    if result.get("relevant") is not None:  # bilgi bankası kendi eşiğiyle karar verdiyse (KnowledgeBase)
        return bool(result["relevant"])
    rrf_score = result.get("rrf_score")
    if thresholds.min_rrf > 0 and (float(rrf_score) if rrf_score is not None else 0.0) < thresholds.min_rrf:
        return False

    vec_score = result.get("vector_score")
    if vec_score is not None and float(vec_score) >= thresholds.min_vector:
        return True
    if result.get("matched_phrases"):
        return True
    coverage = result.get("bm25_coverage")
    if coverage is not None and float(result.get("bm25_score") or 0.0) > 0 and float(coverage) >= thresholds.min_coverage:
        return True
    # Ne vektör ne sözcük bilgisi veren (özel/eski) motorlarda eleme yapma.
    return vec_score is None and coverage is None


def print_search_debug(
    results: list[dict[str, Any]],
    thresholds: RagThresholds,
    report: Callable[[str, str], None] | None = None,
) -> None:
    """cfg.debug açıkken arama ayrıntısı report(seviye, mesaj)'e gider; report yoksa bir şey yapılmaz."""
    if report is not None:
        report("report", "\n".join(search_debug_lines(results, thresholds)))


def search_debug_lines(results: list[dict[str, Any]], thresholds: RagThresholds) -> list[str]:
    lines: list[str] = []
    out = lines.append
    if not results:
        out(t("rag.debug_no_results"))
        return lines

    first = results[0]
    weights = first.get("weights_used") or {}
    bm25_w = weights.get("bm25", "-")
    vec_w = weights.get("vector", "-")
    mode = t("rag.debug_phrase_mode") if first.get("has_phrase_query") else t("rag.debug_balanced_mode")
    out(t("rag.debug_header", mode=mode, bm25=bm25_w, vector=vec_w))

    relevant_count = sum(1 for r in results if is_relevant(r, thresholds))
    if relevant_count == 0:
        out(t("rag.debug_none_relevant", min_vector=thresholds.min_vector, min_coverage=thresholds.min_coverage))

    for r in results:
        vec_raw = r.get("vector_score")
        vec_str = f"{float(vec_raw):.4f}" if vec_raw is not None else "0.0000"
        rrf_raw = r.get("rrf_score")
        rrf_str = f"{float(rrf_raw):.6f}" if rrf_raw is not None else "0.000000"
        bm25_raw = r.get("bm25_score")
        bm25_str = f"{float(bm25_raw):.4f}" if bm25_raw is not None else "0.0000"

        out(
            f"#{r.get('rank', '?')} [ID: {r.get('id', '?')}] RRF: {rrf_str} | "
            f"BM25: {bm25_str} (cov {r.get('bm25_coverage', '-')}) | vec: {vec_str} | "
            + t("rag.debug_row", relevant=is_relevant(r, thresholds), text=r.get("text", ""),
                phrases=r.get("matched_phrases"))
        )
    return lines


def retrieve_and_format_context(
    query: str,
    engine: SearchEngine,
    thresholds: RagThresholds,
    report: Callable[[str, str], None] | None = None,
    debug: bool = False,
) -> tuple[bool, str]:
    results = engine.hybrid_search(query, top_k=thresholds.top_k)

    if debug:
        print_search_debug(results, thresholds, report)

    relevant_parts = [
        f"[#{r.get('rank', '?')} | {get_prompt('rag_source', source=r['source']) if r.get('source') else 'ID: ' + str(r.get('id', '?'))}]"
        f"\n{r.get('text', '')}"
        for r in results
        if is_relevant(r, thresholds)
    ]

    if not relevant_parts:
        return False, ""

    return True, "\n\n---\n\n".join(relevant_parts)


def build_prompt(user_input: str, has_context: bool, context_text: str) -> str:
    if not has_context:
        return user_input

    return get_prompt("rag", context=context_text, question=user_input)
