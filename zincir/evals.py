"""Değerlendirme (eval): iş akışlarını örnek vakalarla ölçmek ve gerilemeleri yakalamak.

    from zincir import new_session
    from zincir.evals import Case, contains, max_cost, run_eval

    cases = [
        Case("İade süresi kaç gün?", checks=[contains("14")]),
        Case("Kargo ücreti ne kadar?", checks=[contains("49")]),
    ]
    report = run_eval(lambda: new_session("openai", "gpt-5-mini", knowledge=kb), cases,
                      checks=[max_cost(0.01)], concurrency=4)
    print(report.summary())
    report.save_jsonl("evals/son.jsonl")
    regressions = report.compare(EvalReport.load_jsonl("evals/onceki.jsonl"))

Her vaka kendi oturumunda çalışır (geçmiş paylaşılmaz). Bir vakanın geçmesi için tur başarılı (r.ok) olmalı ve
tüm kontroller geçmelidir. Kontrol: callable(case, result) -> bool | float (0..1) | CheckOutcome.
Ölçütü model olan kontrol (judge) için ayrı bir oturum kullanılır; değerlendirilen modelle aynı olmamasına dikkat.
Vakalar JSONL dosyasından da yüklenebilir: {"id", "input", "expected", "contains": [...], "metadata": {...}}.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, Union

from .i18n import t
from .api import ChatSession, TurnResult, send
from .prompts import get_prompt


@dataclass
class Case:
    input: Any
    expected: Any = None
    checks: Sequence[Callable] = ()
    id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    send_kwargs: dict[str, Any] = field(default_factory=dict)  # bu vakaya özel send() argümanları (schema=... vb.)


@dataclass
class CheckOutcome:
    name: str
    passed: bool
    score: float = 0.0  # 0..1
    detail: str = ""


Check = Callable[[Case, TurnResult], Union[bool, float, CheckOutcome]]


@dataclass
class CaseResult:
    case: Case
    result: TurnResult
    outcomes: list[CheckOutcome]
    seconds: float

    @property
    def passed(self) -> bool:
        return self.result.ok and all(o.passed for o in self.outcomes)

    def to_dict(self) -> dict[str, Any]:
        r = self.result
        return {
            "id": self.case.id, "input": self.case.input if isinstance(self.case.input, str) else str(self.case.input),
            "expected": self.case.expected, "passed": self.passed, "ok": r.ok, "error_kind": r.error_kind,
            "output": r.text, "cost": r.cost, "seconds": round(self.seconds, 3),
            "tokens": r.metrics.total_tokens if r.metrics else None,
            "checks": [{"name": o.name, "passed": o.passed, "score": o.score, "detail": o.detail} for o in self.outcomes],
        }


@dataclass
class EvalReport:
    results: list[CaseResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def total_cost(self) -> float:
        return sum(r.result.cost or 0.0 for r in self.results)

    @property
    def mean_seconds(self) -> float:
        return sum(r.seconds for r in self.results) / self.total if self.total else 0.0

    def check_rates(self) -> dict[str, float]:
        """Kontrol adı -> geçme oranı."""
        totals: dict[str, list[bool]] = {}
        for item in self.results:
            for outcome in item.outcomes:
                totals.setdefault(outcome.name, []).append(outcome.passed)
        return {name: sum(v) / len(v) for name, v in totals.items()}

    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed]

    def summary(self) -> str:
        lines = [f"{self.passed}/{self.total} passed ({self.pass_rate:.0%}) | cost {self.total_cost:.4f} USD | "
                 f"mean {self.mean_seconds:.2f}s"]
        lines += [f"  {name}: {rate:.0%}" for name, rate in sorted(self.check_rates().items())]
        for item in self.failures()[:10]:
            reasons = [o.name + (f" ({o.detail})" if o.detail else "") for o in item.outcomes if not o.passed]
            if not item.result.ok:
                reasons.insert(0, f"error:{item.result.error_kind}")
            lines.append(f"  FAIL {item.case.id or repr(item.case.input)}: {', '.join(reasons)}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        rows = [t("evals.table_header"), "|---|---|---|---|---|"]
        for item in self.results:
            checks = ", ".join(f"{'✓' if o.passed else '✗'} {o.name}" for o in item.outcomes) or "-"
            rows.append(f"| {item.case.id or '-'} | {'✓' if item.passed else '✗'} | {checks} | "
                        f"{(item.result.cost or 0):.4f} | {item.seconds:.2f}s |")
        return f"**{self.passed}/{self.total} ({self.pass_rate:.0%})**\n\n" + "\n".join(rows)

    def save_jsonl(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            for item in self.results:
                fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    @staticmethod
    def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
        """Kaydedilmiş bir raporun satırları (compare için)."""
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]

    def compare(self, baseline: EvalReport | Sequence[dict[str, Any]]) -> list[str]:
        """Önceki çalıştırmada geçip şimdi kalan vaka kimlikleri (gerilemeler)."""
        rows = [r.to_dict() for r in baseline.results] if isinstance(baseline, EvalReport) else list(baseline)
        before = {row["id"]: row["passed"] for row in rows if row.get("id")}
        return [r.case.id for r in self.results if r.case.id and before.get(r.case.id) and not r.passed]


# ── kontroller ──
def _named(name: str, function: Check) -> Check:
    function.__name__ = name  # type: ignore[attr-defined]
    return function


def contains(*texts: str, case_sensitive: bool = False, any_of: bool = False) -> Check:
    """Cevap metni verilen metinlerin hepsini (any_of=True: en az birini) içeriyor mu."""
    def check(case: Case, r: TurnResult) -> CheckOutcome:
        hay = r.text if case_sensitive else r.text.lower()
        hits = [t for t in texts if (t if case_sensitive else t.lower()) in hay]
        passed = bool(hits) if any_of else len(hits) == len(texts)
        missing = [t for t in texts if t not in hits]
        return CheckOutcome(check.__name__, passed, len(hits) / len(texts) if texts else 1.0,
                            "" if passed else f"eksik: {missing}")
    return _named("contains", check)


def not_contains(*texts: str, case_sensitive: bool = False) -> Check:
    def check(case: Case, r: TurnResult) -> CheckOutcome:
        hay = r.text if case_sensitive else r.text.lower()
        found = [t for t in texts if (t if case_sensitive else t.lower()) in hay]
        return CheckOutcome(check.__name__, not found, 0.0 if found else 1.0, f"bulundu: {found}" if found else "")
    return _named("not_contains", check)


def matches(pattern: str, flags: int = re.IGNORECASE) -> Check:
    regex = re.compile(pattern, flags)
    return _named("matches", lambda case, r: bool(regex.search(r.text)))


def equals_expected(normalize: Callable[[Any], Any] | None = None) -> Check:
    """r.data (şemalı turda) ya da r.text, case.expected'a eşit mi. normalize: karşılaştırmadan önce uygulanır."""
    def norm(value: Any) -> Any:
        if normalize is not None:
            return normalize(value)
        return " ".join(value.split()).lower() if isinstance(value, str) else value

    def check(case: Case, r: TurnResult) -> CheckOutcome:
        actual = r.data if r.data is not None else r.text
        passed = norm(actual) == norm(case.expected)
        return CheckOutcome(check.__name__, passed, float(passed), "" if passed else f"{actual!r} != {case.expected!r}")
    return _named("equals_expected", check)


def schema_ok() -> Check:
    return _named("schema_ok", lambda case, r: r.ok and r.data is not None)


def max_cost(usd: float) -> Check:
    """Tur maliyeti en fazla usd (fiyatı bilinmeyen modellerde geçer)."""
    return _named("max_cost", lambda case, r: r.cost is None or r.cost <= usd)


def max_tokens(n: int) -> Check:
    return _named("max_tokens", lambda case, r: r.metrics is None or r.metrics.total_tokens <= n)


def max_seconds(seconds: float) -> Check:
    return _named("max_seconds", lambda case, r: r.metrics is None or r.metrics.total_sec <= seconds)


@dataclass
class _Verdict:
    score: int
    reason: str


def judge(session_factory: Callable[[], ChatSession], rubric: str, threshold: int = 4) -> Check:
    """Ölçütü model olan kontrol: ayrı bir oturum cevabı 1-5 arası puanlar (yapılandırılmış çıktı ile).
    rubric: neyin iyi cevap sayılacağı. Puan >= threshold ise geçer. Judge da hata yapabilir; insan örnek
    kontrolüyle birlikte kullanın."""
    def check(case: Case, r: TurnResult) -> CheckOutcome:
        session = session_factory()
        lang = session.language()
        reference = "" if case.expected is None else get_prompt("judge_reference", lang, expected=case.expected)
        prompt = get_prompt("judge", lang, rubric=rubric, question=case.input, reference=reference, answer=r.text)
        verdict = send(session, prompt, schema=_Verdict, use_rag=False)
        if not verdict.ok:
            return CheckOutcome(check.__name__, False, 0.0, t("evals.judge_failed", error=verdict.error_kind))
        score = max(1, min(5, int(verdict.data.score)))
        return CheckOutcome(check.__name__, score >= threshold, (score - 1) / 4, f"{score}/5: {verdict.data.reason}")
    return _named("judge", check)


def _run_check(check: Check, case: Case, r: TurnResult) -> CheckOutcome:
    name = getattr(check, "__name__", type(check).__name__)
    try:
        value = check(case, r)
    except Exception as err:  # kontrol hatası vakayı düşürür, değerlendirmeyi değil
        return CheckOutcome(name, False, 0.0, t("evals.check_failed", error=repr(err)))
    if isinstance(value, CheckOutcome):
        return value
    if isinstance(value, bool):
        return CheckOutcome(name, value, float(value))
    score = float(value)
    return CheckOutcome(name, score >= 0.5, score)


def run_eval(
    session_factory: Callable[[], ChatSession],
    cases: Iterable[Case],
    *,
    checks: Sequence[Check] = (),
    concurrency: int = 4,
    **send_kwargs: Any,
) -> EvalReport:
    """Vakaları (en fazla concurrency kadar paralel) çalıştırır; sıra korunur. send_kwargs tüm vakalara gider."""
    items = list(cases)
    for index, case in enumerate(items, start=1):
        case.id = case.id or f"case-{index}"

    def one(case: Case) -> CaseResult:
        started = time.perf_counter()
        try:
            session = session_factory()
            result = send(session, case.input, **{**send_kwargs, **case.send_kwargs})
        except Exception as err:
            result = TurnResult(ok=False, error=str(err), error_kind="config", exception=err)
        elapsed = time.perf_counter() - started
        outcomes = [_run_check(c, case, result) for c in (*checks, *case.checks)]
        return CaseResult(case, result, outcomes, elapsed)

    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(items) or 1))) as pool:
        return EvalReport(list(pool.map(one, items)))


def load_cases(path: str | Path) -> list[Case]:
    """JSONL: her satır {"id", "input", "expected", "contains": [...], "not_contains": [...], "metadata": {...}}."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8-sig").split("\n"):  # -sig: Not Defteri BOM ekleyebilir
        if not line.strip():
            continue
        row = json.loads(line)
        case_checks: list[Check] = []
        if row.get("contains"):
            case_checks.append(contains(*row["contains"]))
        if row.get("not_contains"):
            case_checks.append(not_contains(*row["not_contains"]))
        if row.get("matches"):
            case_checks.append(matches(row["matches"]))
        cases.append(Case(row["input"], row.get("expected"), case_checks, str(row.get("id", "")), row.get("metadata") or {}))
    return cases


__all__ = [
    "Case", "CheckOutcome", "CaseResult", "EvalReport", "run_eval", "load_cases",
    "contains", "not_contains", "matches", "equals_expected", "schema_ok", "max_cost", "max_tokens", "max_seconds",
    "judge",
]
