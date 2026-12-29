"""Eval yardımcıları."""
from __future__ import annotations

import json

from zincir import new_session
from zincir.evals import (
    Case, CheckOutcome, EvalReport, contains, equals_expected, judge, load_cases, matches, max_cost, not_contains,
    run_eval, schema_ok,
)
from zincir.providers import ProviderAuthError

ANSWERS = {"iade": "İade süresi 14 gündür.", "kargo": "Kargo 49 TL.", "hata": None}


def _fake_answers(fake):
    def reply(call):
        question = call.messages[-1].text.lower()
        if "puanla" in question:  # judge çağrısı
            return json.dumps({"score": 5 if "14" in question else 2, "reason": "gerekçe"})
        for key, answer in ANSWERS.items():
            if key in question:
                return ProviderAuthError("anahtar") if answer is None else answer
        return "bilmiyorum"

    fake.replies, fake._queue = reply, None
    return lambda: new_session("fake", "m")


def test_run_eval_report(fake):
    factory = _fake_answers(fake)
    cases = [
        Case("iade süresi?", checks=[contains("14", "gün")], id="iade"),
        Case("kargo ücreti?", checks=[contains("99")], id="kargo"),
        Case("hata ver", id="hata"),
    ]
    report = run_eval(factory, cases, checks=[max_cost(1.0)], concurrency=3, use_rag=False)
    assert [r.passed for r in report.results] == [True, False, False]
    assert report.pass_rate == 1 / 3 and report.check_rates() == {"max_cost": 1.0, "contains": 0.5}
    kargo = report.results[1].outcomes[-1]
    assert kargo.detail == "eksik: ['99']"
    text = report.summary()
    assert "1/3 passed" in text and "FAIL kargo" in text and "error:auth" in text
    assert "| iade | ✓ |" in report.to_markdown()


def test_save_and_compare(fake, tmp_path):
    factory = _fake_answers(fake)
    good = run_eval(factory, [Case("iade", checks=[contains("14")], id="a")], use_rag=False)
    good.save_jsonl(tmp_path / "onceki.jsonl")
    ANSWERS["iade"] = "Bilmiyorum."
    try:
        worse = run_eval(factory, [Case("iade", checks=[contains("14")], id="a")], use_rag=False)
    finally:
        ANSWERS["iade"] = "İade süresi 14 gündür."
    assert worse.compare(EvalReport.load_jsonl(tmp_path / "onceki.jsonl")) == ["a"]
    assert worse.compare(good) == ["a"]


def test_checks_and_custom(fake):
    factory = _fake_answers(fake)

    def kisa(case, r):
        return len(r.text) < 30

    def puan(case, r):
        return 0.2

    def bozuk(case, r):
        raise RuntimeError("hata")

    [result] = run_eval(factory, [Case("kargo", expected="kargo 49 tl.", checks=[
        equals_expected(), matches(r"\d+ TL"), not_contains("ücretsiz"), kisa, puan, bozuk,
    ])], use_rag=False).results
    outcomes = {o.name: o for o in result.outcomes}
    assert outcomes["equals_expected"].passed and outcomes["matches"].passed and outcomes["not_contains"].passed
    assert outcomes["kisa"].passed and not outcomes["puan"].passed and outcomes["puan"].score == 0.2
    assert not outcomes["bozuk"].passed and "kontrol hatası" in outcomes["bozuk"].detail


def test_schema_case_and_judge(fake):
    from dataclasses import dataclass

    @dataclass
    class Cevap:
        gun: int

    factory = _fake_answers(fake)
    fake.replies = (lambda original: (lambda call: '{"gun": 14}' if "gün sayısı" in call.messages[-1].text
                                      else original(call)))(fake.replies)
    report = run_eval(factory, [
        Case("gün sayısı", expected=Cevap(14), checks=[schema_ok(), equals_expected()], send_kwargs={"schema": Cevap}),
        Case("iade süresi?", checks=[judge(factory, "Doğru süreyi vermeli")]),
    ], use_rag=False)
    assert [r.passed for r in report.results] == [True, True]
    assert report.results[1].outcomes[0].detail.startswith("5/5")


def test_load_cases(tmp_path):
    path = tmp_path / "vakalar.jsonl"
    path.write_text('{"id": "x", "input": "soru", "contains": ["a"], "not_contains": ["b"]}\n\n', encoding="utf-8")
    [case] = load_cases(path)
    assert case.id == "x" and [c.__name__ for c in case.checks] == ["contains", "not_contains"]
    assert isinstance(case.checks[0](case, type("R", (), {"text": "a"})()), CheckOutcome)


def test_load_cases_with_bom(tmp_path):
    (tmp_path / "v.jsonl").write_text('\ufeff{"input": "a\u2028b"}\n', encoding="utf-8")
    assert [c.input for c in load_cases(tmp_path / "v.jsonl")] == ["a\u2028b"]
