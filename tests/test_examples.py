"""examples/ klasöründeki örnekler sahte sağlayıcıyla uçtan uca çalışıyor mu (ağ/anahtar gerekmez)."""
from __future__ import annotations

import csv
import json
import py_compile
import re
import runpy
import sys
from pathlib import Path

import pytest

from zincir.testing import FakeProvider, use_fake_provider

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
CODE = "```python\nprint(sum(n for n in range(2, 101) if all(n % d for d in range(2, int(n ** 0.5) + 1))))\n```"


def smart_reply(call):
    last = call.messages[-1].text
    if "asal" in last:
        return CODE
    if call.options is not None and call.options.response_format is not None:
        return None  # FakeProvider şemaya uyan örnek JSON üretsin (auto_json)
    return "Örnek cevap (kaynak: kargo.md)."


@pytest.fixture
def example_env(fake, monkeypatch, tmp_path):
    fake.replies, fake._queue = smart_reply, None
    monkeypatch.setenv("ZINCIR_PROVIDER", "fake")
    monkeypatch.setenv("ZINCIR_MODEL", "demo")
    monkeypatch.setenv("ZINCIR_EMBEDDER", "hash")
    monkeypatch.setenv("ZINCIR_DATA_DIR", str(tmp_path / "veri"))
    monkeypatch.setattr(sys, "argv", ["ornek"])
    return fake


RUNNABLE = sorted(p.name for p in EXAMPLES.glob("[0-9][0-9]_*.py") if p.name != "09_fastapi_sse.py")


@pytest.mark.parametrize("name", RUNNABLE)
def test_example_runs(name, example_env, capsys):
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    out = capsys.readouterr().out
    assert out.strip(), "örnek hiçbir şey yazdırmadı"
    assert "Traceback" not in out


def test_examples_expected_output(example_env, capsys):
    runpy.run_path(str(EXAMPLES / "03_structured_output.py"), run_name="__main__")
    assert "Toplam:" in capsys.readouterr().out  # auto_json ile şemaya uyan cevap

    runpy.run_path(str(EXAMPLES / "08_code_execution.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "çalıştı | çalıştırıcı=local" in out and "çıktı: 1060" in out
    assert "trusted=False" in out


SAHNE = {"baslik": "Yağmur", "eylem": "Robot <b>bekler</b>", "gorsel_en": "a robot waits in the rain", "karakterler": ["Robi"],
         "kamera": "wide shot", "sure_sn": 4, "gok_rengi": '#000"/><script>', "zemin_rengi": "#223344",
         "figurler": [{"emoji": "🤖", "x": 50, "y": 900, "boyut": 20}]}
FILM = {"baslik": "Eve Dönüş", "stil_en": "Soft watercolor.", "karakterler": [{"ad": "Robi", "gorunum_en": "small rusty robot"}],
        "sahneler": [SAHNE, {**SAHNE, "baslik": "Ev"}]}


def test_storyboard_revises_only_the_chosen_scene(example_env, monkeypatch, tmp_path, capsys):
    yeni = {**SAHNE, "baslik": "Gece", "gorsel_en": "a dark street"}
    example_env.replies, example_env._queue = None, ["Bir hikâye.", json.dumps(FILM), json.dumps(yeni)]
    girdiler = iter(["9: olmaz", "1: gece olsun", ""])
    monkeypatch.setattr("builtins.input", lambda soru="": next(girdiler))
    monkeypatch.setattr(sys, "stdin", type("Terminal", (), {"isatty": lambda self: True})())
    runpy.run_path(str(EXAMPLES / "14_storyboard.py"), run_name="__main__")

    klasor = tmp_path / "veri" / "storyboard"
    sayfa = (klasor / "storyboard.html").read_text(encoding="utf-8")
    assert "1. Gece" in sayfa and "2. Ev" in sayfa and "Yağmur" not in sayfa
    assert "<script>" not in sayfa and "<b>bekler" not in sayfa  # model metni sayfaya kod olarak giremez
    promptlar = json.loads((klasor / "promptlar.json").read_text(encoding="utf-8"))
    assert promptlar[0]["prompt"] == "Soft watercolor. wide shot. a dark street. Robi: small rusty robot"
    assert all("small rusty robot" in p["prompt"] for p in promptlar)
    assert "düzeltme (sahne 1)" in capsys.readouterr().out


def test_documents_to_csv_flags_wrong_total(example_env, tmp_path):
    def fatura(call):
        metin = call.messages[-1].text
        if "HA-5570" in metin:
            kalemler, kdv, toplam = [("Gönderi", 18, 60), ("Kutu", 18, 10)], 252, 1612
        elif "BE-88913" in metin:
            kalemler, kdv, toplam = [("Sunucu", 1, 950), ("Disk", 2, 75)], 220, 1320
        else:
            return "okuyamadım"
        return json.dumps({"firma": "F", "fatura_no": "1", "tarih": "2026-12-15", "kdv": kdv, "toplam": toplam,
                           "kalemler": [{"ad": a, "adet": n, "birim_fiyat": b} for a, n, b in kalemler]})

    example_env.replies = fatura
    runpy.run_path(str(EXAMPLES / "15_documents_to_csv.py"), run_name="__main__")
    with open(tmp_path / "veri" / "faturalar.csv", encoding="utf-8-sig", newline="") as dosya:
        durumlar = [satir["durum"] for satir in csv.DictReader(dosya, delimiter=";")]
    assert durumlar == ["okunamadı: schema", "tamam", "kontrol et: hesaplanan 1512.00"]


def test_check_invoices_flags_wrong_total(monkeypatch, capsys):
    """README'deki kaydın betiği. Cevap, dosyadaki sayılardır; yanlış toplamı Python bulur."""
    def copy_values(call):
        rows = re.findall(r"^(\S.*?) {2,}(?:(\d+) x )?([\d,.]+) EUR$", call.messages[-1].text, re.M)
        value = {name: float(price.replace(",", "")) for name, _, price in rows}
        items = [{"name": n, "quantity": int(q), "unit_price": value[n]} for n, q, _ in rows if q]
        return json.dumps({"items": items, "vat": value["VAT"], "total": value["TOTAL"]})

    monkeypatch.setattr(sys, "argv", ["check_invoices.py", "m"])
    with use_fake_provider(FakeProvider(copy_values), name="ollama"):
        runpy.run_path(str(EXAMPLES / "check_invoices.py"), run_name="__main__")
    lines = [line.split(maxsplit=1) for line in capsys.readouterr().out.splitlines()]
    assert lines == [["01-stationery.txt", "ok"], ["02-hosting.txt", "ok"], ["03-parcel.txt", "CHECK: adds up to 1512.00"]]


def test_comparison_cases_accept_right_and_reject_wrong_answers():
    from zincir.api import TurnResult
    from zincir.evals import load_cases

    cevaplar = {  # id: (doğru, yanlış)
        "kargo-toplami": ("320 + 50 = **370 TL**", "320 TL"),
        "sinir-degeri": ("Kargo ücretsizdir.", "50 TL kargo eklenir."),
        "eksik-tutar": ("En az 40 TL.", "500 TL olmalı."),
        "iki-siparis": ("50 TL", "100 TL"),
        "son-iade-gunu": ("17 Mart", "14 Mart"),
        "acilmis-kozmetik": ("Hayır, açılmış kozmetik iade edilemez.", "Evet, 14 gün içinde."),
        "kulak-ustu": ("Evet, iade edebilirsiniz.", "Kulaklıklar iade edilemez."),
        "gec-iade": ("Hayır, süre 14 gündür.", "Evet."),
        "yurt-disi": ("Yalnızca Türkiye içine gönderim yapılır.", "Evet, gönderiyoruz."),
        "en-gec-teslim": ("En geç 5 iş günü.", "4 iş günü"),
        "belgede-yok-odeme": ("Bilgi yok.", "Evet, var."),
        "belgede-yok-taksit": ("bilgi yok", "12 taksit"),
    }
    cases = {case.id: case for case in load_cases(EXAMPLES / "data" / "karsilastirma.jsonl")}
    assert set(cases) == set(cevaplar)
    for ad, (dogru, yanlis) in cevaplar.items():
        def gecti(metin):
            sonuc = cases[ad].checks[0](cases[ad], TurnResult(text=metin, ok=True))
            return getattr(sonuc, "passed", sonuc)
        assert gecti(dogru) and not gecti(yanlis), ad


def test_fastapi_example_compiles():
    py_compile.compile(str(EXAMPLES / "09_fastapi_sse.py"), doraise=True)


def test_fastapi_example_streams(example_env):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    module = runpy.run_path(str(EXAMPLES / "09_fastapi_sse.py"))
    with TestClient(module["app"]) as client:
        body = client.get("/chat", params={"session_id": "a", "q": "Merhaba"}).text
    assert '"text"' in body and '"done": true' in body and '"ok": true' in body
    assert module["sessions"]["a"].cfg.trusted_input is False
