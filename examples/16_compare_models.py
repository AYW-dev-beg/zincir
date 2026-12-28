"""Aynı iş, farklı modeller: doğruluk, maliyet ve süre yan yana.

    python examples/16_compare_models.py ollama:qwen3:8b openai:gpt-5-mini

Argüman verilmezse ortam değişkenlerindeki model ölçülür. Kendi vakalarınızla denemek için VAKALAR ve BELGELER'i değiştirin.
"""
import os
import sys
from collections import Counter
from pathlib import Path

from zincir import new_session
from zincir.evals import load_cases, run_eval

VERI = Path(__file__).parent / "data"
VAKALAR = VERI / "karsilastirma.jsonl"  # hesap, sınır değeri, istisna ve belgede olmayan bilgi soruları
BELGELER = [VERI / "kargo.md", VERI / "iade.md"]

talimat = "Yalnızca bu belgelere göre, kısa cevap ver. Cevap belgelerde yoksa yalnızca 'bilgi yok' yaz.\n\n" + "\n\n".join(b.read_text(encoding="utf-8") for b in BELGELER)
modeller = sys.argv[1:] or [f"{os.environ.get('ZINCIR_PROVIDER', 'ollama')}:{os.environ.get('ZINCIR_MODEL', '')}"]

print(f"{'model':<32} {'doğru':>7} {'maliyet (USD)':>14} {'ort. süre':>10}")
for ad in modeller:
    saglayici, _, model = ad.partition(":")
    rapor = run_eval(lambda: new_session(saglayici, model or None, system_prompt=talimat, language="tr"),
                     load_cases(VAKALAR), concurrency=2, use_rag=False)
    tutarlar = [x.result.cost for x in rapor.results]
    maliyet = "bilinmiyor" if None in tutarlar else f"{sum(tutarlar):.6f}"
    print(f"{ad:<32} {f'{rapor.passed}/{rapor.total}':>7} {maliyet:>14} {rapor.mean_seconds:>8.1f} s")
    for hata, adet in Counter(x.result.error for x in rapor.failures() if not x.result.ok).items():
        print(f"    ✗ {adet} soru çalışmadı: {hata}")
    for x in rapor.failures():
        if x.result.ok:
            print(f"    ✗ {x.case.id}: {x.result.text[:80]}".replace("\n", " "))
