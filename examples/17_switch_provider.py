"""Tek konuşma, birden çok sağlayıcı: model değişir, geçmiş korunur.

    python examples/17_switch_provider.py ollama:gemma4:31b-mlx anthropic:claude-haiku-5-5 gemini:gemini-3.1-flash-lite

Her soru sıradaki modele gider. Buluta geçildiğinde önceki konuşma da o sağlayıcıya gönderilir.
"""
import os
import sys

from zincir import new_session

SORULAR = [
    "Adım Deniz. Kadıköy'de küçük bir kafe açıyorum. Bunu aklında tut, tek cümleyle cevap ver.",
    "Kafem için üç isim öner. Yalnızca isimleri yaz.",
    "Bu isimlerden hangisi bana en uygun? Adımı ve semtimi anarak iki cümleyle açıkla.",
]

modeller = sys.argv[1:] or [f"{os.environ.get('ZINCIR_PROVIDER', 'ollama')}:{os.environ.get('ZINCIR_MODEL', '')}"]
s = None
for sira, soru in enumerate(SORULAR):
    saglayici, _, model = modeller[sira % len(modeller)].partition(":")
    if s is None:
        s = new_session(saglayici, model or None, language="tr", status=True)
    else:
        s.set_provider(saglayici, model or None)
    r = s.send(soru, use_rag=False)
    maliyet = "fiyat bilinmiyor" if r.cost is None else f"{r.cost:.6f} USD"
    print(f"\nSiz: {soru}\n{s.provider}/{s.model} ({maliyet}): {r.text if r.ok else r.error}")
