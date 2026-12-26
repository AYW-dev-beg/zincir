"""Paralel sınıflandırma: her yorum kendi oturumunda, en fazla 4 eşzamanlı istek."""
import asyncio
from dataclasses import dataclass
from typing import Literal

from zincir import abatch


@dataclass
class Duygu:
    etiket: Literal["olumlu", "olumsuz", "nötr"]
    gerekce: str


YORUMLAR = [
    "Kargo çok hızlı geldi, ürün harika!",
    "Ürün kırık geldi, iade süreci de çok uzun sürdü.",
    "Fiyatına göre idare eder.",
    "Müşteri hizmetleri sorunumu hemen çözdü, teşekkürler.",
    "Renk fotoğraftakinden farklı çıktı.",
]


async def main():
    results = await abatch(
        [f"Bu yorumun duygusunu sınıflandır: {y}" for y in YORUMLAR],
        concurrency=4,
        schema=Duygu,
        on_error=("retry", 2),
        use_rag=False,
    )
    for yorum, r in zip(YORUMLAR, results):
        label = r.data.etiket if r.ok else f"hata:{r.error_kind}"
        print(f"{label:>8} | {yorum}")


asyncio.run(main())
