"""Bir klasör faturadan tek tablo: paralel okuma, şemalı çıktı, hesabı tutmayanı işaretleme.

    python examples/15_documents_to_csv.py faturalar/      # .txt, .pdf, .docx... (PDF/Word: pip install "zincir[docs]")

Toplamı model değil Python denetler: kalemler + KDV faturadaki toplama eşit değilse satır "kontrol et" olur.
"""
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from zincir import batch
from zincir.documents import load_file


@dataclass
class Kalem:
    ad: str
    adet: float
    birim_fiyat: float


@dataclass
class Fatura:
    """Faturada yazan değerler. Hesap yapma, düzeltme; yazanı aynen aktar. tarih: YYYY-AA-GG."""
    firma: str
    fatura_no: str
    tarih: str
    kalemler: list[Kalem]
    kdv: float
    toplam: float


def denetle(f: Fatura) -> str:
    hesap = sum(k.adet * k.birim_fiyat for k in f.kalemler) + f.kdv
    return "tamam" if abs(hesap - f.toplam) < 0.01 else f"kontrol et: hesaplanan {hesap:.2f}"


klasor = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "faturalar"
dosyalar = sorted(p for p in klasor.iterdir() if p.is_file() and not p.name.startswith("."))
metinler = ["\n".join(d.text for d in load_file(p)) for p in dosyalar]

results = batch([f"Bu faturadaki bilgileri çıkar:\n\n{metin}" for metin in metinler], schema=Fatura, concurrency=4,
                on_error="retry", use_rag=False, trusted_input=False)  # belge dışarıdan gelir: güvenilmez

cikti = Path(os.environ.get("ZINCIR_DATA_DIR", "data")) / "faturalar.csv"
cikti.parent.mkdir(parents=True, exist_ok=True)
with open(cikti, "w", newline="", encoding="utf-8-sig") as dosya:  # utf-8-sig: Excel Türkçe harfleri doğru açar
    tablo = csv.writer(dosya, delimiter=";")
    tablo.writerow(["dosya", "firma", "fatura_no", "tarih", "kdv", "toplam", "durum"])
    for yol, r in zip(dosyalar, results):
        f = r.data
        satir = [f.firma, f.fatura_no, f.tarih, f.kdv, f.toplam, denetle(f)] if r.ok else [""] * 5 + [f"okunamadı: {r.error_kind}"]
        tablo.writerow([yol.name, *satir])
        print(f"{yol.name:<20} {satir[-1]}")

tutarlar = [r.cost for r in results]
print(f"\n{cikti} | {len(results)} belge | maliyet: "
      + ("bilinmiyor" if None in tutarlar else f"{sum(tutarlar):.6f} USD"))
