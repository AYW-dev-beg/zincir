"""Yapılandırılmış çıktı: serbest metinden dataclass'a bilgi çıkarma."""
from dataclasses import dataclass
from typing import Literal, Optional

from zincir import new_session, send


@dataclass
class Kalem:
    ad: str
    adet: int
    birim_fiyat: float


@dataclass
class Siparis:
    """Bir müşteri mesajından çıkarılan sipariş."""
    musteri: str
    kalemler: list[Kalem]
    teslimat: Literal["standart", "hızlı"]
    not_: Optional[str]


MESAJ = """Merhaba, ben Ayşe Yılmaz. 2 adet kablosuz mouse (tanesi 350 TL) ve 1 adet klavye (1200 TL)
almak istiyorum. Hızlı teslimat olsun lütfen, kapıcıya bırakabilirsiniz."""

s = new_session()
r = send(s, f"Bu mesajdaki siparişi çıkar:\n{MESAJ}", schema=Siparis)
if r.ok:
    siparis: Siparis = r.data
    toplam = sum(k.adet * k.birim_fiyat for k in siparis.kalemler)
    print(siparis)
    print(f"Toplam: {toplam:.2f} TL")
else:
    print(f"Çıkarılamadı ({r.error_kind}): {r.error}\nSon cevap: {r.text[:200]}")
