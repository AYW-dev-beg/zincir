"""Araç deposu: yalnızca @tool ile işaretli işlevler modele tanıtılır. Terminalde: zincir --tools examples/araclar.py"""
from zincir import tool

STOK = {"kulaklık": 12, "klavye": 0}


def _bul(urun: str) -> int:  # işaretsiz: model bunu görmez
    return STOK.get(urun.strip().lower(), 0)


@tool
def stok_durumu(urun: str) -> dict:
    """Bir ürünün stok adedini verir."""
    return {"urun": urun, "adet": _bul(urun)}


@tool(approve=True)
def stok_guncelle(urun: str, adet: int) -> str:
    """Bir ürünün stok adedini değiştirir."""  # riskli: approve= işlevi verilmeyen oturumda çalışmaz
    STOK[urun.strip().lower()] = adet
    return "güncellendi"
