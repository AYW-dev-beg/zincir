"""Fikirden storyboard'a: senaryo -> sahneler -> ucuz taslak (HTML) -> onay -> üretime hazır prompt'lar.

    python examples/14_storyboard.py "Yağmurda kaybolan bir robot evini arıyor"

Görsel/video modeli çağrılmaz; pahalı üretimden önce hikâye ve sahneler ucuz metin aşamasında düzeltilir.
Karakter görünümü tek yerde tutulur ve her sahnenin prompt'una aynen eklenir, böylece sahneler arasında değişmez.
"""
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Literal

from zincir import new_session


@dataclass
class Karakter:
    ad: str
    gorunum_en: str


@dataclass
class Figur:
    emoji: str
    x: int
    y: int
    boyut: int


@dataclass
class Sahne:
    baslik: str
    eylem: str
    gorsel_en: str
    karakterler: list[str]
    kamera: Literal["wide shot", "medium shot", "close-up", "aerial shot"]
    sure_sn: int
    gok_rengi: str
    zemin_rengi: str
    figurler: list[Figur]


@dataclass
class Film:
    baslik: str
    stil_en: str
    karakterler: list[Karakter]
    sahneler: list[Sahne]


SAHNELE = """Bu hikâyeyi 4-6 sahneye böl.
- *_en alanları İngilizce, diğerleri Türkçe.
- gorunum_en: karakterin değişmeyen dış görünümü. gorsel_en: yalnızca o sahnede görünen şey; görünümü tekrarlama.
- Sahnedeki karakterler listesinde karakterlerin adını aynen yaz.
- Renkler #rrggbb. figurler: kaba taslak için 1-5 emoji; x ve y yüzde (0-100, y=0 üst), boyut 5-50."""

fikir = " ".join(sys.argv[1:]) or "Yağmurda kaybolan küçük bir robot evini arıyor"
klasor = Path(os.environ.get("ZINCIR_DATA_DIR", "data")) / "storyboard"
s = new_session(system_prompt="Kısa film yazarı ve storyboard sanatçısısın. Somut, görülebilir şeyler yaz.")
maliyetler = []


def adim(ad, istek, **kwargs):
    r = s.send(istek, use_rag=False, **kwargs)
    maliyetler.append((ad, r.cost))
    if not r.ok:
        print(f"{ad} başarısız ({r.error_kind}): {r.error}")
    return r


def renk(deger, varsayilan):
    return deger if re.fullmatch(r"#[0-9a-fA-F]{6}", deger) else varsayilan


def sinirla(deger, alt, ust):
    return max(alt, min(ust, deger))


def kare(no, sahne):
    figurler = "".join(
        f'<text x="{sinirla(f.x, 0, 100) * 1.6}" y="{sinirla(f.y, 0, 100) * 0.9}" font-size="{sinirla(f.boyut, 5, 50)}" '
        f'text-anchor="middle" dominant-baseline="central">{escape(f.emoji[:8])}</text>' for f in sahne.figurler)
    return f"""<article><svg viewBox="0 0 160 90" role="img" aria-label="{escape(sahne.eylem)}">
<rect width="160" height="90" fill="{renk(sahne.gok_rengi, '#b8d4e8')}"/>
<rect y="60" width="160" height="30" fill="{renk(sahne.zemin_rengi, '#8a9a7b')}"/>{figurler}</svg>
<h2>{no}. {escape(sahne.baslik)}</h2><p>{escape(sahne.eylem)}</p>
<small>{escape(sahne.kamera)} · {sahne.sure_sn} sn</small></article>"""


def taslak_yaz(film):
    klasor.mkdir(parents=True, exist_ok=True)
    yol = klasor / "storyboard.html"
    kareler = "\n".join(kare(no, sahne) for no, sahne in enumerate(film.sahneler, 1))
    yol.write_text(f"""<!DOCTYPE html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>{escape(film.baslik)}</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 16px;color:#222;background:#fff}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:28px}}
svg{{width:100%;border-radius:6px;display:block}}h2{{font-size:18px;margin:12px 0 4px}}p{{margin:0 0 4px}}small{{color:#666}}
</style><h1>{escape(film.baslik)}</h1><main>{kareler}</main></html>""", encoding="utf-8")
    return yol


def uretim_promptu(film, sahne):
    gorunum = {k.ad: k.gorunum_en for k in film.karakterler}
    kisiler = "; ".join(f"{ad}: {gorunum[ad]}" for ad in sahne.karakterler if ad in gorunum)
    return ". ".join(p.strip().rstrip(".") for p in (film.stil_en, sahne.kamera, sahne.gorsel_en, kisiler) if p.strip())


def onay_al(film):
    """Boş satır onaylar; "3: daha karanlık olsun" yalnızca 3. sahneyi yeniden yazdırır."""
    while True:
        cevap = input("\nOnay için Enter, düzeltmek için ör. '3: daha karanlık olsun': ").strip()
        if not cevap:
            return
        no, _, notu = cevap.partition(":")
        if not (no.strip().isdigit() and 1 <= int(no) <= len(film.sahneler) and notu.strip()):
            print(f"Biçim: sahne no (1-{len(film.sahneler)}), iki nokta, notunuz.")
            continue
        sira = int(no) - 1
        guncel = json.dumps(asdict(film.sahneler[sira]), ensure_ascii=False)
        r = adim(f"düzeltme (sahne {no.strip()})", f"{no}. sahnenin güncel hâli:\n{guncel}\n\nYalnızca bu sahneyi şu nota göre "
                 f"yeniden yaz, alan kuralları aynı: {notu.strip()}", schema=Sahne)
        if r.ok:
            film.sahneler[sira] = r.data
            print("Güncellendi, sayfayı yenileyin:", taslak_yaz(film))


def main():
    r = adim("senaryo", f"Şu fikirden en fazla 150 sözcüklük, başı ve sonu olan bir hikâye yaz: {fikir}")
    if r.ok:
        print(r.text, "\n")
        r = adim("sahneler", SAHNELE, schema=Film)
    if r.ok:
        film = r.data
        print("Taslak:", taslak_yaz(film))
        if sys.stdin.isatty():  # terminal yoksa (test, otomasyon) onay beklenmez
            onay_al(film)
        promptlar = [{"sahne": no, "sure_sn": sh.sure_sn, "prompt": uretim_promptu(film, sh)}
                     for no, sh in enumerate(film.sahneler, 1)]
        yol = klasor / "promptlar.json"
        yol.write_text(json.dumps(promptlar, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Prompt'lar:", yol)

    print("\nMaliyet (USD)")
    for ad, tutar in maliyetler:
        print(f"  {ad:<22} {'bilinmiyor' if tutar is None else f'{tutar:.6f}'}")
    if all(tutar is not None for _, tutar in maliyetler):
        print(f"  {'toplam':<22} {sum(tutar for _, tutar in maliyetler):.6f}")


main()
