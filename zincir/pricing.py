"""Model bazlı fiyatlar (USD / 1M token). Kaynak sırası:

1. cfg.provider.prices (settings.py): kendi fiyatlarınız; her zaman önceliklidir.
2. prices.json: pakete gömülü liste (LiteLLM'in açık fiyat listesinden; güncelleme: tools/update_prices.py).

Tablo biçimi:
    {"openai": {"gpt-4o-mini": {"input": 0.15, "output": 0.60}},
     "anthropic": {"claude-sonnet-4": (3.0, 15.0)},     # tarihli sürümler (…-20250514) bu anahtarla eşleşir
     "ollama": {"*": {"input": 0, "output": 0}}}        # "*" = sağlayıcının tüm modelleri
Uzun istemde fiyatı değişen model: (girdi, çıktı, eşik, girdi_uzun, çıktı_uzun). İstemi eşikten uzun olan çağrının tamamı
uzun fiyattan sayılır; her model çağrısı ayrı değerlendirilir.

Eşleşme sırası: tam model adı > tarih/latest ekli sürüm > "*". Önek eşleşmesi bilerek yoktur
("gpt-4o" anahtarı "gpt-4o-mini" fiyatı olarak kullanılmaz). İki kaynakta da yoksa fiyat bilinmiyor demektir (None).

Gömülü fiyatlar TAHMİNİDİR: liste tarihi builtin_prices_date(); önbellek indirimi ve toplu işlem tarifeleri
hesaba katılmaz. Kesin tutar için sağlayıcının faturasına bakın.
"""
from __future__ import annotations

import functools
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Optional

from .i18n import t

_DATED_SUFFIX = r"[-@]?(?:\d{8}|\d{4}-\d{2}-\d{2}|latest)"


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float
    long_above: Optional[int] = None  # istem bundan uzunsa aşağıdaki fiyatlar geçerli; None -> tek fiyat
    long_input_per_m: float = 0.0
    long_output_per_m: float = 0.0

    def cost(self, prompt_tokens: int, generation_tokens: int) -> float:
        per_m = (self.input_per_m, self.output_per_m)
        if self.long_above is not None and prompt_tokens > self.long_above:
            per_m = (self.long_input_per_m, self.long_output_per_m)
        return prompt_tokens / 1_000_000 * per_m[0] + generation_tokens / 1_000_000 * per_m[1]


def parse_price(entry: Any) -> Optional[Price]:
    long: tuple = ()
    if isinstance(entry, dict):
        raw_in, raw_out = entry.get("input"), entry.get("output")
    elif isinstance(entry, (list, tuple)) and len(entry) in (2, 5):
        raw_in, raw_out, *long = entry
    else:
        return None
    try:
        tier = (int(long[0]), float(long[1]), float(long[2])) if long else ()
        return Price(float(raw_in), float(raw_out), *tier)
    except (TypeError, ValueError):
        return None


def find_price(table: Optional[dict], provider: str, model: str) -> Optional[Price]:
    models = (table or {}).get((provider or "").strip().lower())
    if not isinstance(models, dict):
        return None
    wanted = (model or "").strip().lower()
    entries = {str(key).strip().lower(): value for key, value in models.items()}
    if wanted in entries:
        return parse_price(entries[wanted])
    for key, entry in entries.items():
        if key != "*" and re.fullmatch(re.escape(key) + _DATED_SUFFIX, wanted):
            return parse_price(entry)
    return parse_price(entries["*"]) if "*" in entries else None


@functools.lru_cache(maxsize=1)
def _builtin() -> dict:
    """Gömülü prices.json; ilk ihtiyaçta bir kez okunur."""
    return json.loads(pathlib.Path(__file__).with_name("prices.json").read_text(encoding="utf-8"))


def builtin_prices_date() -> str:
    """Gömülü fiyat listesinin tarihi (YYYY-AA-GG)."""
    return _builtin()["updated"]


def resolve_price(prices: Optional[dict], provider: str, model: str) -> Optional[Price]:
    """cfg.provider.prices > gömülü liste > None (bilinmiyor)."""
    return find_price(prices, provider, model) or find_price(_builtin()["prices"], provider, model)


def format_price(price: Optional[Price]) -> str:
    if price is None:
        return t("price.undefined")
    return t("price.format", input=f"{price.input_per_m:g}", output=f"{price.output_per_m:g}")
