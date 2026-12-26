"""Hazır araç (adıyla), araclar.py'deki araçlar ve buradaki işlev birlikte kullanılır."""
from pathlib import Path

from zincir import new_session


def kargo_ucreti(tutar: float) -> int:
    """Sipariş tutarına göre kargo ücretini (TL) hesaplar."""
    return 0 if tutar >= 500 else 50


s = new_session(tools=["current_time", Path(__file__).with_name("araclar.py"), kargo_ucreti])
r = s.send("Kulaklık stokta var mı, 300 TL'lik siparişte kargo ne kadar tutar?", use_rag=False)
print(r.text if r.ok else (r.error_kind, r.error))
for run in r.tool_runs:
    print(f"  {run.name}({run.arguments}) -> {run.output}")
