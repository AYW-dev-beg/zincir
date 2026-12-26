"""Araçlar: model Python işlevlerini çağırır; riskli olan (iade) onaydan geçer."""
from zincir import new_session

SIPARISLER = {1042: {"urun": "kulaklık", "durum": "kargoda"}, 1043: {"urun": "klavye", "durum": "teslim edildi"}}


def siparis_durumu(no: int) -> dict:
    """Numarası verilen siparişin ürününü ve durumunu getirir."""
    return SIPARISLER.get(no, {"hata": "sipariş bulunamadı"})


def iade_baslat(no: int, neden: str) -> str:
    """Sipariş için iade süreci başlatır."""
    return f"{no} numaralı sipariş için iade açıldı ({neden})."


def onay(cagri) -> bool:
    return cagri.name != "iade_baslat"  # gerçek uygulamada: kullanıcıya sor


s = new_session(tools=[siparis_durumu, iade_baslat], approve=onay)
r = s.send("1042 numaralı siparişim nerede?", use_rag=False)
print(r.text if r.ok else (r.error_kind, r.error))
for run in r.tool_runs:
    print(f"  {run.name}({run.arguments}) -> {run.output}" + (f"  [engellendi: {run.blocked_by}]" if run.blocked_by else ""))
