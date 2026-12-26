"""Model kodu çalıştırma: onay işlevi, statik denetim ve güvene göre çalıştırıcı seçimi.

Kod çalıştırma varsayılan olarak kapalıdır. Açmadan önce SECURITY.md'yi okuyun.
"""
from zincir import new_session, send
from zincir.settings import make_config


def approve(code: str, attempt: int) -> bool:
    """Kendi onay mantığınız: burada yalnızca kısa ve dosya yazmayan kodlara izin veriliyor."""
    print(f"--- deneme {attempt} için önerilen kod ---\n{code}\n---")
    return len(code) < 2000 and "open(" not in code


# code.executor="auto": güvenilir tur -> yerel sandbox, güvenilmeyen tur -> Docker (yoksa çalıştırılmaz)
config = make_config(code={"executor": "auto", "require_approval": ("file_write",)})
s = new_session(config=config, code_policy=approve)

r = send(s, "1'den 100'e kadar asal sayıların toplamını Python koduyla hesapla. Kodu ```python bloğunda ver.",
         use_rag=False)
print(r.text if r.ok else r.error_kind)
for run in r.code_runs:
    status = "çalıştı" if run.approved else f"çalıştırılmadı ({run.blocked_by})"
    print(f"[deneme {run.attempt}] {status} | çalıştırıcı={run.executor or '-'} | yetenekler={run.capabilities}")
    if run.output:
        print(f"  çıktı: {run.output[:200]}")

# Web kullanıcısından gelen bir mesaj güvenilmezdir: auto modda Docker yoksa kod çalışmaz.
r2 = send(s, "Aynı hesabı 1000'e kadar yap.", trusted=False, use_rag=False)
print(f"\ngüvenilmeyen tur: trusted={r2.trusted}, kod denemeleri={[(c.blocked_by, c.executor) for c in r2.code_runs]}")
