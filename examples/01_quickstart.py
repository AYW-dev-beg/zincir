"""Tek soru: cevap, metrikler ve hata kodları."""
from zincir import new_session, send

s = new_session()  # ZINCIR_PROVIDER / ZINCIR_MODEL / <SAĞLAYICI>_API_KEY ortam değişkenlerinden

r = send(s, "Python'da liste ile demet (tuple) arasındaki fark nedir? İki cümleyle anlat.")
if r.ok:
    print(r.text)
    m = r.metrics
    print(f"\n[{r.provider}/{r.model}] {m.prompt_tokens}+{m.generation_tokens} token, {m.total_sec}s, maliyet: {r.cost}")
else:
    # Metne değil, çevrilmeyen koda bakın: rate_limit, auth, timeout, connection, empty...
    print(f"Hata ({r.error_kind}, yeniden denenebilir={r.retryable}): {r.error}")

# Aynı oturum geçmişi hatırlar:
r2 = send(s, "Peki hangisi daha hızlı?")
print("\n" + (r2.text if r2.ok else f"Hata: {r2.error_kind}"))
