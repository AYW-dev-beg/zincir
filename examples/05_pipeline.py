"""Çok adımlı iş akışı: taslak -> eleştiri -> son hâl. Her adım önceki sonuca göre üretilir."""
from zincir import new_session, send_all

KONU = "Küçük bir kafe için Instagram tanıtım metni"
steps = iter([
    f"{KONU} yaz. En fazla 60 sözcük.",
    "Bu metni bir pazarlamacı gözüyle eleştir: 3 madde, her biri tek cümle.",
    "Eleştirileri uygulayarak metnin son hâlini yaz. Yalnızca metni ver.",
])


def next_prompt(previous):
    return next(steps, None)  # None -> döngü biter


s = new_session()
results = send_all(s, next_prompt, on_error=("retry", 2), on_turn=lambda i, prompt, r: print(f"[adım {i + 1}] ok={r.ok}"))
for title, r in zip(["Taslak", "Eleştiri", "Son hâl"], results):
    print(f"\n== {title} ==\n{r.text if r.ok else r.error_kind}")
print(f"\nToplam maliyet: {sum(r.cost or 0 for r in results):.6f} USD")
