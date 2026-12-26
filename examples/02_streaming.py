"""Canlı akış: parçalar geldikçe yazdır, belirli bir uzunluktan sonra durdur."""
from zincir import new_session, send_stream
from zincir.events import Notice, TextDelta, ThinkingDelta, TurnDone

s = new_session()
limit = 400  # karakter; aşılırsa akışı durdur (gelen kısım korunur)
received = 0

with send_stream(s, "Bana İstanbul hakkında kısa bir hikâye anlat.") as stream:
    for event in stream:
        if isinstance(event, ThinkingDelta):
            continue  # düşünme metnini göstermek isterseniz burada
        if isinstance(event, TextDelta):
            print(event.text, end="", flush=True)
            received += len(event.text)
            if received > limit:
                stream.cancel()
        elif isinstance(event, Notice) and event.level == "warn":
            print(f"\n[uyarı] {event.message}")
        elif isinstance(event, TurnDone):
            r = event.result
            print(f"\n\n[bitti] ok={r.ok} kesildi={r.interrupted} karakter={len(r.text)}")
