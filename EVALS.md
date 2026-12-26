# Değerlendirme (eval) tarifi

Bir iş akışını değiştirdiğinizde (prompt, model, parça boyutu, sağlayıcı) daha iyi mi kötü mü olduğunu
tahmin etmek yerine ölçün. `zincir.evals` bunun için küçük bir araç seti sunar.

## 1. Vakaları yazın

Gerçek kullanıcı sorularından başlayın: 20–50 vaka çoğu karar için yeterlidir. Kolay vakaların yanına
zor olanları (belgede olmayan, birden çok parçayı birleştiren, yanıltıcı) mutlaka ekleyin.

```jsonl
{"id": "iade-suresi", "input": "Ürünü kaç gün içinde iade edebilirim?", "contains": ["14"]}
{"id": "belgede-yok", "input": "Yurt dışına kargo var mı?", "contains": ["bilgi yok"], "not_contains": ["evet"]}
```

Kodla da yazılabilir:

```python
from zincir.evals import Case, contains, equals_expected, schema_ok

cases = [
    Case("İade süresi?", checks=[contains("14")], id="iade"),
    Case("Faturayı oku: ...", expected=Fatura(...), checks=[schema_ok(), equals_expected()],
         send_kwargs={"schema": Fatura}, id="fatura-1"),
]
```

## 2. Kontrolleri seçin

| Kontrol | Ne zaman |
|---|---|
| `contains`, `not_contains`, `matches` | cevapta olması/olmaması gereken somut bilgi |
| `equals_expected` | yapılandırılmış çıktı (`r.data`) ya da kısa, kesin cevaplar |
| `schema_ok` | çıktı şemaya uydu mu |
| `max_cost`, `max_tokens`, `max_seconds` | bütçe ve gecikme sınırları |
| `judge(oturum, ölçüt)` | serbest metin kalitesi (ölçütü model olan kontrol) |
| kendi fonksiyonunuz `(case, r) -> bool/float` | alanınıza özgü kurallar |

`judge` için değerlendirilen modelden **farklı** (tercihen daha güçlü) bir model kullanın ve sonuçların bir
kısmını elle kontrol edin; judge da yanılabilir.

## 3. Çalıştırın ve kaydedin

```python
from zincir import new_session
from zincir.evals import load_cases, max_cost, run_eval

report = run_eval(lambda: new_session("openai", "gpt-5-mini", knowledge=kb),
                  load_cases("evals/vakalar.jsonl"), checks=[max_cost(0.01)], concurrency=4)
print(report.summary())
report.save_jsonl("evals/sonuclar/2026-12-20.jsonl")
```

Her vaka kendi oturumunda çalışır (geçmiş paylaşılmaz). Bir vaka, tur başarılıysa (`r.ok`) ve tüm
kontrolleri geçerse geçer.

## 4. Karşılaştırın

```python
from zincir.evals import EvalReport

regressions = report.compare(EvalReport.load_jsonl("evals/sonuclar/onceki.jsonl"))
assert not regressions, f"Gerileyen vakalar: {regressions}"
```

## 5. Testlere bağlayın

Ağ gerektirmeyen kontroller için sahte sağlayıcıyla (her PR'da):

```python
from zincir.testing import FakeProvider, use_fake_provider

def test_pipeline_handles_refusal():
    with use_fake_provider(FakeProvider(["Bu konuda bilgim yok."])):
        report = run_eval(lambda: new_session("fake", "m"), cases)
    assert report.pass_rate == 1.0
```

Gerçek modelle (gece ya da sürüm öncesi): ayrı bir iş olarak, eşik koyarak:

```python
assert report.pass_rate >= 0.9 and report.total_cost < 1.0
```

## İpuçları

- Model ya da prompt değiştirirken aynı vaka setini aynı `concurrency` ile çalıştırın; maliyet ve süre de
  karşılaştırmanın parçasıdır.
- Rastgeleliği azaltmak için değerlendirmede düşük sıcaklık kullanın:
  `run_eval(..., options={"temperature": 0})`.
- Başarısız vakaların çıktısını (`report.failures()`) okuyun; bazen kontrol yanlıştır, model değil.
