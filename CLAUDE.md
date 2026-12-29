# zincir

Geliştiriciler için iş akışı odaklı LLM kütüphanesi (Python 3.10+, Apache 2.0, erken sürüm). Kullanıcı akışı
`main.py`'de yazar; oturum, hafıza, sağlayıcı farkları, araçlar ve maliyet kütüphanededir.
Kullanım ve dosya düzeni: `README.md`. Güvenlik: `SECURITY.md`.

## Repo ve yayın

- Bu repo geliştirme reposudur (`zincir-dev`); yayın `zincir` reposundan ve PyPI'dan elle yapılır. README ve
  `pyproject.toml` bağlantıları bilerek `zincir`'e gider.
- `main`'e doğrudan yazma: dal + PR aç. Sürümü yalnızca istenince artır.

## Komutlar

```bash
pip install -e ".[dev]"            # CI ile aynısı: pip install -e ".[all,dev]" fastapi httpx
pytest                             # ağ, Ollama ve API anahtarı gerekmez
pytest tests/test_architecture.py  # yalnızca import kuralları
python tools/update_prices.py      # fiyatları yenile; sonra git diff zincir/prices.json
```

Sağlayıcı paketleri kurulu değilse ilgili testler atlanır. Sağlayıcı kodu değiştiyse `[all,dev]` ile çalıştır.

## Çalışma biçimi

- Kısa ve doğrudan cevap ver; bilinen tasarımı yeniden anlatma.
- Birden çok dosyaya yayılan işte önce kısa plan, onaydan sonra kod. Küçük düzeltmede doğrudan kod.
- Küçük adımlar; istenmeyen davranış değişikliği ve ilgisiz düzenleme yapma.
- İş bitince değişen dosyaları birer cümleyle listele, test sonucunu yaz.
- Fikirde sorun görürsen uygulamadan önce söyle.

## Mimari

Katmanlar: `api` / `cli` -> `session` -> `engine` -> özellik dosyaları -> çekirdek. `aio` ve `ui`, `session`'a `api`
üzerinden gider; `ui` ayrıca `engine` ve `tool_runner`'ı kullanır.

- Bir özellik = bir dosya. `engine.py` yalnızca sırayla çağırır; iş mantığı özellik dosyasına yazılır.
- Özellik dosyaları birbirini, `engine`'i ya da `session`'ı import etmez. Çekirdeği herkes import edebilir.
- Alt modülü yalnızca sahibi import eder (ör. `sandbox` <- `code_runner`, `executors`).
- Kesin liste `tests/test_architecture.py`'dedir. Yeni dosyanın katmanını oraya yaz; testi geçirmek için kuralı gevşetme.
- Her şey değiştirilebilir olmak zorunda değil. Takılabilir parçalar `interfaces.py`'dedir (sağlayıcı hariç: `providers.py`,
  `register_provider`); normalizasyon, maliyet ve metrikler sabittir.

## Ne nereye yazılır

| Değişiklik | Yer |
|---|---|
| Ayar, varsayılan değer | `settings.py`, ilgili bölüm (`cfg.rag.k`) |
| Modele giden metin | `prompts.py`, tr ve en birlikte |
| Kullanıcının gördüğü hata, uyarı, durum | `i18n_messages.py`, tr ve en birlikte; kodda `t("anahtar")` |
| Hazır araç | `tools.py`, `@tool`; docstring modele gider: kısa ve İngilizce |
| Araç şeması, onayı, çalıştırması | `tool_runner.py` |
| Sağlayıcı farkı | `providers.py`, ilgili adaptör |
| Sürüm | yalnızca `zincir/__init__.py` |

Yer tutucular (`{ad}`) iki dilde aynı olmalı; testler denetler.

## Bozulmaması gerekenler

- Çekirdeğin zorunlu bağımlılığı yok. Yeni paket gerekiyorsa `pyproject.toml`'da ekstra grup olur ve kullanıldığı yerde
  import edilir.
- `send` model, ağ ve şema hatasında istisna fırlatmaz; `TurnResult` döner. Karar metne değil `error_kind`'a göre verilir.
- Kütüphane yüzeyinde `print`/`input` yok; bunlar terminal tarafına aittir (`cli`, `console`, etkileşimli komutlar,
  `__main__`, `ui` ve `trace_log`'un terminal çıktısı, `api.prompt()`).
- Araçlar yalnızca adı ya da işlevi verilince modele tanıtılır. Güvenilmeyen turda `approve` yoksa hiç çalışmaz.
- Kod çalıştırma varsayılan olarak kapalı. `LocalExecutor` güvenlik sınırı değildir, öyleymiş gibi yazma.
- `local_only`: her model çağrısının hedefi `engine._require_local`'dan geçer. Yeni bir çağrı yolu eklersen onu da geçir.
- "untrusted" işaretini taşıyan mesaj `meta`'sını koru.
- `ui` yalnızca 127.0.0.1'i dinler, dışarıdan hiçbir şey yüklemez, API anahtarını sayfaya göndermez.
- Metin dosyalarında ve alt süreçlerde kodlamayı açıkça UTF-8 ver (Windows'ta varsayılan cp1254 olabilir). JSONL'i
  `splitlines()` ile değil `split("\n")` ile böl: metindeki U+2028 satırı bozar.

## Yazım

- Genel API adları İngilizce; Türkçe takma ad ekleme. Yorum ve docstring'ler Türkçe (hazır araçların docstring'i hariç).
- Genel API değişirse README, `llms.txt` ve ilgili örnek de değişir. README'deki Python blokları testte sırayla çalışır;
  çalışmaması gerekenin üstüne `<!-- çalıştırma -->` konur. README'de depo dosyalarına tam GitHub adresiyle bağlan.
- Yeni davranışa test ekle: `make_session` / `fake` fixture'ları (`tests/conftest.py`) ve `zincir.testing.FakeProvider`.

## Alınmış kararlar (yeniden açma, gerekçen varsa önce sor)

- LiteLLM paketi yok: sağlayıcılar kendi adaptörlerimiz, fiyatlar `prices.json`. `update_prices.py` yalnızca açık fiyat
  listesini okur.
- Kod çalıştırıcı olarak yalnızca yerel ve Docker; e2b gibi uzak servis yok.
- Eski ayar adları için uyumluluk katmanı yok.
- `zincir ui` denemek ve tanıtmak için basit bir yüz; asıl ürün kütüphane. Geniş kitle için sadeleştirilmez.
- Mobilde yerel model çalıştırmak öncelik değil.
