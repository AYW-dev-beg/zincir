# Örnekler

Her örnek tek başına çalışır. Sağlayıcı ve model ortam değişkenlerinden okunur:

```bash
export ZINCIR_PROVIDER=openai ZINCIR_MODEL=gpt-5-mini OPENAI_API_KEY=sk-...
# ya da yerel: export ZINCIR_PROVIDER=ollama ZINCIR_MODEL=qwen3:8b
python examples/01_quickstart.py
```

Anahtarınız `.env` dosyasındaysa önce terminale yükleyin: `set -a; source .env; set +a`

| Dosya | Konu |
|---|---|
| `01_quickstart.py` | tek soru, metrikler, hata kodları |
| `02_streaming.py` | `send_stream` ile canlı akış ve iptal |
| `03_structured_output.py` | dataclass şemasıyla bilgi çıkarma (`r.data`) |
| `04_knowledge_base.py` | belgelerden bilgi bankası + RAG, kaynak gösterme |
| `05_pipeline.py` | `send_all` ile çok adımlı iş akışı (taslak → eleştiri → son hâl) |
| `06_async_batch.py` | `abatch` ile paralel sınıflandırma |
| `07_image_input.py` | görsel girdi |
| `08_code_execution.py` | model kodu: onay, denetim, çalıştırıcı seçimi |
| `09_fastapi_sse.py` | web: güvenilmeyen girdi + `astream` ile SSE (fastapi gerekir) |
| `10_eval.py` | vakalarla değerlendirme ve gerileme kontrolü |
| `11_custom_memory.py` | hazır hafıza yerine kendi hafıza sınıfın |
| `12_tools.py` | araçlar: model Python işlevlerini çağırır, riskli olan onaydan geçer |
| `13_tool_file.py` | hazır araçlar ve araçları ayrı dosyada tutmak (`araclar.py`, `@tool`) |
| `14_storyboard.py` | fikir → senaryo → sahneler → HTML taslak → onay → üretime hazır görsel/video prompt'ları |
| `15_documents_to_csv.py` | bir klasör faturadan CSV; toplamı tutmayan satır işaretlenir |
| `16_compare_models.py` | 12 soru farklı modellerde: doğruluk, maliyet, süre |
| `17_switch_provider.py` | aynı konuşma farklı sağlayıcılarda sürer; `status=True` ile durum yazısı |

`04` ve `10` gömme modeli için `ZINCIR_EMBEDDER` okur: `ollama` (varsayılan), `openai`, `gemini`.
