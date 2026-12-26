# İzleme

İki bağımsız hedef var: yerel dosya ve OpenTelemetry. İkisi de varsayılan olarak içerik (prompt/cevap) kaydetmez.

## Yerel dosya (JSONL)

Ek paket gerekmez. Her tur bir satırdır; adımları (`chat`, `retrieve`, `tool`, `code`) `steps` içindedir.

```python
cfg = make_config(trace={"file": "traces.jsonl"})                    # ya da ZINCIR_TRACE_FILE=traces.jsonl
cfg = make_config(trace={"file": "traces.jsonl", "content": True})   # prompt, cevap ve araç verisi de yazılsın
```

Göreli yol `data` klasörü (`cfg.paths.data_dir`) altındadır.

```bash
zincir trace data/traces.jsonl 50      # son 50 turun özeti
```

```python
from zincir.trace_log import read_traces

turlar = read_traces("data/traces.jsonl")
yavas = [t for t in turlar if t["ms"] > 5000]
hatali = [t for t in turlar if t.get("error_kind")]
toplam = sum(t.get("cost") or 0 for t in turlar)
```

| Alan | Anlamı |
|---|---|
| `time`, `session`, `ms` | başlangıç, oturum kimliği (`s.trace_id`), süre |
| `ok`, `error_kind`, `error` | sonuç |
| `provider`, `model`, `input_tokens`, `output_tokens`, `cost` | turun toplamı |
| `steps[].step`, `at_ms`, `ms` | adım, turun başından itibaren başlangıcı, süresi |
| `steps[].phase` | model çağrısının amacı: answer, recovery, code_fix, repair, summary |
| `steps[].tool`, `ok`, `blocked_by` | araç adı ve sonucu |

- Satır tur bitince yazılır; süreç zorla öldürülürse o tur dosyaya girmez.
- Dosyaya yazılamazsa tur etkilenmez, `r.warnings`'e uyarı eklenir.
- Aynı süreçteki paralel oturumlar aynı dosyaya yazabilir. Birden çok süreçte ayrı dosya kullanın.
- Dosya kendiliğinden bölünmez ya da silinmez.

## OpenTelemetry

`pip install "zincir[otel]"` ile zincir, OpenTelemetry GenAI semantik kurallarına uygun span'ler üretir.
Uygulama bir `TracerProvider` kurmadıysa bunlar no-op'tur (maliyetsiz).

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)

# artık her send/asend/send_all... span üretir
```

| Span | Öznitelikler |
|---|---|
| `zincir.turn` | `zincir.provider`, `zincir.model`, `zincir.turn.ok`, `zincir.turn.kind`, `zincir.trusted`, `zincir.cost_usd`, `gen_ai.usage.*`, hata: `error.type` = `error_kind` |
| `zincir.retrieve` | `zincir.rag.top_k`, `zincir.rag.context`, `zincir.rag.context_chars` |
| `chat {model}` (CLIENT) | `gen_ai.operation.name=chat`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `zincir.phase` (answer/recovery/code_fix/repair/summary) |
| `zincir.code.execute` | `zincir.code.executor`, `zincir.code.attempt`, `zincir.code.capabilities`, `zincir.code.success` |
| `execute_tool {ad}` | `gen_ai.operation.name=execute_tool`, `gen_ai.tool.name`, `gen_ai.tool.call.id`, `zincir.tool.ok`, `zincir.tool.blocked_by` |

- İçerik (prompt/cevap) varsayılan olarak kaydedilmez. Açmak için
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true` (`gen_ai.input.messages`, `gen_ai.output.messages`).
  Kişisel veri içerebileceğini unutmayın.
- Kapatmak için `ZINCIR_TRACING=0` (yerel dosyayı etkilemez).
- `send_stream`, `asend`, `abatch` gibi iş parçacığında çalışan çağrılar bağlamı taşır: span'ler uygulamanın
  açık span'inin altında görünür.
- GenAI semantik kuralları henüz "geliştirme" aşamasındadır; öznitelik adları değişebilir.
