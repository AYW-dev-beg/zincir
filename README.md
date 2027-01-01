# zincir

**A small Python library for LLM workflows.** You write the flow in `main.py`; zincir handles sessions, memory,
providers, retries, tools and cost.

![A local model reads three invoices with no internet access; Python flags the one whose total is wrong](https://github.com/AYW-dev-beg/zincir/raw/main/docs/invoice-check.gif)

The script in this recording: [check_invoices.py](https://github.com/AYW-dev-beg/zincir/blob/main/examples/check_invoices.py)

```bash
pip install "zincir[all]"         # or only one: [ollama], [openai], [anthropic], [gemini]
```

```python
from zincir import new_session

def order_status(order_id: int) -> str:
    """Returns the status of an order."""
    return "shipped"

s = new_session("ollama", "qwen3:8b", tools=[order_status])
r = s.send("Where is order 1042?")
print(r.text if r.ok else r.error)
print(r.cost, r.cost_parts)       # every model call in the turn, including retries and summaries
```

- **One API** for Ollama, OpenAI-compatible services, Anthropic and Gemini.
- **Real cost per turn**, broken down by step.
- **Tools are plain functions.** Mark risky ones with `@tool(approve=True)` and they never run without approval.
- **Runs fully offline** with Ollama. The core has no required dependencies.
- **Keep data on your device:** `local_only=True` refuses every model call that would leave it.
- **Try it in the browser:** `zincir ui`. When a chat works, get it as a `main.py`.

Letting an AI assistant write your workflow? Give it [llms.txt](https://github.com/AYW-dev-beg/zincir/blob/main/llms.txt) first.

Messages are in English or Turkish. The detailed guide below is in Turkish. The API may change before 1.0.

---

İş akışı odaklı LLM kütüphanesi. Siz `main.py`'de akışı yazarsınız; oturum, hafıza, sağlayıcı farkları, yeniden
deneme, maliyet ve kayıt kütüphanededir.

```python
from zincir import new_session

s = new_session("openai", "gpt-5-mini")
r = s.send("RAG nedir? Bir cümleyle.")
print(r.text if r.ok else r.error)
```

> Durum: erken sürüm. API 1.0'a kadar değişebilir.

**İçindekiler:** [Kurulum](#kurulum) · [Temel kullanım](#temel-kullanım) · [Tarifler](#tarifler) ·
[Hata yönetimi](#hata-yönetimi) · [Ayarlar](#ayarlar) · [Güvenlik](#güvenlik) · [İzleme](#akışı-izleme-ve-ölçme) ·
[Kendi parçanı takmak](#kendi-parçanı-takmak) · [Bilinmesi gerekenler](#bilinmesi-gerekenler) ·
[Test](#test) · [Dosya düzeni](#dosya-düzeni)

## Kurulum

Python 3.10+ gerekir.

```bash
pip install "zincir[openai]"      # ya da "zincir[ollama,rag]", "zincir[all]"
```

| Ek | Ne için |
|---|---|
| `ollama` | yerel modeller |
| `openai` | OpenAI ve uyumlu servisler: Groq, DeepSeek, vLLM, OpenRouter, Together, Mistral |
| `anthropic` | Claude |
| `gemini` | Gemini |
| `rag` | bilgi bankası (numpy + Ollama gömme) |
| `docs` | PDF ve Word okuma |
| `schema` | sözlük olarak verilen JSON şemalarında tam doğrulama |
| `otel` | OpenTelemetry |
| `all` | yukarıdakilerin hepsi |

Çekirdeğin zorunlu bağımlılığı yoktur; yalnızca kullandığınız sağlayıcının paketi gerekir.

Anahtarı ortam değişkeniyle verin (`<SAĞLAYICI>_API_KEY`) ya da `new_session(api_key=...)` ile:

```bash
export OPENAI_API_KEY=sk-...
export ZINCIR_PROVIDER=openai ZINCIR_MODEL=gpt-5-mini     # verilirse new_session() argümansız çalışır
```

`zincir` ve `zincir ui` komutları çalıştığınız klasördeki `.env` dosyasından `*_API_KEY`, `ZINCIR_PROVIDER`, `ZINCIR_MODEL`,
`ZINCIR_LANG`, `ZINCIR_NUM_CTX` ve `ZINCIR_LOCAL_ONLY` değerlerini okur; ayarlı olanı değiştirmez. Kendi `main.py`'nizde `.env` okunmaz, önce
terminale yükleyin: `set -a; source .env; set +a`.

Hiçbir şey verilmezse sağlayıcı yerel Ollama'dır; sunucu kapalıysa kendiliğinden başlatılır, model olarak cihazda yüklü
olanlardan en son indirileni seçilir (`s.model`). Yeni model indirince seçim değişir: kalıcı işlerde modeli yazın. Terminalde sohbet için `zincir` yazmanız yeterli.

### Tarayıcıda denemek

```bash
zincir ui                          # araçlarla: zincir ui --tools araclar.py
```

Sohbet, dosya ve görsel ekleme, model ve araç seçimi, araç onayı, her adımın süresi ve maliyeti tek sayfada. Model listesi sağlayıcının kendisinden gelir
(bulut sağlayıcısını seçince API anahtarınızla istenir, sohbet gönderilmez); adı yaklaşık da yazabilirsiniz: `sonet 5.6`. **Kodu al**,
sohbeti yineleyen bir `main.py` verir. Ek paket gerekmez ve sayfa dışarıdan hiçbir şey yüklemez: Ollama ile internetsiz
çalışır. Bellek azsa (telefon) bağlam penceresini küçültün: `zincir ui --context 4096`.
Tek kullanıcı içindir, yalnızca bu cihazdan açılır (telefonda Termux dahil); sayfa kod isterse terminalde yazar. Belgelerin metni doğrudan mesaja eklenir (dosya başına
60.000 karakter); daha büyükleri için bilgi bankası kullanın.

Dolu bir sohbette cihaz dışındaki bir modele geçerseniz, önceki mesajlar gönderilmeden önce sorulur. Buluta geçişi tamamen
kapatmak için: `zincir ui --local-only`.

### Akışı yapay zekâya yazdırmak

[llms.txt](https://github.com/AYW-dev-beg/zincir/blob/main/llms.txt) dosyasını yapay zekâ asistanınıza verin, sonra ne
istediğinizi anlatın. zincir yeni olduğu için asistan onu tanımaz; dosya doğru işlevleri ve sık yapılan hataları gösterir.
Çıkan kodu birkaç gerçek örnekle deneyin.

## Temel kullanım

**Oturum** (`new_session`) konuşma geçmişini ve ayarları taşır; oturumlar birbirinden bağımsızdır.
**Tur** (`send`) tek soru ve cevaptır; her zaman bir sonuç (`r`) döndürür, ekrana bir şey basmaz.

```python
from zincir import new_session

s = new_session("openai", "gpt-5-mini", system_prompt="Kısa ve net cevap ver.", language="tr")
r = s.send("Adım Deniz.")
r = s.send("Adım neydi?")          # önceki turu hatırlar
```

| Sonuç alanı | Anlamı |
|---|---|
| `r.ok`, `r.text` | başarılı mı, cevap metni |
| `r.data` | `schema=` verildiyse doğrulanmış nesne |
| `r.error_kind`, `r.error`, `r.retryable` | hata kodu, açıklaması, yeniden denemeye değer mi |
| `r.cost` | turdaki tüm model çağrılarının tahmini tutarı (USD); birinin fiyatı bilinmiyorsa `None` |
| `r.cost_parts` | tutarın dökümü: `answer`, `recovery`, `repair`, `code_fix`, `summary`, `retry` |
| `r.metrics` | token, süre, oturum toplamları (`total_tokens`, `session_cost`...) |
| `r.tool_runs`, `r.code_runs` | çalışan ya da engellenen araçlar ve kodlar |
| `r.interrupted`, `r.warnings`, `r.trusted` | cevap yarıda mı kaldı, uyarılar, tur güvenilir mi |

Hangi işlevi ne zaman:

| İstediğiniz | Eşzamanlı (sync) | Async |
|---|---|---|
| Tek soru | `s.send(...)` | `await asend(s, ...)` |
| Aynı konuşmada art arda sorular | `s.send_all([...])` | `await asend_all(s, [...])` |
| Birbirinden bağımsız sorular, paralel | `batch([...], sağlayıcı, model)` | `await abatch([...], ...)` |
| Cevabı yazıldıkça göstermek | `s.send_stream(...)` | `astream(s, ...)` |

`send(s, ...)`, `send_all(s, ...)` ve `send_stream(s, ...)` aynı işlevlerin uzun yazımıdır.

## Tarifler

Çalışan tam örnekler [examples/](https://github.com/AYW-dev-beg/zincir/tree/main/examples) klasöründe.

### Çok adımlı iş akışı

Her adım öncekileri görür. Sonraki soruyu cevaba göre siz de üretebilirsiniz:

```python
s = new_session("openai", "gpt-5-mini")
results = s.send_all(["Çay üzerine kısa bir yazı yaz.", "Eleştir.", "Eleştiriye göre düzelt."],
                     on_error=("retry", 2, "stop"))
print(results[-1].text)

def sonraki(onceki):                     # önceki sonuç -> yeni soru; None bitirir
    if onceki is None:
        return "Bir başlık öner."
    return "Daha kısa yaz." if len(onceki.text) > 60 else None

results = s.send_all(sonraki, max_turns=5)
```

### Konuşmanın ortasında model değiştirmek

Geçmiş korunur: yerelde başlayıp zor soruda buluta geçebilirsiniz.

<!-- çalıştırma -->
```python
s = new_session("ollama", "qwen3:8b", status=True)
s.send("Adım Deniz, küçük bir kafe açıyorum.")
s.set_provider("openai", "gpt-5-mini")             # önceki mesajları yeni model de görür
s.send("Bana üç isim öner.")
```

Yerelden buluta geçince konuşmanın tamamı yeni sağlayıcıya gider. Çalışan örnek: `examples/17_switch_provider.py`.

### Verinin cihazdan çıkmasını engellemek

<!-- çalıştırma -->
```python
s = new_session("ollama", "qwen3:8b", local_only=True)    # tüm program için: ZINCIR_LOCAL_ONLY=1
s.set_provider("openai", "gpt-5-mini")                    # ValueError; hiçbir şey gönderilmez
```

Bulut sağlayıcıları, uzak adresler, Ollama'nın bulut modelleri ve bulut gömücüleri reddedilir. Terminalde:
`zincir --local-only`. Kendi araçlarınızın ne gönderdiğini denetlemez; sınırları:
[SECURITY.md](https://github.com/AYW-dev-beg/zincir/blob/main/SECURITY.md).

### Paralel toplu iş

```python
from zincir import batch

yorumlar = ["Kargo geç geldi.", "Çok memnunum."]
results = batch([f"Duygusu ne: {y}" for y in yorumlar], "openai", "gpt-5-mini", concurrency=8, on_error="retry")
```

Sonuçlar soru sırasıyla döner. Her soru kendi oturumunda çalışır, geçmiş paylaşılmaz.

### Yapılandırılmış çıktı

Dataclass, pydantic modeli, JSON şeması ya da `list[str]` gibi bir tip verin:

```python
from dataclasses import dataclass

@dataclass
class Fatura:
    firma: str
    toplam: float
    kalemler: list[str]

r = s.send("Bu faturayı oku: ACME, 2 kalem, toplam 120 TL", schema=Fatura)
if r.ok:
    print(r.data.firma, r.data.toplam)
```

Çıktı doğrulanır; uymazsa hata modele bildirilip en fazla `schema_retries=2` kez düzeltme istenir. Yine uymazsa
`r.error_kind == "schema"`.

### Araçlar

Model Python işlevlerinizi çağırabilir. Şema imzadan, açıklama docstring'den çıkar; `async` işlevler de olur.

```python
def siparis_durumu(no: int) -> dict:
    """Numarası verilen siparişin durumunu getirir."""
    return {"no": no, "durum": "kargoda"}

def iade_baslat(no: int) -> str:
    """Sipariş için iade başlatır."""
    return "iade açıldı"

def onay(cagri) -> bool:                 # her çağrıdan önce sorulur
    return cagri.name != "iade_baslat"

s = new_session("openai", "gpt-5-mini", tools=[siparis_durumu, iade_baslat], approve=onay)
r = s.send("1042 nerede?")
for run in r.tool_runs:
    print(run.name, run.arguments, run.ok, run.blocked_by)
```

Hazır araçlar adıyla verilir; listeye yazmadığınız hiçbir araç modele tanıtılmaz:

```python
from zincir.settings import make_config

s = new_session("openai", "gpt-5-mini", tools=["current_time", "list_files", "read_file", siparis_durumu],
                config=make_config(tools={"folder": "belgeler"}))
```

Dosya araçları yalnızca `folder` klasörünü görür; gizli dosyalar (`.env`, `.git`) kapalıdır. Depo: `zincir/tools.py`.

Araçları ayrı bir dosyada tutmak için işlevleri `@tool` ile işaretleyin ve dosyanın yolunu verin. İşaretsiz yardımcı
işlevler modele görünmez; dosya ile `main.py`'deki işlevler birlikte verilebilir:

<!-- çalıştırma -->
```python
# araclar.py
from zincir import tool

@tool
def stok(urun: str) -> int:
    """Ürünün stok adedini verir."""
    return 3

# main.py
s = new_session("openai", "gpt-5-mini", tools=["araclar.py", siparis_durumu])
```

Terminal sohbetinde: `zincir --tools araclar.py` ya da `chat(tools=["araclar.py"])`. Orada her çağrı size sorulur.

- Dosya kendiliğinden bulunup yüklenmez, yol çalışma klasörüne göredir. Dosyayı değiştirince programı yeniden başlatın.
- `@tool(name="...", description="...")` ile ad ve açıklama elle verilebilir.
- `@tool(approve=True)`: riskli araç; `approve` işlevi yoksa hiç çalışmaz.
- `@tool(untrusted_output=True)`: web, e-posta gibi dışarıdan metin getiren araç; çalışınca turun kalanı güvenilmez olur.
- Tek tur için: `s.send(..., tools=[...])`; o turda araçsız: `tools=[]`.
- `approve` yoksa güvenilir turda araçlar sormadan çalışır, güvenilmeyen turda **hiç çalışmaz** ([Güvenlik](#güvenlik)).
- Araçtaki istisna turu düşürmez; hata modele iletilir.

### Bilgi bankası (RAG)

```python
from zincir import KnowledgeBase
from zincir.embeddings import OpenAIEmbedder       # ya da OllamaEmbedder, GeminiEmbedder

kb = KnowledgeBase(OpenAIEmbedder())
kb.add_files("belgeler/")                          # .md .txt .rst .html .pdf .docx .csv .json .jsonl
kb.save("veri/kb")                                 # sonra: KnowledgeBase.load("veri/kb", OpenAIEmbedder())

s = new_session("openai", "gpt-5-mini", knowledge=kb)
r = s.send("İade süresi kaç gün?")                 # ilgili parçalar kaynak adıyla eklenir
r = s.send("Teşekkürler", use_rag=False)           # bu turda arama yapma
```

Kod yazmadan: `data/load_files_to_rag.txt` dosyasına satır satır dosya ya da klasör yolu yazın; `knowledge`
verilmeyen oturumlar bunu kullanır. Gömme modeli `rag={"embedder": "openai"}` ile seçilir (varsayılan `ollama`).
Bulut gömücüler belge metinlerini o sağlayıcıya gönderir.
Klasördeki okunamayan dosya (ör. bozuk JSON) uyarıyla atlanır; listesi `add_files` sonucunun `failed` alanındadır.

### Canlı akış

```python
from zincir.events import TextDelta

stream = s.send_stream("Uzun bir hikâye anlat")
for ev in stream:
    if isinstance(ev, TextDelta):
        print(ev.text, end="", flush=True)
print(stream.result.cost)                          # durdurmak: stream.cancel(); gelen kısım korunur
```

Beklerken ne yapıldığını göstermek için `Status` olayı gelir. `ev.text` oturumun dilinde hazır metindir, karar için
`ev.state` kullanın:

```python
from zincir.events import Status, TextDelta

for ev in s.send_stream("1042 nerede?", tools=[siparis_durumu]):
    if isinstance(ev, Status):
        print(f"\n[{ev.text}]")                    # [Model bekleniyor...], [Araç çalışıyor: siparis_durumu]...
    elif isinstance(ev, TextDelta):
        print(ev.text, end="", flush=True)
```

Yalnızca terminalde görünsün istiyorsanız döngü gerekmez: `new_session(..., status=True)`. `send` sürerken ne yapıldığı
yazılır, iş bitince silinir.

Durumlar: `retrieving`, `waiting`, `thinking`, `answering`, `tool`, `running_code`, `fixing`, `summarizing`. Terminal
sohbetinde bu yazı kendiliğinden görünür ve cevap başlayınca silinir.

### Async ve web

```python
from zincir import asend, astream

async def cevapla(soru):
    s = new_session("openai", "gpt-5-mini", trusted_input=False)      # web girdisi güvenilmez
    async with astream(s, soru) as stream:
        async for ev in stream:
            if isinstance(ev, TextDelta):
                yield ev.text
```

Aynı oturuma eşzamanlı gelen async çağrılar sıraya girer. FastAPI örneği: `examples/09_fastapi_sse.py`.

### Görsel girdi

<!-- çalıştırma -->
```python
from zincir import ImagePart, TextPart

r = s.send([TextPart("Bu grafikte ne görüyorsun?"), ImagePart.from_path("grafik.png")])
```

### Konuşmayı kaydetmek ve sürdürmek

```python
from zincir import list_sessions, open_session

s = new_session("openai", "gpt-5-mini", record=True, title="Fatura işleri")
s.send("Merhaba")

kayit = list_sessions()[0]                         # en yeni önce; dosyalar data/sessions altında
s = open_session(kayit["id"], "openai", "gpt-5-mini")
```

### Düşünme (reasoning) ve tek turluk ayar

```python
s = new_session("openai", "gpt-5-mini", think="low")                 # True | False | "low" | "medium" | "high"
r = s.send("Zor soru...", think_override="high", options={"temperature": 0.2})
```

### Model kodunu çalıştırmak

Varsayılan olarak kapalıdır. Açmadan önce [SECURITY.md](https://github.com/AYW-dev-beg/zincir/blob/main/SECURITY.md)'yi okuyun:

<!-- çalıştırma -->
```python
from zincir.executors import DockerExecutor

s = new_session("openai", "gpt-5-mini", code_policy="always", executor=DockerExecutor(image="zincir-sandbox:latest"))
```

## Hata yönetimi

`send` model, ağ ve şema hatalarında istisna fırlatmaz; `r.ok` ve `r.error_kind`'e bakın. Metne değil koda göre karar
verin (metin oturumun dilindedir). Kurulum hataları ise istisnadır: anahtar ya da model eksikse `new_session`
`ValueError` fırlatır (`batch` içinde `error_kind="config"` olur).

| `error_kind` | Neden | Yeniden denenir mi |
|---|---|---|
| `timeout`, `connection`, `rate_limit`, `server` | ağ ya da sağlayıcı geçici sorunu | evet |
| `empty` | model boş cevap verdi | evet |
| `auth`, `config` | anahtar geçersiz; anahtar, paket ya da model ayarı eksik | hayır |
| `request`, `blocked`, `provider` | istek reddedildi, içerik engellendi, türü belirsiz sağlayıcı hatası | hayır |
| `schema` | çıktı düzeltmelerden sonra da şemaya uymadı | hayır |
| `input`, `cancelled`, `command`, `unexpected` | boş istek, iptal, komut hatası, beklenmeyen istisna | hayır |

`on_error` (`send_all`, `batch` ve async karşılıkları): `"skip"` (varsayılan: geç), `"stop"`, `"retry"`,
`("retry", 3, "stop")` ya da `callable(r, deneme) -> "retry" | "skip" | "stop"`. Yalnızca `send` kendiliğinden yeniden
denemez. Başarısız turlar hafızaya yazılmaz. Bir araç çalıştıktan sonra hata alan tur yeniden denenmez; yoksa araç
ikinci kez çalışırdı.

## Ayarlar

Sık kullanılanlar `new_session` argümanıdır. Geri kalanı tek yerde, bölüm bölüm: `zincir/settings.py`. Her alanın
açıklaması orada yazar.

```python
from zincir.settings import make_config

cfg = make_config(
    gen={"temperature": 0.2, "max_output_tokens": 2000},
    rag={"k": 5},
    memory={"context_window": 200_000},
    provider={"prices": {"openai": {"gpt-5-mini": (0.25, 2.0)}}},     # USD / 1M token: girdi, çıktı
)
s = new_session("openai", "gpt-5-mini", config=cfg)
```

| Bölüm | İçinde |
|---|---|
| `provider` | etkin sağlayıcı/model, varsayılan modeller, anahtarlar, adresler, zaman aşımı, fiyatlar |
| `gen`, `thinking`, `ollama` | sıcaklık ve benzeri üretim ayarları, düşünme, Ollama'ya özel ayarlar |
| `memory` | özetleme eşiği, bağlam penceresi, kayıttan yüklenecek mesaj sayısı |
| `rag` | parça sayısı, eşikler, gömücü, belgelere güven |
| `tools`, `code` | araç döngüsü, çıktı sınırları, dosya araçlarının klasörü; kod çalıştırma |
| `trace` | izleme dosyası |
| `prompts`, `paths` | oturuma özel prompt'lar, klasörler |

Öncelik: çağrı argümanı > oturum > `Config` > ortam değişkeni > varsayılan. Terminal sohbetinde `/config rag.k`
değerin nereden geldiğini gösterir.

Ortam değişkenleri: `ZINCIR_PROVIDER`, `ZINCIR_MODEL`, `ZINCIR_LANG` (`tr`/`en`), `ZINCIR_DATA_DIR`, `ZINCIR_TRACE_FILE`,
`ZINCIR_TOOLS_FOLDER`, `ZINCIR_NUM_CTX`, `ZINCIR_LOCAL_ONLY`, `<SAĞLAYICI>_API_KEY`, `<SAĞLAYICI>_BASE_URL`.

**Modele giden bütün metinler** (sistem prompt'u, özet, RAG çerçevesi...) `zincir/prompts.py`'dedir, tr/en yan yana.
Uygulamadan değiştirmek: `zincir.prompts.register_prompts("tr", {"summary": "..."})`.

## Güvenlik

Modelin okuduğu her metin (kullanıcı mesajı, belge, web sayfası) ona gizli talimat verebilir. Bilmeniz gerekenler:

- **Dışarıdan gelen girdiyi işaretleyin:** `new_session(trusted_input=False)` ya da `send(..., trusted=False)`.
- **RAG belgeleri varsayılan olarak güvenilmezdir.** Araç ve RAG'i birlikte kullanıyorsanız ya `approve` verin ya da
  belgeler sizinse `rag={"trusted": True}` yapın; yoksa bağlam eklenen turlarda araçlar çalışmaz.
- Güvenilmeyen bir mesaj geçmişte kaldıkça sonraki turlar da güvenilmez sayılır.
- **Araçlar uygulamanızın yetkileriyle çalışır.** Argümanları model yazar: işlevde kullanıcı girdisi gibi denetleyin.
  Silme, ödeme, gönderme gibi işlere `approve` koyun; araç çıktısı, araç `untrusted_output=True` ile işaretli değilse turu güvenilmez yapmaz.
- Kod çalıştırma kapalıdır. Yerel çalıştırıcı bir güvenlik sınırı değildir; güvenilmeyen girdide Docker kullanın.

Ayrıntılar: [SECURITY.md](https://github.com/AYW-dev-beg/zincir/blob/main/SECURITY.md).

## Akışı izleme ve ölçme

Her turu ve adımlarını yerel bir dosyaya yazmak için (ek paket gerekmez):

```bash
export ZINCIR_TRACE_FILE=traces.jsonl      # ya da make_config(trace={"file": "traces.jsonl"})
python main.py
zincir trace data/traces.jsonl             # son 20 turun özeti
```

```text
2026-12-23T11:32:49  e9adade6  ok  openai/gpt-5-mini  2140 ms  895+64 token  $0.000352
  +6 ms  chat  answer  1010 ms  415+22 token
  +1018 ms  tool  siparis_durumu  12 ms
  +1031 ms  chat  answer  1105 ms  480+42 token
```

Prompt, cevap ve araç verisi yalnızca `trace={"content": True}` ile yazılır. Ayrıntılar ve OpenTelemetry:
[docs/TRACING.md](https://github.com/AYW-dev-beg/zincir/blob/main/docs/TRACING.md). Prompt ya da model değiştirdiğinizde sonucu ölçmek için: [docs/EVALS.md](https://github.com/AYW-dev-beg/zincir/blob/main/docs/EVALS.md).

## Kendi parçanı takmak

Miras gerekmez; metotların uyması yeterlidir. Arayüzler tek dosyada: `zincir/interfaces.py`.

| Parça | Nereye verilir |
|---|---|
| Hafıza (ör. kendi özetleyiciniz) | `new_session(memory=...)`, örnek: `examples/11_custom_memory.py` |
| Bilgi bankası / arama | `new_session(knowledge=...)` |
| Gömücü, vektör deposu, parçalayıcı | `KnowledgeBase(embedder, store=..., chunker=...)` |
| Kod çalıştırıcı | `new_session(executor=...)` |
| Sağlayıcı | `zincir.providers.register_provider("ad", kurucu)` |


## Bilinmesi gerekenler

- **Bir oturum aynı anda tek tur yürütür.** İki thread'den `send` çağrılırsa `RuntimeError`; beklemek için
  `wait=True`, paralellik için `batch` ya da ayrı oturumlar.
- **Uzun konuşmalar özetlenir.** Eşik, bağlam penceresinin %70'idir ve pencere bulut modellerinde de `cfg.ollama.num_ctx`
  (32768) varsayılır. Modeliniz daha genişse `memory={"context_window": ...}` verin.
  `memory={"summarize_at": 0}` özetlemeyi kapatır; geçmiş kısaltılmadığı için uzun sohbet pencereye sığmayabilir.
- **Maliyet tahmindir.** Fiyatlar pakete gömülü `prices.json`'dan gelir; `python tools/update_prices.py` ile yenilenir,
  kendi fiyatınız önceliklidir. Uzun istemde artan fiyatlar hesaba katılır, önbellek indirimi katılmaz. Tutar özetleme, düzeltme ve yeniden denemeleri de kapsar; zaman aşımına uğrayan ya da
  yarıda kesilen çağrılar sayılamaz (sağlayıcı token bildirmez; kesilmede `r.metrics.estimated` True olur).
- **Token sınırında kesilen cevap başarılı sayılır** (`r.ok` True), ama `r.warnings`'e uyarı yazılır. Sınır:
  `gen={"max_output_tokens": ...}`.
- **Zaman aşımı** `provider={"timeout": 300}` ile değişir (saniye, yeni veri gelmeden en fazla bekleme). Varsayılan bulutta
  120'dir; Ollama'da sınır yoktur, çünkü modelin belleğe yüklenmesi uzun sürebilir.
- **İptal beklemez:** sağlayıcı bağlantısı ilk parça gelmeden de hemen kapatılır. İstek gittiyse sağlayıcı yine de ücret
  yazabilir; tutar bilinmediği için `r.cost`'a girmez, ücretli modelde `r.warnings`'e uyarı yazılır.
- **`/clear`, `/model` gibi komutlar kodda kapalıdır**; istenirse `send(..., allow_commands=True)`.
- **Ollama modeli son cevaptan sonra 5 dakika bellekte kalır**, model değişince hemen boşaltılır. Her cevaptan sonra
  boşaltmak için: `ollama={"keep_alive": 0}`.
- **Ollama sunucusu gerekirse başlatılır** ve program bitince açık kalır. Çalışan ya da uzaktaki sunucuya dokunulmaz.
  Kapatmak: `ollama={"auto_start": False}`.
- **Tur motoru senkrondur.** Async işlevler turu iş parçacığında yürütür. Çok sayıda eşzamanlı `asend` için
  `executor=ThreadPoolExecutor(N)` verin ya da `abatch(concurrency=N)` kullanın.
- **Çok adımlı araç turu birden çok model çağrısıdır.** Token ve maliyet hepsinin toplamıdır; sınır
  `cfg.tools.max_rounds` (8).

## Test

Kendi akışınızı model çağırmadan sınamak için:

```python
from zincir import new_session
from zincir.testing import FakeProvider, Reply, use_fake_provider

with use_fake_provider(FakeProvider(["sabit cevap", Reply(tool_calls=[("siparis_durumu", {"no": 1})]), "kargoda"])):
    s = new_session("fake", "m")
    assert s.send("selam").text == "sabit cevap"
    assert s.send("1 nerede?", tools=[siparis_durumu]).tool_runs[0].ok
```

Kütüphanenin testleri: `pip install -e ".[dev]" && pytest`. Bu README'deki Python örnekleri de testte çalıştırılır.

## Dosya düzeni

Bir özellik = bir dosya. Ayar `settings.py`'de, modele giden metin `prompts.py`'de; motor yalnızca sırayla çağırır.

| Katman | Dosyalar |
|---|---|
| Kullanıcı yüzeyi | `api`, `aio`, `cli`, `ui` (+ `ui.html`), `evals`, `testing` |
| Oturum | `session` |
| Motor | `engine` |
| Özellikler | `providers`, `streaming`, `tool_runner` (+ `tools`: hazır araçlar), `memory`, `recording` (+ `session_store`), `ollama_server`, `metrics`, `pricing`, `rag`, `knowledge` (+ `documents`, `embeddings`, `vectorstores`, `bm25_index`), `code_runner` (+ `executors`, `sandbox`, `code_check`, `code_helpers`), `commands`, `console` |
| Çekirdek | `settings`, `prompts`, `interfaces`, `messages`, `events`, `context`, `structured`, `tracing` (+ `trace_log`), `i18n` (+ `i18n_messages`) |

Import kuralları `tests/test_architecture.py`'de denetlenir: yeni bir dosya eklerken katmanını oraya yazın.
