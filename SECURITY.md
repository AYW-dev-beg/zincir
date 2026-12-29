# Güvenlik

Bu belge, zincir'in model tarafından üretilen kodu çalıştırma özelliğinin neye karşı koruduğunu ve neye
karşı korumadığını anlatır. Kısaca:

- **Kütüphanede kod çalıştırma varsayılan olarak kapalıdır** (`new_session(..., code_policy="never")`).
- **Yerel çalıştırıcı (`LocalExecutor`) bir güvenlik sınırı değildir.** Kazaları önler, kararlı bir
  saldırganı durdurmaz.
- **Güvenmediğiniz girdiyle (kullanıcı mesajı, RAG belgesi, web içeriği) kod çalıştıracaksanız
  `DockerExecutor` kullanın.**

## Tehdit modeli

Asıl risk kötü niyetli bir kullanıcıdan çok **prompt injection**'dır: modelin okuduğu bir metne
(RAG belgesi, yüklenen dosya, kullanıcı mesajı, araç çıktısı) gizlenmiş bir talimat, modele
"şu dosyayı oku, içeriğini şuraya gönder" gibi bir kod yazdırabilir. Model kodu bu yüzden
**güvenilmeyen kod** olarak ele alınmalıdır; modelin iyi niyetli olması bunu değiştirmez.

Korunmak istenenler, önem sırasıyla:

1. **Sırlar:** API anahtarları, `.env`, SSH anahtarları, bulut kimlik bilgileri.
2. **Veri:** oturum kayıtları, RAG belgeleri, kullanıcı dosyaları.
3. **Ana makine:** dosya silme ya da değiştirme, kalıcı süreç başlatma, ağ üzerinden başka sistemlere erişim.
4. **Kaynaklar:** sonsuz döngü, bellek tüketimi, disk doldurma.

## Çalıştırıcılar

### `LocalExecutor` (varsayılan, `cfg.code.executor="local"`)

Kod aynı makinede, ayrı bir Python sürecinde çalışır (`python -I`, en az ortam değişkeniyle). Uygulanan önlemler:

- İzinli modül listesi (`math`, `json`, `csv`, `pandas`, `numpy`...); diğer importlar engellenir.
- `eval`, `exec`, `compile`, `globals`, `setattr` gibi yerleşikler kaldırılır; `getattr`/`hasattr` ile `_` ile başlayan adlara erişim engellenir.
- Audit hook: `subprocess`, `os.system`, `socket`, `ctypes` gibi olaylar ve çalışma klasörü dışına yazma engellenir.
- Okuma yalnızca geçici çalışma klasöründen, Python kurulumundan ve **yalnızca açıkça verilirse** proje klasöründen yapılabilir.
- Sır dosyaları (`.env*`, `*.pem`, `*.key`, `id_rsa*`, `.git/`, `.ssh/`, `.aws/`...) proje klasöründe bile engellenir.
- Unix'te süreç sınırları: CPU süresi, 1 GB adres alanı, yeni süreç yok, dosya boyutu sınırı. Her platformda süre sınırı.

**Sınırları (dürüstçe):**

- Bu önlemlerin hepsi **aynı Python süreci içinde** uygulanır. Python, kendi içinden güvenli biçimde
  kısıtlanabilecek bir dil değildir; bu tür kısıtlamaları aşmanın bilinen yolları vardır. Testlerde de
  görüldüğü gibi `().__class__` gibi nokta ile özel öznitelik erişimi engellenmiyor; sınıf hiyerarşisi
  üzerinden kısıtlı nesnelere ulaşmak mümkündür.
- Sır dosyası listesi bir kara listedir: koda yazılmış bir anahtarı tanıyamaz.
- **Windows'ta** `resource` modülü olmadığı için CPU ve bellek sınırları uygulanmaz; yalnızca süre sınırı geçerlidir.
- Ağ erişimi audit hook ile engellenir, işletim sistemi düzeyinde değil.

**Ne zaman yeterli:** kendi makinenizde, kendi verinizle, girdisini sizin yazdığınız denemelerde.

### `DockerExecutor` (`cfg.code.executor="docker"`)

Her kod, kullanılıp atılan ayrı bir container'da çalışır:

| Önlem | Bayrak |
|---|---|
| Ağ yok | `--network none` |
| Kök dosya sistemi salt okunur | `--read-only` (yalnızca geçici `/work` ve `/tmp` yazılabilir) |
| Root olmayan kullanıcı | `--user 65534:65534` (nobody) |
| Linux yetkileri kaldırılmış | `--cap-drop ALL`, `--security-opt no-new-privileges` |
| Kaynak sınırları | `--memory 512m --memory-swap 512m --cpus 1 --pids-limit 64` + süre sınırı (aşılırsa `docker kill`) |
| İmaj çekilmez | `--pull=never` (beklenmedik indirme ya da imaj değişimi olmaz) |
| Proje klasörü | yalnızca `project_dir` verilirse, `/project` altına **salt okunur** |

```python
from zincir import new_session
from zincir.executors import DockerExecutor

ex = DockerExecutor(image="zincir-sandbox:latest", memory="1g", runtime=None)
ex.check()        # Docker ve imaj var mı (yoksa açık hata)
s = new_session("openai", "gpt-5-mini", code_policy="always", executor=ex)
```

Ya da yapılandırmayla: `make_config(code={"executor": "docker", "docker_image": "zincir-sandbox:latest"})`.

zincir Docker'ı kurmaz ve olduğunu varsaymaz. Docker bulunamazsa kod **çalıştırılmaz** ve açık bir
hata döner; sessizce yerel çalıştırıcıya geçilmez.

**Sınırları:**

- Container'lar ana makineyle aynı çekirdeği paylaşır; bir çekirdek açığı yalıtımı aşabilir. Daha güçlü
  yalıtım için gVisor kurup `DockerExecutor(runtime="runsc")` kullanın.
- `project_dir` ile bağlanan klasördeki her şey (sır dosyaları dahil) container'da okunabilir. Sır içeren
  klasörleri bağlamayın.
- Container'ın çıktısı modele geri verilir. Ağ kapalı olsa bile model, okuduğu veriyi cevabına yazarak
  kullanıcıya ya da kayda taşıyabilir.

**Örnek imaj** (pandas/numpy/openpyxl ile):

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir pandas numpy openpyxl
USER 65534:65534
```

```bash
docker build -t zincir-sandbox:latest .
```

## Statik denetim (AST)

Her çalıştırmadan önce, hangi çalıştırıcı kullanılırsa kullanılsın, kod bir izin listesine göre denetlenir
(`cfg.code.check=True`, varsayılan). Reddedilen kod çalıştırılmaz; nedeni (satır numarasıyla) ve kullanılabilecek
modüller/yardımcılar modele bildirilir, model düzeltilmiş kod yazar.

Reddedilenler: izin listesi dışındaki importlar (`cfg.code.allowed_imports`), göreli import, `_` ile başlayan
öznitelikler (`().__class__` gibi), `__` ile başlayan adlar (`__builtins__`...), `eval`/`exec`/`compile`/
`__import__`/`globals`/`setattr`... (`cfg.code.forbidden_calls`), `getattr`'a değişken ad verilmesi, async kod.

Denetim ayrıca kodun **yeteneklerini** çıkarır: `file_read`, `file_write`, `network`. Bunlar
`CodeProposed` olayında ve `CodeRun.capabilities`'te görünür. `code={"require_approval": ("file_write",)}` gibi
bir ayarla bu yetenekleri içeren kod, `code_policy="always"` olsa bile onay ister (onay işlevi yoksa
çalıştırılmaz).

**Bu bir güvenlik sınırı değildir** ve yalnızca korumayı artırmak için kullanılır. Denetimin sonucu
hiçbir zaman daha zayıf bir çalıştırıcı seçmek için kullanılmaz: "masum görünen kod yerelde çalışsın"
kuralı, sandbox'ı saldırganın seçmesi demek olurdu.

## Güven izleme ve `cfg.code.executor="auto"`

Çalıştırıcı seçimi kodun nasıl göründüğüne değil, **girdinin kaynağına** göre yapılır:

- `send(s, metin, trusted=False)` ya da `new_session(..., trusted_input=False)`: web kullanıcısının
  mesajı, yüklenen dosya gibi güvenilmeyen girdi.
- RAG bağlamı varsayılan olarak güvenilmezdir (`cfg.rag.trusted=False`); belgelerin tamamı sizin elinizdeyse
  `rag={"trusted": True}` verebilirsiniz.
- Güvenilmeyen bir turun mesajları `meta["untrusted"]` ile işaretlenir. Bağlamda böyle bir mesaj kaldıkça
  (özetleri dahil) sonraki turlar da güvenilmez sayılır; `/clear` ya da `clear_history()` temizler.
  İşaret oturum kaydına da yazılır, kaldığı yerden açılan oturumda korunur.
- `r.trusted` turun hangi sınıfa girdiğini söyler.

`cfg.code.executor="auto"` iken: güvenilir tur → `LocalExecutor`, güvenilmeyen tur → `DockerExecutor`.
Docker yoksa güvenilmeyen turun kodu **çalıştırılmaz** (uyarı verilir). `new_session(executor=...)` ile
açıkça verilen çalıştırıcı her zaman kullanılır (geliştiricinin bilinçli seçimi).

## Hazırlık kodu (`cfg.code.prelude`)

Model kodundan önce çalışan güvenilir koddur; varsayılanı `from code_helpers import *`. Yerel sandbox'ta ayrı
bir aşamada çalışır: yardımcı modüller (`code_helpers`) yalnızca bu aşamada import edilebilir, model kodu
yalnızca prelude'un verdiği adları (`get_definition`, `outline`, `read_file`, `search`, `find_usages`)
kullanabilir; `import code_helpers` hem denetimde hem çalışma zamanında reddedilir.

Kurallar:

- Prelude ve yardımcılar sandbox'ın **içinde** çalışır: bir yardımcının yapabildiği her şeyi saldırgan da
  yapabilir. Yardımcılara şifre, API anahtarı ya da iç servis adresi vermeyin.
- Yetki gerektiren işler (veritabanına yazma, mail, iç API) prelude'a değil, sandbox dışında çalışan
  araçlara aittir (aşağıdaki "Araçlar" bölümü).
- İyi kullanım: dar yardımcı fonksiyonlar (geniş `os`/`open` yerine), ortam ayarları (matplotlib için
  ekransız arka plan, pandas görüntüleme, rastgelelik tohumu).

## Önerilen kurulumlar

| Ortam | Öneri |
|---|---|
| Kendi makineniz, kendi verileriniz | `LocalExecutor`, `code_policy="ask"` (her kod için onay) |
| Kendi sunucunuz, iç kullanıcılar | `DockerExecutor`, `project_dir` yok |
| Hem güvenilir hem güvenilmeyen girdi | `cfg.code.executor="auto"` + güvenilmeyen girdide `trusted=False` |
| Dışa açık servis, güvenilmeyen girdi | `DockerExecutor(runtime="runsc")` ya da kod çalıştırma kapalı |
| Kod çalıştırmaya gerek yok | `code_policy="never"` (kütüphane varsayılanı) |

## Ek katman: uygulamayı container'da çalıştırmak

`main.py`'yi bir container'da çalıştırmak ana makineyi korur ve iyi bir ek katmandır. Ama model kodunu
uygulamadan **ayırmaz**: `LocalExecutor` ile çalışan kod, aynı container'daki API anahtarlarına, oturum
kayıtlarına ve ağa erişebilir. Bu yüzden kod çalıştırma için tek başına yeterli değildir.

Önemli bir tuzak: uygulama container'daysa ve `DockerExecutor` kullanacaksa, Docker soketini
(`/var/run/docker.sock`) uygulama container'ına bağlamak o container'a **ana makinede root yetkisi**
verir. Bunun yerine rootless Docker, ayrı bir çalıştırma servisi ya da uygulamayı ana makinede
çalıştırmayı değerlendirin.

## Sırlar için genel öneriler

- API anahtarlarını ortam değişkeniyle (`OPENAI_API_KEY` vb.) ya da `new_session(api_key=...)` ile verin;
  proje klasöründeki dosyalara yazmayın.
- Çalıştırıcılara hiçbir anahtar verilmez: `LocalExecutor` ortamı temizler, `DockerExecutor` yalnızca
  birkaç Python değişkeni geçirir. Bu yüzden anahtarı `extra_args` ile container'a eklemeyin.
- `cfg.code.project_dir` / `project_dir` yalnızca gerçekten gerekiyorsa ve sır içermeyen bir klasör için verin.

## Güvenlik açığı bildirme

Bir açık bulursanız lütfen herkese açık bir issue açmak yerine proje sahibine doğrudan bildirin.

## Araçlar (tool calling)

Araçlar sandbox'ta DEĞİL, uygulamanızın içinde ve onun yetkileriyle çalışır. Argümanları model yazar: işlevde kullanıcı
girdisi gibi denetleyin (yetki, sınır, kayıt sahibi).

- Araç dosyası (`tools=["araclar.py"]`) yüklenirken çalıştırılır; yalnızca güvendiğiniz dosyayı verin.
- Güvenilir turda araçlar onaysız çalışır (terminal sohbeti `chat()` hariç: orada her çağrı sorulur). Silme, ödeme, gönderme gibi
  işleri `@tool(approve=True)` ile işaretleyin: oturumda `approve=` işlevi yoksa hiç çalışmazlar.
- Güvenilmeyen turda (`trusted=False`, `trusted_input=False`, güvenilmeyen RAG bağlamı ya da geçmişte böyle içerik)
  `approve` verilmediyse hiçbir araç çalışmaz.
- **Araç çıktısı kendiliğinden güvenilmez sayılmaz.** Web sayfası, e-posta gibi dışarıdan metin getiren aracı
  `@tool(untrusted_output=True)` ile işaretleyin; yoksa sayfadaki bir talimat başka bir aracı çağırtabilir. İşaretli araç
  çalışınca tur ve geçmişi güvenilmez olur, sonraki araçlar yalnızca `approve` ile çalışır.
- `read_file` ve `list_files` yalnızca `tools.folder` klasörünü görür, gizli yolları ve dışarı çıkan bağlantıları
  reddeder. Çıktıları güvenilir sayılır: klasöre yalnızca güvendiğiniz dosyaları koyun.
- Bir araç çalıştıktan sonra tur hata alırsa `r.retryable` False olur; kendi politikanız (callable `on_error`)
  yine de yeniden denerse araç ikinci kez çalışır.

## Yalnızca yerel mod (`local_only`)

`new_session(local_only=True)`, `ZINCIR_LOCAL_ONLY=1` ya da `--local-only`: cihazdan çıkacak model çağrısı gönderilmeden
reddedilir. Her turda, özetlemede ve sağlayıcı değiştirirken denetlenir.

- **Reddedilenler:** Anthropic ve Gemini; adresi bu cihaz olmayan her OpenAI uyumlu sunucu ve Ollama; Ollama'nın bulut
  modelleri (sunucuya sorulur); `rag.embedder` ile ya da `knowledge=` içinde verilen bulut gömücüleri.
- `register_provider` ile eklediğiniz sağlayıcı ancak `local = True` derse kabul edilir.
- **Denetlenmeyenler:** araçlarınızın, kendi hafıza ve bilgi bankası sınıflarınızın ve çalıştırılan kodun ağa ne gönderdiği;
  oturum dışında bulut gömücüyle kurduğunuz bilgi bankası; yerel adreste çalışıp istekleri buluta ileten bir ara
  sunucu; `HTTP_PROXY` ayarı; OpenTelemetry'nin gittiği yer.
- Bir işletim sistemi duvarı değildir ve tek başına KVKK/GDPR uyumu sağlamaz. Kesin gerekiyorsa ağı da kapatın.

## Tarayıcı arayüzü (`zincir ui`)

Terminal sohbetiyle aynı yetkilerle, tek kullanıcı için çalışır; web'e açılacak bir sunucu değildir.

- Yalnızca `127.0.0.1`'i dinler. Tarayıcıdaki başka bir site de bu adrese istek gönderebileceği için her istekte açılışta
  üretilen kod istenir (yanlış denemeler bekletilir), `Host` ve `Origin` denetlenir. Terminalde yazan bağlantı bu kodu taşır: paylaşmayın.
- Her araç çağrısı sayfada sorulur. Model kodu çalıştırılmaz. API anahtarları sayfaya gönderilmez.
- Dolu bir sohbet cihaz dışındaki yeni bir sağlayıcıya geçerken onay istenir; onaysız istek gönderilmez. Yeni sohbetin ilk
  mesajında sorulmaz.
- Yüklenen belge güvenilmeyen girdi sayılır. Sayfa model cevabını HTML olarak yorumlamaz ve dışarıya istek göndermez.
- Ters vekil (nginx, ngrok...) arkasına koymayın: bağlantıyı bilen herkes modelinizi ve araçlarınızı kullanır.

## İzleme dosyası

`cfg.trace.file` açıkken dosyaya prompt, cevap ve araç verisi yazılmaz; `trace={"content": True}` bunları düz metin
olarak ekler. Hata mesajları (ilk 200 karakter) her durumda yazılır. Dosya kendiliğinden silinmez ya da bölünmez.
