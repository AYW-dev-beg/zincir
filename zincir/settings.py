"""Bütün ayarlar tek dosyada (eski config.py + settings.py + generation.py).

Bir ayar eklemek ya da varsayılanını değiştirmek için yalnızca bu dosya. Her özelliğin kendi bölümü vardır ve
özellik dosyası yalnızca kendi bölümünü okur:

    cfg.provider  sağlayıcı, model, anahtarlar, fiyatlar      -> providers.py, pricing.py
    cfg.gen       ortak üretim ayarları (temperature...)      -> providers.py (her adaptör kendi şemasına çevirir)
    cfg.ollama    yalnızca Ollama'ya özgü ayarlar             -> providers.py
    cfg.thinking  düşünme (aç/kapa, derinlik, gösterim)
    cfg.memory    geçmiş uzunluğu, özetleme eşiği             -> memory.py
    cfg.rag       RAG eşikleri ve dosya tabanlı RAG           -> rag.py, knowledge.py
    cfg.code      model kodunu çalıştırma                     -> sandbox.py, executors.py, code_check.py
    cfg.tools     araç çağırma sınırları, dosya klasörü        -> tool_runner.py, tools.py
    cfg.prompts   oturuma özel prompt'lar (None -> prompts.py)
    cfg.paths     veri klasörü ve oturum kayıtları            -> session_store.py

Öncelik (yüksekten düşüğe), yalnızca üç katman:
    çağrı argümanı (send(..., think_override=...))  >  oturumun Config kopyası  >  Config (ortam değişkenleri + varsayılanlar)

Config bir kez kurulur (make_config); oturum kendi kopyasını alır, new_session argümanları ve /think gibi komutlar
yalnızca o kopyayı değiştirir. Okumak sadece okumaktır: cfg.rag.k. Her alanın nereden geldiği (default, env,
config, session) /config komutunda görünür.

Bu modül proje içinden yalnızca i18n'i import eder; herkes import edebilir.
"""
from __future__ import annotations

import copy
import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .i18n import t

# ══ Üretim tipleri (sağlayıcıdan bağımsız) ═══════════════════════════════════════════════════════════════════

# eski (Ollama) alan adları -> ortak ad; provider.options ve çağrı override'larında kabul edilir
FIELD_ALIASES = {"num_predict": "max_output_tokens"}


@dataclass(frozen=True)
class ResponseFormat:
    """Yapılandırılmış çıktı isteği: yanıt bu JSON şemasına uymalı.

    Her adaptör desteklediği yerel mekanizmaya çevirir (OpenAI response_format, Anthropic output_config.format
    ya da zorunlu araç, Gemini response_json_schema, Ollama format); desteklemeyen yerde yok sayılır
    (şema talimatı mesajda da bulunur ve çıktı her durumda doğrulanır).
    strict: şema OpenAI strict kurallarına uyuyorsa (tüm alanlar zorunlu, ek alan yok) True.
    """
    name: str
    schema: Mapping[str, Any]
    strict: bool = False


@dataclass(frozen=True)
class ToolSpec:
    """Modele tanıtılan bir araç (tool_runner.py işlevlerden üretir; adaptörler kendi biçimine çevirir)."""
    name: str
    description: str
    parameters: Mapping[str, Any]  # JSON şeması (object)


@dataclass(frozen=True)
class GenerationOptions:
    """Ortak üretim ayarları (cfg.gen). None = "gönderme, sağlayıcı varsayılanı kalsın".
    extra: hedef API'nin KENDİ sözlüğüyle ham ek parametreler (ör. vLLM için {"min_p": 0.05})."""
    temperature: float | None = 0.7
    top_p: float | None = 0.9
    top_k: int | None = 40
    presence_penalty: float | None = None  # kod üretiminde tekrar eden sözdizimini cezalandırmasın
    frequency_penalty: float | None = None
    max_output_tokens: int | None = None  # None = sınırsız (Anthropic için adaptör kendi üst sınırını koyar)
    seed: int | None = None
    stop: tuple[str, ...] = ()
    response_format: ResponseFormat | None = None
    tools: tuple[ToolSpec, ...] = ()  # bu çağrıda modelin isteyebileceği araçlar (engine doldurur)
    tool_choice: str | None = None  # None -> model karar verir; "none" -> araçlar tanımlı ama çağrılamaz
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def unset(cls) -> GenerationOptions:
        """Hiçbir şey belirtilmemiş: adaptörler yalnızca zorunlu alanları gönderir."""
        return cls(temperature=None, top_p=None, top_k=None, presence_penalty=None, frequency_penalty=None)

    def replace(self, **changes: Any) -> GenerationOptions:
        return dataclasses.replace(self, **changes)

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return tuple(f.name for f in dataclasses.fields(cls) if f.name != "extra")


@dataclass(frozen=True)
class OllamaOptions:
    """Yalnızca Ollama'ya özgü ayarlar (cfg.ollama); yalnızca Ollama seçiliyken gönderilir."""
    num_ctx: int = 32768  # bağlam penceresi (token, ZINCIR_NUM_CTX); bellek kullanımı bununla artar, telefonda 4096 deneyin
    mirostat: int = 0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1
    keep_alive: str | int = "5m"  # son cevaptan sonra bellekte kalma süresi (0 = hemen boşalt); model değişince beklenmez
    auto_start: bool = True  # yerel sunucu kapalıysa başlat (ollama_server.py); çalışan sunucuya dokunulmaz

    def as_dict(self) -> dict[str, Any]:
        """GenerationOptions.extra için ham Ollama ayarları (keep_alive'ı OllamaProvider ayrı parametre yapar)."""
        data: dict[str, Any] = {"num_ctx": self.num_ctx, "mirostat": self.mirostat}
        if self.mirostat:  # tau/eta yalnızca mirostat açıkken anlamlı
            data["mirostat_tau"] = self.mirostat_tau
            data["mirostat_eta"] = self.mirostat_eta
        data["keep_alive"] = self.keep_alive
        return data


EFFORT_LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class ThinkingOptions:
    """Tek bir çağrının düşünme isteği (adaptörlere giden değer).

    enabled: True -> düşünmeyi aç / düşünce çıktısını iste, False -> mümkünse kapat, None -> belirtilmedi
    effort : "low" | "medium" | "high" ya da None (sağlayıcının varsayılanı)
    """
    enabled: bool | None = None
    effort: str | None = None

    def __post_init__(self) -> None:
        if self.effort is not None:
            normalized = str(self.effort).strip().lower()
            if normalized not in EFFORT_LEVELS:
                raise ValueError(t("gen.bad_effort", effort=self.effort, expected=", ".join(EFFORT_LEVELS)))
            object.__setattr__(self, "effort", normalized)

    @classmethod
    def coerce(cls, value: "ThinkingOptions | bool | str | None") -> "ThinkingOptions":
        """None -> belirtilmedi, bool -> enabled, str -> seviye (açık), ThinkingOptions -> aynen."""
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if isinstance(value, bool):
            return cls(enabled=value)
        if isinstance(value, str):
            return cls(enabled=True, effort=value)
        raise TypeError(t("gen.bad_think", value=repr(value)))


# ══ Config bölümleri ══════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class ProviderConfig:
    name: str = "ollama"  # etkin sağlayıcı (ZINCIR_PROVIDER)
    model: str = ""  # etkin model (ZINCIR_MODEL); "" -> models[name]
    models: dict = field(default_factory=dict)  # sağlayıcı -> varsayılan model; ollama için yoksa yüklü olan seçilir
    api_keys: dict = field(default_factory=dict, repr=False)  # sağlayıcı -> anahtar; yoksa <SAĞLAYICI>_API_KEY
    base_urls: dict = field(default_factory=dict)  # sağlayıcı -> adres; yoksa <SAĞLAYICI>_BASE_URL
    timeout: float | None = None  # saniye, yeni veri gelmeden en fazla bekleme; None -> bulutta 120, Ollama'da sınırsız
    options: dict = field(default_factory=dict)  # sağlayıcı -> o sağlayıcıya özel üretim ayarları (cfg.gen'in üstüne)
    # USD / 1M token; kendi fiyatlarınız (gömülü prices.json'dan önceliklidir). Biçim: pricing.py. Yerel -> ücretsiz.
    prices: dict = field(default_factory=lambda: {
        "ollama": {"*": {"input": 0.0, "output": 0.0}},
        "vllm": {"*": {"input": 0.0, "output": 0.0}},
    })
    unload_on_switch: bool = True  # model/sağlayıcı değişince önceki model bellekten düşürülsün (Ollama)


@dataclass
class ThinkingConfig:
    enabled: bool = False  # düşünmeyi iste (/think mode_on)
    effort: str | None = None  # "low" | "medium" | "high" | None (sağlayıcı varsayılanı)
    show: bool = False  # terminal sohbetinde düşünce metni gösterilsin (/think stream_on)


@dataclass
class MemoryConfig:
    max_messages: int = 12  # kayıttan açılan oturumda bağlama alınan son mesaj sayısı
    # Özetleme eşiği: None -> bağlam penceresinin %70'i; 1-100 arası sayı veya "70%" -> yüzde; 100'den büyük -> token;
    # 0 -> kapalı (geçmiş kısaltılmaz, uzun sohbet pencereye sığmayabilir)
    summarize_at: int | float | str | None = None
    context_window: int | None = None  # token; None -> cfg.ollama.num_ctx


@dataclass
class RagConfig:
    k: int = 3  # bağlama eklenen en fazla parça
    min_vector: float | None = None  # asgari kosinüs benzerliği; None -> gömme modelinin önerdiği eşik
    min_coverage: float = 0.5  # yalnızca sözcüksel eşleşmede: sorgu terimlerinin en az bu oranı eşleşmeli
    min_rrf: float = 0.0  # RRF sıralama skorudur, mutlak alaka ölçüsü değil; 0 = kapalı
    trusted: bool = False  # getirilen belgeler güvenilir mi (bkz. SECURITY.md)
    # Dosya tabanlı RAG (knowledge verilmeyen oturumlar): data_dir/doc_file bir liste; her satırı gömülecek bir
    # dosya ya da klasör yolu (göreli yollar listenin klasörüne göre; # ile başlayan satırlar yorum). Yoksa RAG kapalı.
    doc_file: str | None = "load_files_to_rag.txt"
    kb_dir: str = "rag_kb"  # listedeki dosyalardan kurulan bilgi bankasının kayıt klasörü (data_dir altında)
    embedder: str = "ollama"  # "ollama" | "openai" | "gemini" (son ikisi belge metinlerini o sağlayıcıya gönderir)
    embed_model: str | None = None  # None -> gömücünün varsayılanı (embeddings.DEFAULT_MODELS)
    candidate_k: int = 20  # vektör/BM25 aday havuzu
    stem_len: int = 5  # BM25 hafif kök bulma (ilk N harf); 0 = kapalı
    title_weight: float = 1.0
    text_weight: float = 1.0
    phrase_boost: float = 1.5


# Model kodunun import edebileceği modüller. Yardımcı modül (code_helpers) burada YOK: yalnızca hazırlık kodu
# (prelude) onu import edebilir; model kodu prelude'un verdiği adları kullanır.
DEFAULT_ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "json", "datetime", "time", "random", "collections", "re",
    "itertools", "functools", "operator", "csv", "string", "textwrap", "statistics",
    "copy", "decimal", "fractions", "heapq", "bisect", "typing", "dataclasses", "enum",
    "unicodedata", "io", "pandas", "numpy", "openpyxl",
})
# Denetimin (code_check.py) reddettiği yerleşik çağrılar. Yerel sandbox bunların çoğunu çalışırken AYRICA engeller:
# listeden çıkarmak yerel çalıştırmada izin vermeye yetmez, eklemek her çalıştırıcıda geçerlidir.
DEFAULT_FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "setattr", "delattr",
    "breakpoint", "input", "help", "exit", "quit", "memoryview",
})
DEFAULT_PRELUDE = "from code_helpers import *"  # eski INCEKT_PROMPT


@dataclass
class CodeConfig:
    policy: str = "auto"  # "auto" (terminalde sor, değilse çalıştırma) | "ask" | "never" | "always"
    executor: str = "local"  # "local" | "docker" | "auto" (güvenilir tur -> local, güvenilmeyen -> docker)
    timeout: int = 10  # saniye
    project_dir: str | None = None  # model kodunun salt okunur görebileceği klasör; None -> hiçbiri
    docker_image: str = "python:3.12-slim"
    check: bool = True  # çalıştırmadan önce AST izin listesi denetimi (code_check.py)
    allowed_imports: frozenset = DEFAULT_ALLOWED_IMPORTS
    forbidden_calls: frozenset = DEFAULT_FORBIDDEN_CALLS  # genişletmek: DEFAULT_FORBIDDEN_CALLS | {"print"}
    prelude: str = DEFAULT_PRELUDE  # model kodundan önce çalışan güvenilir hazırlık kodu; "" -> yok
    require_approval: tuple = ()  # ör. ("file_write", "network"): bu yetenekler policy="always"da da onay ister
    max_fix_attempts: int = 2  # hata/ret sonrası modelden kaç kez düzeltme istensin


@dataclass
class ToolsConfig:
    folder: str | None = None  # read_file/list_files yalnızca bu klasörü görür (ZINCIR_TOOLS_FOLDER); None -> çalışmazlar
    max_rounds: int = 8  # bir turda en fazla kaç kez araç çağrısı -> sonuç -> model döngüsü; sonra araçsız cevap istenir
    max_output_chars: int = 20000  # modele giden tek araç çıktısının üst sınırı (karakter)
    history_chars: int = 2000  # geçmişe yazılan notta araç başına çıktı sınırı


@dataclass
class TraceConfig:
    """Yerel izleme dosyası (trace_log.py). OpenTelemetry bundan bağımsızdır."""
    file: str | None = None  # ör. "traces.jsonl" (ZINCIR_TRACE_FILE); data_dir altında, tur başına bir satır; None -> kapalı
    content: bool = False  # prompt/cevap ve araç verisi de yazılsın (kişisel veri içerebilir)


@dataclass
class PromptConfig:
    """Oturuma özel prompt'lar. None -> prompts.py'deki metin (oturum dilinde)."""
    system: str | None = None
    summary: str | None = None
    code_retry: str | None = None


@dataclass
class PathConfig:
    data_dir: str = "data"  # ZINCIR_DATA_DIR; göreli ise çalışma dizinine göre
    sessions: str = "sessions"  # oturum kayıtları (data_dir altında; mutlak yol verilirse data_dir yok sayılır)
    title_in_session_dir: bool = True  # oturum klasör adına başlık eklensin mi

    def resolve(self, name: str | None) -> str | None:
        """data_dir altındaki yol; name boşsa None, mutlak yolsa olduğu gibi."""
        if not name:
            return None
        return os.path.expanduser(os.path.join(self.data_dir or "", name))


# ══ Config ════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    gen: GenerationOptions = field(default_factory=GenerationOptions)
    ollama: OllamaOptions = field(default_factory=OllamaOptions)
    thinking: ThinkingConfig = field(default_factory=ThinkingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    code: CodeConfig = field(default_factory=CodeConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    trace: TraceConfig = field(default_factory=TraceConfig)
    prompts: PromptConfig = field(default_factory=PromptConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    language: str | None = None  # "tr" | "en" | None (ZINCIR_LANG > sistem dil ayarı > "en")
    stream: bool = True  # cevabı terminale akıt (CLI); kütüphane çağrıları (send) varsayılan olarak akıtmaz
    record: bool = False  # oturumu diske kaydet (/rec disk_on)
    trusted_input: bool = True  # kullanıcı girdisi güvenilir mi; web uygulamasında False (bkz. SECURITY.md)
    local_only: bool = False  # model çağrıları yalnızca bu cihaza (ZINCIR_LOCAL_ONLY); sınırları: SECURITY.md
    mark_interrupted: bool = False  # kesilen cevabın sonuna "[Yanıt yarıda kesildi]" eklensin mi
    log: bool = False  # ayrıntılı log (reporter "log" seviyesi)
    debug: bool = False  # her turdan sonra geçmiş + performans raporu (/rec stream_on)
    # alan yolu -> "env" | "session" (açıkça kaydedilen kaynaklar; diğerleri varsayılanla karşılaştırılır)
    _sources: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def model(self) -> str:
        """Etkin model: provider.model, boşsa provider.models[provider.name]."""
        return self.provider.model or self.provider.models.get(self.provider.name, "")

    def copy(self) -> Config:
        return copy.deepcopy(self)

    # ── alan yoluyla erişim ("rag.k") — komutlar ve /config için; kod içinde cfg.rag.k yazın ──
    def get(self, path: str) -> Any:
        obj: Any = self
        for part in _split(path):
            if part.startswith("_") or not hasattr(obj, part):
                raise KeyError(t("config.unknown_field", path=path))
            obj = getattr(obj, part)
        return obj

    def set(self, path: str, value: Any, source: str = "session") -> None:
        """Alanı değiştirir (frozen bölümler yeniden kurulur) ve kaynağını kaydeder."""
        parts = _split(path)
        self.get(path)  # alan var mı
        if path == "model":
            parts = ["provider", "model"]
        _set_path(self, parts, value)
        self._sources[".".join(parts)] = source

    def source(self, path: str) -> str:
        """Değerin kaynağı (çevrilmeyen kod): session | env | config (verilen Config/make_config) | default."""
        key = "provider.model" if path == "model" else path
        for candidate in _prefixes(key):
            if candidate in self._sources:
                return self._sources[candidate]
        return "default" if _default_value(key) == self.get(path) else "config"

    def snapshot(self, paths: Iterable[str]) -> list[tuple[str, Any, str]]:
        """(yol, gösterilecek değer, kaynak); anahtarlar maskelenir."""
        rows = []
        for path in paths:
            value = self.get(path)
            if path.endswith("api_keys") and isinstance(value, dict):
                value = {key: ("***" if val else "(empty)") for key, val in value.items()} or "(empty)"
            rows.append((path, value, self.source(path)))
        return rows


def _split(path: str) -> list[str]:
    parts = [p for p in str(path).strip().split(".") if p]
    if not parts:
        raise KeyError(t("config.unknown_field", path=path))
    return parts


def _prefixes(path: str) -> list[str]:
    parts = path.split(".")
    return [".".join(parts[:i]) for i in range(len(parts), 0, -1)]


def _set_path(obj: Any, parts: list[str], value: Any) -> Any:
    """obj içindeki alanı değiştirir; frozen dataclass'larda yeni nesne döndürür (üst nesneye yeniden yazılır)."""
    name = parts[0]
    new_value = value if len(parts) == 1 else _set_path(getattr(obj, name), parts[1:], value)
    if dataclasses.is_dataclass(obj) and obj.__dataclass_params__.frozen:
        return dataclasses.replace(obj, **{name: new_value})
    setattr(obj, name, new_value)
    return obj


_DEFAULT = Config()


def _default_value(path: str) -> Any:
    try:
        return _DEFAULT.get(path)
    except KeyError:
        return None


def _deep_merge(base: dict, over: Mapping) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


ENV_PROVIDER = "ZINCIR_PROVIDER"
ENV_MODEL = "ZINCIR_MODEL"
ENV_DATA_DIR = "ZINCIR_DATA_DIR"
ENV_TRACE_FILE = "ZINCIR_TRACE_FILE"
ENV_TOOLS_FOLDER = "ZINCIR_TOOLS_FOLDER"
ENV_NUM_CTX = "ZINCIR_NUM_CTX"
ENV_LOCAL_ONLY = "ZINCIR_LOCAL_ONLY"


def make_config(*, env: bool = True, **changes: Any) -> Config:
    """Yeni Config: kod varsayılanları < ortam değişkenleri (env=True) < changes.

    changes: bölüm adı -> bölüm nesnesi ya da alan sözlüğü, ya da üst düzey alan:
        make_config(rag={"k": 5}, code={"executor": "docker", "timeout": 3}, language="tr")
        make_config(provider={"name": "openai", "models": {"openai": "gpt-5-mini"}})
    Sözlük alanları (models, api_keys, prices...) varsayılanlarla anahtar bazında birleşir.
    """
    cfg = Config()
    if env:
        for var, path in ((ENV_PROVIDER, "provider.name"), (ENV_MODEL, "provider.model"), (ENV_DATA_DIR, "paths.data_dir"),
                          (ENV_TRACE_FILE, "trace.file"), (ENV_TOOLS_FOLDER, "tools.folder"), (ENV_NUM_CTX, "ollama.num_ctx")):
            value = os.environ.get(var)
            if value:
                if path == "provider.name":
                    value = value.strip().lower()
                cfg.set(path, int(value) if path == "ollama.num_ctx" else value, source="env")
        local_only = os.environ.get(ENV_LOCAL_ONLY, "").strip().lower()
        if local_only:  # yanlış yazılmış değer korumayı sessizce kapatmasın: yalnızca açık "hayır"lar kapatır
            cfg.set("local_only", local_only not in ("0", "false", "no", "off"), source="env")
    for name, value in changes.items():
        if name.startswith("_") or not hasattr(cfg, name) or name == "model":
            raise TypeError(t("config.unknown_field", path=name))
        current = getattr(cfg, name)
        if isinstance(value, Mapping) and dataclasses.is_dataclass(current):
            for field_name, field_value in value.items():
                path = f"{name}.{field_name}"
                old = cfg.get(path)  # bilinmeyen alan -> KeyError
                if isinstance(field_value, Mapping) and isinstance(old, dict):
                    field_value = _deep_merge(old, field_value)
                cfg.set(path, field_value, source="config")
        else:
            cfg.set(name, value, source="config")
    if cfg.provider.name:
        cfg.provider.name = cfg.provider.name.strip().lower()
    return cfg


__all__ = [
    "Config", "make_config", "ProviderConfig", "ThinkingConfig", "MemoryConfig", "RagConfig", "CodeConfig",
    "ToolsConfig", "ToolSpec", "PromptConfig", "PathConfig", "GenerationOptions", "OllamaOptions", "ThinkingOptions", "ResponseFormat",
    "FIELD_ALIASES", "EFFORT_LEVELS", "DEFAULT_ALLOWED_IMPORTS", "DEFAULT_FORBIDDEN_CALLS", "DEFAULT_PRELUDE",
]
