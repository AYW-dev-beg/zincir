"""Tur motoru: bir turun adımlarını SIRAYLA çağırır; işi özellik dosyaları yapar.

Katmanlar:  api (senkron yüzey) / aio (async) / cli (terminal)  ->  session (ChatSession)  ->  engine (bu modül)

Bir tur (_ask_turn):
    mesajları hazırla -> üret (streaming) [<-> araçları çalıştır (tools)] -> [şemayı doğrula (structured)] -> hafızaya yaz (memory)
    -> [kodu çalıştır (code_runner)] -> metrikler (metrics, pricing) -> özetle (memory) -> kaydet (recording)

Özellik dosyaları (bir özelliği değiştirmek için o dosya; nerede çağrıldığı için bu dosya):
    providers    sağlayıcı adaptörleri; cfg'den üretim seçenekleri (build_options, thinking_options)
    streaming    akışı tüketme, olaylar, iptal               code_runner  model kodu: denetim, onay, çalıştırma
    memory       geçmiş ve özetleme                          recording    oturum kaydı ve kaldığı yerden açma
    metrics      tur ölçümleri, oturum toplamları             structured   şema ve onarım döngüsü
    knowledge    RAG bilgi bankası (dosya listesi dahil)      rag          RAG eşikleri ve bağlam metni
    tool_runner  araçlar: işlevden şema, onay, çalıştırma
    settings     bütün ayarlar (Config)                       prompts      modele giden bütün metinler
    interfaces   kendi parçanızı takmak için arayüzler (Memory, Executor, Embedder...)

Kurallar:
- Özellik dosyalarını yalnızca engine import eder; onlar engine'i, session'ı ya da birbirini import etmez.
- Çekirdek modüller (i18n, interfaces, settings, prompts, messages, events, context, structured, tracing) herkesçe import
  edilebilir. Alt modüller yalnızca sahibince: sandbox/executors/code_check <- code_runner,
  documents/embeddings/vectorstores/bm25_index <- knowledge, session_store <- recording.
"""
from __future__ import annotations

import dataclasses
import datetime
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable

# ── Spoke'lar (yalnızca hub import eder) ──
from .i18n import t, use_language
from .prompts import get_prompt
from .code_runner import CODE_POLICIES, CodeRun, CodeRunner
from .providers import (
    Provider,
    ProviderConnectionError,
    ProviderError,
    ProviderRequestError,
    ProviderSettings,
    Usage,
    available_providers,
    build_options,
    default_model,
    get_provider,
    options_to_overrides,
    provider_needs_key,
    provider_settings,
    runs_locally,
    thinking_options,
)
from .commands import COMMANDS, execute_slash_command, looks_like_command, run_slash_command
from .memory import ChatMemory
from .pricing import Price, format_price, resolve_price
from .metrics import (
    Metrics, MetricsTracker, ModelCall, add_attempt, cost_parts, format_cost, total_usage, unpriced_note,
)
from .recording import EventingMemory, Recorder, list_sessions
from .streaming import StreamCancelled, consume_stream, estimate_output, read_quietly
from .tool_runner import ToolRun, ToolRunner, expand_tools, history_note, to_tools
from .rag import (
    RagThresholds,
    build_prompt,
    is_relevant,
    retrieve_and_format_context,
)

# ── Çekirdek (herkes import edebilir) ──
from . import tracing
from .interfaces import AssistantEngine, Executor, Memory, SearchEngine, resolve_memory
from .messages import Message, TextPart, ToolCallPart, to_message
from .structured import enforce as enforce_schema, to_spec
from .context import CallContext, taint
from .console import TerminalRenderer, clear_status, print_reporter, show_only_status, show_status, terminal_approver, terminal_tool_approver
from .console import print_result_issues as _print_result_issues
from .events import Notice, fan_out
from .settings import Config, GenerationOptions, OllamaOptions, ThinkingOptions, make_config

# ── Raporlama ──
# Reporter(seviye, mesaj). Seviyeler: "info" (durum), "warn" (uyarı), "error", "log" (log=True iken ayrıntı),
# "report" (cfg.debug / metrik raporları). Model cevabının akışı (stream) bunun dışındadır.
Reporter = Callable[[str, str], None]


def null_reporter(level: str, message: str) -> None:
    """Kütüphane kullanımı: hiçbir şey basmaz (uyarılar yine TurnResult.warnings'e toplanır)."""


# Tur sırasında uyarıların toplandığı liste. ContextVar: her çağrı kendi değerini kurar ve geri alır;
# iç içe çağrılarda ve farklı thread'lerde birbirine karışmaz (memory gibi derindeki modüller de _emit'e
# gider, onlara bağlam nesnesi taşımak gerekmez).
_TURN_WARNINGS: ContextVar[list[str] | None] = ContextVar("turn_warnings", default=None)
# Sürmekte olan turun bağlamı: hafıza olayları kayda yazılırken turun sağlayıcı/modeli eklenir.
_CURRENT_CTX: ContextVar[CallContext | None] = ContextVar("current_ctx", default=None)


@dataclass
class TurnResult:
    """Tek turun sonucu. ask_result() hata durumunda istisna fırlatmaz; her zaman bunu döndürür.

    error_kind: None (başarılı)
                | "config"     model/sağlayıcı çözülemedi (anahtar yok, paket yok, varsayılan model yok)
                | "empty"      model boş yanıt verdi (kurtarma denemesi de boş)
                | "cancelled"  tur cevap gelmeden iptal edildi (cancel); kısmi cevapla iptalde ok=True, interrupted=True
                | "input"      boş/geçersiz istek   | "command" slash komutu başarısız
                | "schema"     çıktı (düzeltme denemelerinden sonra da) şemaya uymadı; text son yanıttır
                | "unexpected" sınıflandırılmamış istisna
                | sağlayıcı hataları (ProviderError.kind): "timeout", "connection", "rate_limit", "server",
                  "auth", "request", "blocked", "provider" (türü belirsiz)
    retryable : aynı isteği tekrar denemek anlamlı mı (timeout/connection/rate_limit/server/empty)
    retry_after: sunucunun önerdiği bekleme (sn), status: HTTP kodu; biliniyorsa
                Turda bir araç çalıştıysa hep False: yeniden deneme aracı (ör. sipariş verme) ikinci kez çalıştırırdı.
    Boş ya da hatalı turlar hafızaya yazılmaz; aynı soru güvenle yeniden denenebilir.
    """
    text: str = ""
    ok: bool = False
    data: Any = None  # schema verildiyse doğrulanmış çıktı (dataclass/pydantic örneği ya da JSON değeri)
    trusted: bool = True  # tur güvenilir girdiyle mi yapıldı (güvenilmeyen girdi/bağlam varsa False)
    kind: str = "chat"  # "chat" (model cevabı) | "command" (slash komutu; text = geri bildirim)
    error: str | None = None
    error_kind: str | None = None
    exception: BaseException | None = field(default=None, repr=False)
    retryable: bool = False
    retry_after: float | None = None
    status: int | None = None
    provider: str = ""
    model: str = ""
    usage: Usage | None = None  # turdaki tüm model çağrılarının toplamı
    metrics: Metrics | None = None  # model hiç cevap vermediyse (ör. bağlantı hatası) None
    cost: float | None = None  # turdaki tüm model çağrıları (= metrics.turn_cost); birinin fiyatı bilinmiyorsa None
    # cost'un dökümü: "answer", "recovery", "repair", "code_fix", "summary", "retry" (önceki başarısız denemeler)
    cost_parts: dict[str, float | None] = field(default_factory=dict)
    interrupted: bool = False  # akış yarıda kesildi; text o ana kadar alınan kısmı içerir
    warnings: list[str] = field(default_factory=list)
    code_runs: list[CodeRun] = field(default_factory=list)
    tool_runs: list[ToolRun] = field(default_factory=list)  # çalışan/engellenen araçlar (başarısız turda da dolu)
    attempts: int = 1  # api.send_all yeniden denediyse toplam deneme sayısı

    def __str__(self) -> str:
        return self.text

    def add_failed_attempt(self, earlier: TurnResult) -> None:
        """Yeniden denemede: önceki başarısız denemenin token ve maliyetini bu sonuca ekler."""
        if earlier.metrics is None:
            return
        self.metrics = add_attempt(self.metrics, earlier.metrics)
        self.cost = self.metrics.turn_cost
        self.cost_parts = {**self.cost_parts, "retry": earlier.cost}


def _tools_ran(result: TurnResult) -> bool:
    return any(run.blocked_by is None for run in result.tool_runs)


def create_search_engine(cfg: Config, report: Reporter | None = None) -> SearchEngine:
    """Dosya tabanlı RAG (knowledge verilmeyen oturumlar): knowledge.kb_from_list_file. Paketler yalnızca liste
    dosyası varsa yüklenir; yoksa FileNotFoundError (RAG kapalı)."""
    from .knowledge import kb_from_list_file

    return kb_from_list_file(cfg, report)


class BaseEngine:
    # Retry ve özet çağrılarında kullanılan sabit sıcaklık
    AUX_TEMPERATURE = 0.3

    def __init__(
        self,
        cfg: Config | None = None,
        *,
        provider: Provider | None = None,
        confirm_code: Callable[[str, int], bool] | str | None = None,
        reporter: Reporter | None = None,
        session_title: str | None = None,
        resume_session: str | None = None,
        approver: Callable[[str, int], bool] | None = None,
        executor: Executor | None = None,
        memory: Memory | Callable[[], Memory] | None = None,
    ):
        # Tüm durum/uyarı/log çıktıları buradan geçer; None -> terminale bas (print_reporter)
        self.reporter: Reporter = reporter or print_reporter
        # Oturumun ayarları (oturumun kendi kopyası; komutlar bunu değiştirir). Okuma: self.cfg.rag.k gibi.
        self.cfg: Config = cfg if cfg is not None else make_config()
        # Sağlayıcı: enjekte edilen örnek > cfg.provider.name
        if provider is not None:
            self.provider: Provider = provider
            self.provider_name: str = provider.name or self.cfg.provider.name
        else:
            self.provider_name = self.cfg.provider.name.strip().lower()
            self._require_local(self.provider_name, self.cfg.model)
            self.provider = get_provider(self.provider_name, provider_settings(self.cfg, self.provider_name))
        self.model_name = self.cfg.model
        self._active_loaded_model: str | None = self.model_name
        self._active_loaded_provider: Provider = self.provider

        self.metrics = MetricsTracker()  # oturum toplamları (token, maliyet)

        # Geçmiş: verilen hafıza ya da ChatMemory. Arayüz ve isteğe bağlı üyeler: interfaces.Memory.
        self.memory: Memory = self._attach_memory(ChatMemory() if memory is None else resolve_memory(memory))

        # Özellik nesneleri: engine yalnızca sırayla çağırır, işi bunlar yapar.
        self.recorder = Recorder(self.cfg, self.memory, self._emit, self._event_target, title=session_title)
        self.code = CodeRunner(self.cfg, self.memory, self._emit, ask_fix=self._ask_code_fix,
                               confirm_code=confirm_code, approver=approver, executor=executor)
        if resume_session:
            self.recorder.resume(resume_session, self.provider_name, self.model_name)

    def _attach_memory(self, memory: Memory) -> Memory:
        """Hafızayı oturuma bağlar: raporlama, kayıt olayları, özetleme eşiği ve sistem prompt'u."""
        def on_event(event: dict) -> None:
            self.recorder.on_memory_event(event)

        if hasattr(memory, "report"):
            memory.report = self._emit
        if hasattr(memory, "on_event"):
            memory.on_event = on_event
        else:
            memory = EventingMemory(memory, on_event)
        memory.set_system_prompt(self._resolve_system_prompt())
        return memory

    def _event_target(self) -> tuple[str, str]:
        """Hafıza olayı yazılırken (sağlayıcı, model): tur sürüyorsa turun hedefi, değilse oturumunki."""
        ctx = _CURRENT_CTX.get()
        return (ctx.provider_name, ctx.model) if ctx else (self.provider_name, self.model_name)

    def _emit(self, level: str, message: str) -> None:
        """Reporter'a iletir; bir tur sürerken uyarı/hataları o turun TurnResult.warnings listesine de ekler."""
        collected = _TURN_WARNINGS.get()
        if level in ("warn", "error") and collected is not None:
            collected.append(message)
        try:
            self.reporter(level, message)
        except Exception:
            pass  # raporlama hatası asıl işi bozmasın
        ctx = _CURRENT_CTX.get()
        if ctx is not None and ctx.on_event is not None:
            try:
                ctx.send(Notice(level, message))
            except Exception:
                pass

    def _context_window(self) -> int:
        return int(self.cfg.memory.context_window or self.cfg.ollama.num_ctx)

    def _resolve_token_limit(self) -> int:
        """Özetleme eşiği (token); 0 -> özetleme kapalı.

        None -> bağlam penceresinin %70'i; 1-100 arası sayı ya da "70%" -> yüzde; 100'den büyük -> mutlak token; 0 -> kapalı.
        (100 token'dan küçük mutlak sınır anlamsız olduğundan küçük sayılar yüzde olarak yorumlanır.)
        """
        value = self.cfg.memory.summarize_at
        percent = None
        absolute = None
        try:
            if value is None:
                percent = 70.0
            elif isinstance(value, str) and value.strip().endswith("%"):
                percent = float(value.strip()[:-1])
            else:
                number = float(value)
                if number <= 100:
                    percent = number
                else:
                    absolute = int(number)
            if percent is not None and percent < 0:
                raise ValueError(value)
        except (TypeError, ValueError):
            self._emit("warn", t("engine.bad_token_limit", value=repr(value)))
            percent = 70.0
        if percent == 0:
            return 0
        if percent is not None:
            absolute = int(self._context_window() * min(max(percent, 1.0), 100.0) / 100.0)
        return max(int(absolute or 0), 1)

    def set_system_prompt(self, system_prompt):
        """Oturumun sistem prompt'unu değiştirir (cfg.prompts.system). None -> prompts.py'deki varsayılan."""
        self.cfg.set("prompts.system", system_prompt)
        self.memory.set_system_prompt(self._resolve_system_prompt())

    def clear_history(self):
        self.memory.clear_history()

    def session_info(self) -> dict:
        """Oturum kaydı bilgisi: id, title, path (henüz yazılmadıysa None), recording."""
        return self.recorder.info()

    def set_session_title(self, title: str | None) -> None:
        """Oturum başlığını değiştirir; kayıt klasörü varsa yeniden adlandırılır."""
        self.recorder.set_title(title)

    # ── commands/session için sağlayıcı ve fiyat bilgisi (onlar providers/pricing'i import etmesin) ──
    @staticmethod
    def available_providers() -> list[str]:
        return available_providers()

    @staticmethod
    def provider_needs_key(name: str) -> bool:
        return provider_needs_key(name)

    def provider_has_key(self, name: str) -> bool:
        """Anahtar ayarda ya da ortam değişkeninde var mı."""
        return bool(provider_settings(self.cfg, name).api_key)

    def price_label(self, provider: str | None = None, model: str | None = None) -> str:
        return format_price(resolve_price(self.cfg.provider.prices, provider or self.provider_name, model or self.model_name))

    def _require_local(self, provider_name: str, model: str, ask_server: bool = False) -> None:
        """cfg.local_only: cihazdan çıkacak isteği gönderilmeden durdurur (ValueError). Her model çağrısının hedefi buradan geçer;
        ask_server=True Ollama'ya modelin bulutta çalışıp çalışmadığını da sorar (ulaşılamazsa ConnectionError)."""
        if self.cfg.local_only and not runs_locally(self.cfg, provider_name, model, ask_server):
            raise ValueError(t("provider.not_local", target=f"{provider_name}/{model}" if model else provider_name))

    def set_model(self, new_model_name: str, unload_previous: bool | None = None):
        """Model değiştirirken önceki modeli isteğe bağlı olarak bellekten düşürür."""
        self._require_local(self.provider_name, new_model_name)
        should_unload = (
            self.cfg.provider.unload_on_switch if unload_previous is None else unload_previous
        )
        previous_model = self._active_loaded_model or self.model_name

        if should_unload and previous_model and previous_model != new_model_name:
            self._unload_model(previous_model, self._active_loaded_provider)

        self.model_name = new_model_name
        self._active_loaded_model = new_model_name
        self._active_loaded_provider = self.provider

    def set_provider(
        self,
        provider_name: str,
        model_name: str | None = None,
        unload_previous: bool | None = None,
    ):
        """Sağlayıcıyı (ve isteğe bağlı modeli) değiştirir.

        Sıra: (1) yeni sağlayıcı doğrulanır (hata verirse hiçbir şey değişmez),
        (2) önceki model ÖNCEKİ sağlayıcıda boşaltılır (bulutta işlem yok),
        (3) sağlayıcı ve model değiştirilir.
        """
        new_name = (provider_name or "").strip().lower()
        self._require_local(new_name, model_name or self.cfg.provider.models.get(new_name, ""))
        new_provider = get_provider(new_name, provider_settings(self.cfg, new_name))

        should_unload = (
            self.cfg.provider.unload_on_switch if unload_previous is None else unload_previous
        )
        old_provider = self._active_loaded_provider or self.provider
        old_model = self._active_loaded_model or self.model_name
        target_model = model_name or self.cfg.provider.models.get(new_name)
        if not target_model and new_name == self.provider_name:
            target_model = self.model_name
        target_model = target_model or default_model(self.cfg, new_name)
        if not target_model:
            raise ValueError(t("provider.no_default_model", provider=new_name))

        same_target = old_provider is new_provider and old_model == target_model
        if should_unload and old_model and not same_target:
            self._unload_model(old_model, old_provider)

        self.provider = new_provider
        self.provider_name = new_name
        self.model_name = target_model
        self._active_loaded_model = target_model
        self._active_loaded_provider = new_provider

    def _unload_model(self, target_model: str, provider: Provider | None = None):
        """Yerel sağlayıcıda (Ollama) belirtilen modeli bellekten kaldırır; bulutta işlem yok."""
        try:
            (provider or self.provider).unload(target_model)
            if self.is_log_enabled():
                self._emit("log", t("engine.model_unloaded", model=target_model))
        except Exception as unload_err:
            if self.is_log_enabled():
                self._emit("log", t("engine.unload_failed", model=target_model, error=unload_err))

    def is_log_enabled(self) -> bool:
        return bool(self.cfg.log)

    def _resolve_system_prompt(self) -> str:
        """cfg.prompts.system; yoksa oturum dilinde varsayılan (prompts.py)."""
        val = self.cfg.prompts.system
        return get_prompt("system_default") if val is None else val

    def _summary_prompt(self) -> str:
        val = self.cfg.prompts.summary
        return val if isinstance(val, str) and val.strip() else get_prompt("summary")

    def _ctx_options(self, ctx: CallContext, **extra_overrides) -> GenerationOptions:
        """Turun üretim seçenekleri (providers.build_options): çağrı override'ları + ek override'lar."""
        return build_options(self.cfg, ctx.provider_name, {**ctx.overrides, **extra_overrides})

    def _prepare_messages(self, prompt) -> list[Message]:
        """Bağlam + bu turun kullanıcı mesajı. prompt: str | Message | parça listesi."""
        return list(self.memory.messages_history) + [to_message(prompt)]

    def _stream(self, stream_response, ctx: CallContext, phase: str = "answer", messages=None, parts=None):
        ctx.status("fixing" if phase in ("code_fix", "repair") else "waiting")  # akış tembeldir: istek şimdi gider
        price = resolve_price(self.cfg.provider.prices, ctx.provider_name, ctx.model)
        text, usage, cut = consume_stream(stream_response, ctx, phase, messages, emit=self._emit,
                                          mark_interrupted=self.cfg.mark_interrupted, parts=parts,
                                          paid=price != Price(0.0, 0.0))
        self._add_call(ctx, phase, usage, ctx.provider_name, ctx.model)
        return text, cut

    def _add_call(self, ctx: CallContext, phase: str, usage, provider_name: str, model: str) -> None:
        """Her model çağrısı buraya düşer; turun token ve maliyeti bu listeden hesaplanır (_settle)."""
        ctx.calls.append(ModelCall(phase, usage, resolve_price(self.cfg.provider.prices, provider_name, model)))

    def _ask_code_fix(self, ctx: CallContext, messages) -> str:
        """CodeRunner için: modelden düzeltilmiş kod ister ("code_fix" akışı, düşünme kapalı, düşük sıcaklık)."""
        stream = ctx.provider.stream(ctx.model, messages, options=self._ctx_options(ctx, temperature=self.AUX_TEMPERATURE, tools=()),
                                     think=ThinkingOptions(enabled=False))
        text, _ = self._stream(stream, ctx, phase="code_fix", messages=messages)
        return text

    def _recover_empty_after_think(self, ctx: CallContext, safe_messages):
        """Düşünme sonrası boş cevap gelirse düşünme kapalı olarak tek seferlik güvenli deneme yapar."""
        try:
            if self.is_log_enabled():
                self._emit("log", t("engine.recovery_start"))
            fallback_messages = list(safe_messages) + [
                Message.of("system", get_prompt("recovery"))
            ]
            retry_stream = ctx.provider.stream(
                ctx.model,
                fallback_messages,
                options=self._ctx_options(ctx, **self._no_more_tools(ctx)),
                think=ThinkingOptions(enabled=False),
            )
            return self._stream(retry_stream, ctx, phase="recovery", messages=fallback_messages)
        except Exception as retry_err:
            if self.is_log_enabled():
                self._emit("log", t("engine.recovery_failed", error=retry_err))
            return "", False

    def _history_text(self) -> str:
        export = getattr(self.memory, "export_as_text", None)
        return export() if export else "".join(f"{m.role}: {m.text}\n" for m in self.memory.messages_history)

    def _settle(self, ctx: CallContext, result: TurnResult) -> None:
        """Turun token ve maliyeti: başarısız turda da, özetleme bittikten sonra da bir kez hesaplanır."""
        if not ctx.calls:
            return
        result.usage = total_usage(ctx.calls)
        result.metrics = self.metrics.record(ctx.calls)
        result.cost = result.metrics.turn_cost
        result.cost_parts = cost_parts(ctx.calls)
        if result.ok:
            try:
                self._print_reports(ctx, result.metrics, result.usage, result.text)
            except Exception as e:
                self._emit("warn", t("turn.post_failed", error=e))

    def _print_reports(self, ctx: CallContext, metrics, usage, full_response):
        if self.cfg.debug:
            self._emit("report", "\n".join([
                t("report.history_header"),
                self._history_text(),
                t("report.performance", provider=ctx.provider_name, model=ctx.model, m=metrics,
                  cost=format_cost(metrics.turn_cost)),
            ]))

        if self.is_log_enabled():
            self._emit("log", t("log.history", value=self.memory.messages_history))
            self._emit("log", f"chunk: {usage.raw if usage is not None else {}}")
            self._emit("log", t("log.full_history", value=getattr(self.memory, "total_history", None)))
            self._emit("log", t("log.answer", value=full_response))

        if ctx.stream:  # akışsız modda metrik satırı basılmaz (TurnResult.metrics'te var)
            self._emit(
                "report",
                t("report.turn_line", m=metrics, cost=f"{metrics.session_cost:.6f}",
                  speed=t("report.speed", value=metrics.tokens_per_sec) if metrics.tokens_per_sec else "",
                  unpriced=unpriced_note(metrics)),
            )

    def _context_trusted(self) -> bool:
        """tainted: kendi hafızası meta işaretini saklamasa bile güvenilmeyen içerik unutulmasın (EventingMemory)."""
        return not (getattr(self.memory, "tainted", False)
                    or any(m.meta.get("untrusted") for m in self.memory.messages_history))

    # ── ask() ve yardımcıları
    def _sync_loaded_model(self, provider: Provider, model: str) -> None:
        """Bu turun modeli bellektekinden farklıysa önceki boşaltılır (aynı model keep_alive süresince bellekte kalır)."""
        loaded = (self._active_loaded_provider, self._active_loaded_model)
        if self.cfg.provider.unload_on_switch and loaded[1] and loaded != (provider, model):
            self._unload_model(loaded[1], loaded[0])
        self._active_loaded_model, self._active_loaded_provider = model, provider

    def unload(self) -> None:
        """Son kullanılan modeli bellekten boşaltır (Ollama); bulutta işlem yok."""
        if self._active_loaded_model:
            self._unload_model(self._active_loaded_model, self._active_loaded_provider)

    def _refresh_system_prompt(self):
        """Her turda: dil ya da cfg.prompts.system değiştiyse sistem prompt'u güncel kalsın."""
        self.memory.set_system_prompt(self._resolve_system_prompt())

    @staticmethod
    def _no_more_tools(ctx: CallContext) -> dict:
        """Araçlı turda araç istenmesin ama tanımları kalsın (mesajlardaki araç parçaları için gerekli)."""
        return {"tool_choice": "none"} if ctx.overrides.get("tools") else {}

    def _generate(self, ctx: CallContext, safe_messages, think, runner: ToolRunner | None = None):
        """(metin, kesildi_mi, mesajlar). Araç varsa: model çağırdıkça çalıştırıp sonuçla yeniden sorar
        (en fazla cfg.tools.max_rounds); metin yalnızca son cevaptır."""
        safe_messages = list(safe_messages)
        rounds = max(int(self.cfg.tools.max_rounds), 0) if runner else 0
        for number in range(rounds + 1):
            last = runner is not None and number == rounds
            if last and number:
                self._emit("warn", t("tool.max_rounds", limit=rounds))
            stream_response = ctx.provider.stream(
                ctx.model,
                safe_messages,
                options=self._ctx_options(ctx, **(self._no_more_tools(ctx) if last else {})),
                think=think,
            )
            parts: list = []
            full_response, interrupted = self._stream(
                stream_response, ctx, phase="answer", messages=safe_messages, parts=parts)
            calls = [p for p in parts if isinstance(p, ToolCallPart)]
            if not calls or last or interrupted or ctx.cancelled():
                break
            safe_messages.append(Message("assistant", parts))
            safe_messages.append(Message("tool", runner.run(ctx, calls)))
            if ctx.cancelled():
                break

        if not full_response.strip() and not ctx.cancelled():
            retry_resp, retry_interrupted = self._recover_empty_after_think(ctx, safe_messages)
            if retry_resp.strip():
                full_response, interrupted = retry_resp, retry_interrupted
        return full_response, interrupted, safe_messages

    def _record_turn(self, ctx: CallContext, prompt, full_response, messages_time, run_code: bool = True) -> None:
        """Turu hafızaya yazar (kayıt açıksa hafıza olayları oturum dosyasına da gider).
        Boş yanıtta hiçbir şey yazılmaz (yeniden deneme temiz kalsın)."""
        if not full_response:
            return
        question = to_message(prompt)
        self.memory.add(Message("user", list(question.parts), time=messages_time, meta={**question.meta, **taint(ctx)}))
        answer_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # cevap: üretimin bittiği an
        if ctx.tool_runs:
            self.memory.add(Message.of("system", history_note(ctx.tool_runs, self.cfg.tools), time=answer_time,
                                       meta={"kind": "tool_result", **taint(ctx)}))
        self.memory.add(Message.of("assistant", full_response, time=answer_time, meta=taint(ctx)))
        if run_code and not ctx.cancelled():  # durdurulan ya da yapılandırılmış (JSON) cevapta kod çalıştırılmaz
            self.code.run(ctx, full_response, max_retries=int(self.cfg.code.max_fix_attempts))
        if hasattr(self.memory, "total_token"):
            # Toplam değil, son çağrının bağlamı. Akış yarıda kesilince kesin kullanım gelmez: sayaç olduğu gibi kalır.
            usages = [c.usage for c in ctx.calls if c.usage is not None and not c.usage.partial and c.phase != "code_fix"]
            if usages:
                self.memory.total_token = usages[-1].prompt_tokens + usages[-1].generation_tokens

    def _enforce_schema(self, ctx: CallContext, safe_messages, text, spec, retries: int, think):
        """(metin, data, hata): structured.enforce + onarım çağrısı (hata modele bildirilir)."""
        def repair(last_text, err):
            repair_messages = list(safe_messages) + [
                Message.of("assistant", last_text),
                Message.of("user", get_prompt("schema_repair", error=err)),
            ]
            stream = ctx.provider.stream(ctx.model, repair_messages,
                                         options=self._ctx_options(ctx, **self._no_more_tools(ctx)), think=think)
            new_text, _ = self._stream(stream, ctx, phase="repair", messages=repair_messages)
            return new_text

        return enforce_schema(
            spec, text, retries, repair, cancelled=ctx.cancelled,
            on_retry=lambda e, n: self._emit("info", t("schema.repairing", error=e, attempt=n, retries=retries)),
        )

    def _maybe_summarize(self, ctx: CallContext):
        if ctx.cancelled():  # durdurulan tur yeni bir model çağrısı başlatmasın; eşik aşıldıysa sonraki turda özetlenir
            return
        if getattr(self.memory, "max_token_limit", None) == 0:  # summarize_at=0; kendi hafızasını yazan bunu denetlemeyebilir
            return
        if not (hasattr(self.memory, "should_summarize") and self.memory.should_summarize()):
            return
        self._require_local(self.provider_name, self.model_name, ask_server=True)  # tur başka bir hedefe gitmiş olabilir
        options = build_options(self.cfg, self.provider_name, {"temperature": self.AUX_TEMPERATURE})

        def complete(messages):
            attributes = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": self.provider_name,
                          "gen_ai.request.model": self.model_name, "zincir.phase": "summary"}
            pieces, usage = [], None
            ctx.status("summarizing")
            with tracing.span(f"chat {self.model_name}", attributes, kind="client") as current:
                # Özet metni kullanıcıya gösterilmez: olay gönderilmez, yarım kalan özet de kullanılmaz (hata yükselir).
                stream = self.provider.stream(self.model_name, messages, options=options, think=ThinkingOptions(enabled=False))
                try:
                    for event in read_quietly(stream, ctx):
                        pieces.append(event.content)
                        usage = event.usage or usage
                        if event.truncated:
                            self._emit("warn", t("stream.truncated", phase="summary"))
                except StreamCancelled as stop:
                    # Cevap tamam, geçmiş olduğu gibi kalır: özetin yarım kaldığı bildirilmez, yalnızca olası ücret.
                    price = resolve_price(self.cfg.provider.prices, self.provider_name, self.model_name)
                    if stop.requested and price != Price(0.0, 0.0):
                        self._emit("warn", t("stream.cancelled_cost" if usage is None else "stream.cancelled_cost_estimated"))
                    if usage is not None:
                        self._add_call(ctx, "summary", estimate_output(usage, sum(map(len, pieces))),
                                       self.provider_name, self.model_name)
                    return ""
                if usage is not None:
                    tracing.set_attributes(current, {"gen_ai.usage.input_tokens": usage.prompt_tokens,
                                                     "gen_ai.usage.output_tokens": usage.generation_tokens})
            self._add_call(ctx, "summary", usage, self.provider_name, self.model_name)
            return "".join(pieces)

        self.memory.summarize_and_reset(complete, self._summary_prompt())

    def _maybe_save(self):
        self.recorder.save(self.provider_name, self.model_name)

    def _resolve_call_target(self, model_name, provider_name):
        """Bu çağrıya özel (provider, provider_adı, model); verilmediyse etkin değerler."""
        if not model_name and not provider_name:
            self._require_local(self.provider_name, self.model_name, ask_server=True)
            return self.provider, self.provider_name, self.model_name
        name = (provider_name or self.provider_name).strip().lower()
        provider = self.provider
        self._require_local(name, model_name or "")
        if name != self.provider_name:
            provider = get_provider(name, provider_settings(self.cfg, name))
        model = model_name or (
            self.model_name if name == self.provider_name else default_model(self.cfg, name)
        )
        if not model:
            raise ValueError(t("provider.no_model", provider=name))
        self._require_local(name, model, ask_server=True)
        return provider, name, model

    def ask_result(self, prompt, *args, **kwargs) -> TurnResult:
        """Tek tur sorar ve TurnResult döndürür; hata/boş yanıtta istisna fırlatmaz, hata mesajı basmaz.
        Tur sırasındaki uyarılar reporter'a gider ve result.warnings'e de eklenir. Argümanlar: _ask_turn."""
        warnings: list[str] = []
        token = _TURN_WARNINGS.set(warnings)
        try:
            with use_language(self.cfg.language):
                result = self._ask_turn(prompt, *args, **kwargs)
        finally:
            _TURN_WARNINGS.reset(token)
        result.warnings = list(dict.fromkeys(warnings + result.warnings))  # sıra korunur, tekrarlar atılır
        return result

    def _ask_turn(
        self,
        prompt,
        think_override=None,
        stream_output=None,
        on_content=None,
        history_prompt=None,
        model_name=None,
        provider_name=None,
        options=None,
        on_event=None,
        on_thinking=None,
        cancel=None,
        schema=None,
        tools=None,
        approve=None,
        schema_retries: int = 2,
        trusted: bool | None = None,
    ) -> TurnResult:
        """Argümanların hepsi yalnızca BU çağrı için geçerlidir; motorun kalıcı alanları değiştirilmez (CallContext):
        think_override : bool | "low"/"medium"/"high" | ThinkingOptions
        stream_output  : bool
        model_name / provider_name : bu tur için başka model/sağlayıcı (sağlayıcı değişirse model_name ya da
                         cfg.provider.models varsayılanı gerekir)
        options        : dict | GenerationOptions, ör. {"temperature": 0.2, "max_output_tokens": 500};
                         ortak olmayan anahtarlar (num_ctx, min_p...) ham `extra`'ya gider
        history_prompt : geçmişe yazılacak kullanıcı mesajı (ör. RAG bağlamı olmadan ham soru); None ise prompt
        on_event       : callable(olay) -> tur olayları (bkz. events.py); stream_output=True ise terminal de eklenir
        on_thinking    : callable(metin) -> düşünme parçaları
        cancel         : threading.Event; set edilince akış durur (gelen kısım korunur, error_kind="cancelled" olabilir)
        schema         : dataclass | pydantic modeli | JSON şeması (dict) | tip -> r.data doğrulanmış çıktı
                         (yerel yapılandırılmış çıktı destekleniyorsa kullanılır; şema talimatı mesaja eklenir)
        tools          : modelin çağırabileceği işlevler (işlev, Tool, hazır araç adı ya da araç dosyası yolu listesi); çalışanlar r.tool_runs'ta
        approve        : callable(çağrı) -> bool; her araç çağrısından önce sorulur (çağrı.name, çağrı.arguments)
        schema_retries : çıktı şemaya uymazsa hatayı modele bildirip kaç kez düzeltme isteneceği
        trusted        : bu turun girdisi güvenilir mi (None -> True). Bağlamda güvenilmeyen içerik varsa tur yine
                         güvenilmez sayılır; güvenilmeyen turun mesajları işaretlenir (meta["untrusted"])
        """
        result = TurnResult(provider=self.provider_name, model=self.model_name)
        if hasattr(self.memory, "max_token_limit"):
            self.memory.max_token_limit = self._resolve_token_limit()  # ayar/pencere değiştiyse güncel kalsın

        think = thinking_options(self.cfg, think_override, warn=lambda m: self._emit("warn", m))
        stream = bool(self.cfg.stream if stream_output is None else stream_output)
        messages_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            target = self._resolve_call_target(model_name, provider_name)
        except ConnectionError as e:  # local_only denetimi Ollama'ya ulaşamadı
            return self._fail(result, "connection", ProviderConnectionError(str(e)))
        except Exception as e:
            return self._fail(result, "config", e)
        result.provider, result.model = target[1], target[2]

        provider, provider_name_eff, model = target
        self._sync_loaded_model(provider, model)
        spec = None
        if schema is not None:
            try:
                spec = to_spec(schema)
            except Exception as e:
                return self._fail(result, "input", e)
        overrides = options_to_overrides(options)
        runner = None
        if tools:
            try:
                runner = ToolRunner(to_tools(tools), self.cfg.tools, self._emit, approve)
            except (TypeError, ValueError) as e:
                return self._fail(result, "input", e)
            overrides["tools"] = runner.specs()
        call_prompt = prompt
        if spec is not None:
            if runner is None:  # bazı sağlayıcılar ikisini birlikte kabul etmez; araçlı turda talimat + doğrulama yeter
                overrides["response_format"] = spec.response_format()
            user_msg = to_message(prompt)
            call_prompt = Message(user_msg.role, list(user_msg.parts) + [TextPart("\n\n" + spec.instruction())])
            if history_prompt is None:
                history_prompt = prompt  # geçmişe şema talimatı yazılmaz
        renderer = TerminalRenderer(show_thinking=bool(self.cfg.thinking.show)) if stream else None
        ctx = CallContext(
            provider=provider,
            provider_name=provider_name_eff,
            model=model,
            overrides=overrides,
            stream=stream,
            on_content=on_content,
            on_thinking=on_thinking,
            on_event=fan_out(renderer, on_event),
            cancel=cancel,
            trusted_input=(trusted is not False) and self._context_trusted(),
        )
        result.trusted = ctx.trusted
        result.tool_runs = ctx.tool_runs  # aynı liste: tur yarıda kalsa da dolu
        ctx_token = _CURRENT_CTX.set(ctx)
        try:
            self._refresh_system_prompt()
            safe_messages = self._prepare_messages(call_prompt)
            if self.is_log_enabled():
                self._emit("log", f"safe_messages: {safe_messages}\n")
                self._emit(
                    "log",
                    f"provider={ctx.provider_name} | model={ctx.model} | think={think} | "
                    f"call_overrides={ctx.overrides} | keep_alive={self.cfg.ollama.keep_alive if ctx.provider_name == 'ollama' else None}\n"
                )

            try:
                try:
                    text, interrupted, safe_messages = self._generate(ctx, safe_messages, think, runner)
                except ProviderRequestError as e:
                    if "response_format" not in ctx.overrides:
                        raise
                    self._emit("warn", t("schema.native_rejected", error=e))
                    ctx = dataclasses.replace(
                        ctx, overrides={k: v for k, v in ctx.overrides.items() if k != "response_format"}
                    )
                    _CURRENT_CTX.set(ctx)
                    text, interrupted, safe_messages = self._generate(ctx, safe_messages, think, runner)
                if spec is not None and text.strip() and not ctx.cancelled():
                    text, result.data, schema_error = self._enforce_schema(
                        ctx, safe_messages, text, spec, schema_retries, think
                    )
                    if schema_error is not None:
                        result.text = text
                        result.ok, result.error_kind, result.error = False, "schema", str(schema_error)
                        result.exception = schema_error
                        return result  # şemaya uymayan cevap hafızaya yazılmaz
            except ProviderError as e:
                return self._fail(result, e.kind, e)
            except Exception as e:
                return self._fail(result, "unexpected", e)

            result.text, result.interrupted = text, interrupted
            if not text.strip() and ctx.cancelled():
                result.error_kind = "cancelled"
                result.error = t("turn.cancelled")
                return result
            if not text.strip():
                result.error_kind = "empty"
                result.error = t("turn.empty")
                result.retryable = not _tools_ran(result)
                return result
            result.ok = True

            # Üretilen cevap, sonraki adımlar (kayıt/rapor) hata verse bile kaybolmasın.
            try:
                self._record_turn(ctx, history_prompt if history_prompt is not None else prompt, text, messages_time,
                                  run_code=spec is None)
            except Exception as e:
                self._emit("warn", t("turn.post_failed", error=e))
            result.code_runs = list(ctx.code_runs)

            # Özetleme ve geçmiş kaydı motorun kalıcı (etkin) modeliyle yapılır.
            try:
                self._maybe_summarize(ctx)
                self._maybe_save()
            except Exception as e:
                self._emit("warn", t("turn.summary_failed", error=e))
            return result
        finally:
            result.trusted = ctx.trusted  # araç çıktısı turu güvenilmez yapmış olabilir
            self._settle(ctx, result)  # her çıkışta: başarısız turun parası da harcandı
            if renderer is not None:
                clear_status()  # olay gelmeden biten turda (hata, Ctrl+C) durum satırı ekranda kalmasın
            _CURRENT_CTX.reset(ctx_token)

    @staticmethod
    def _fail(result: TurnResult, kind: str, exc: BaseException) -> TurnResult:
        result.ok = False
        result.error_kind = kind
        result.error = str(exc) or type(exc).__name__
        result.exception = exc
        result.retryable = bool(getattr(exc, "retryable", False)) and not _tools_ran(result)
        result.retry_after = getattr(exc, "retry_after", None)
        result.status = getattr(exc, "status", None)
        return result

    def ask(
        self,
        prompt,
        think_override=None,
        stream_output=None,
        on_content=None,
        history_prompt=None,
        model_name=None,
        provider_name=None,
        options=None,
        **kwargs,
    ) -> str:
        """CLI uyumlu sarmalayıcı: ask_result'ı çağırır, hata/uyarıları basar, yalnızca metni döndürür (hatada "")."""
        result = self.ask_result(
            prompt,
            think_override=think_override,
            stream_output=stream_output,
            on_content=on_content,
            history_prompt=history_prompt,
            model_name=model_name,
            provider_name=provider_name,
            options=options,
            **kwargs,
        )
        self.print_result_issues(result)
        return result.text

    @staticmethod
    def print_result_issues(result: TurnResult) -> None:
        """CLI: TurnResult'taki hatayı terminale basar (console.print_result_issues)."""
        _print_result_issues(result)


# ── Hub'ın dışa açtığı yüzey (barrel) ──
__all__ = [
    # motor
    "BaseEngine", "CallContext", "CodeRun", "ToolRun", "CODE_POLICIES", "Metrics", "TurnResult", "create_search_engine",
    # oturum kaydı
    "list_sessions",
    # raporlama
    "Reporter", "print_reporter", "null_reporter", "terminal_approver", "terminal_tool_approver", "show_status",
    # araçlar
    "expand_tools", "to_tools",
    # ayarlar
    "Config", "make_config",
    # RAG
    "AssistantEngine", "RagThresholds", "SearchEngine",
    "build_prompt", "is_relevant", "retrieve_and_format_context",
    # komutlar
    "COMMANDS", "execute_slash_command", "looks_like_command", "run_slash_command",
    # sağlayıcı / üretim tipleri
    "Provider", "ProviderError", "ProviderSettings", "Usage", "available_providers", "get_provider",
    "provider_needs_key", "provider_settings", "runs_locally", "GenerationOptions", "OllamaOptions", "ThinkingOptions",
    # fiyat
    "Price", "format_price", "resolve_price",
]
