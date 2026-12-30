"""Oturum (ChatSession): durum, RAG bağlamı, güven, komutlar ve turun kütüphane girişi (process_turn).

Katmanlar: api / aio / cli -> session -> engine.
"""
from __future__ import annotations

import os
import threading
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable

from .i18n import resolve_language, t, use_language
from .prompts import get_prompt
from . import engine as _engine
from . import trace_log, tracing
from .messages import Message, to_message
from .engine import (
    AssistantEngine,
    Config,
    CodeRun,
    RagThresholds,
    Reporter,
    SearchEngine,
    build_prompt,
    execute_slash_command,
    make_config,
    looks_like_command,
    Metrics,
    null_reporter,
    print_reporter,
    show_status,
    retrieve_and_format_context,
    run_slash_command,
    TurnResult,
    clear_status,
    show_only_status,
    terminal_approver,
)
from .context import make_status
from .events import Notice, TurnDone


class LazySearchEngine:
    """RAG motorunu ilk aramada kurar. Belge dosyası yoksa ya da gömü sunucusuna ulaşılamıyorsa
    uygulamayı düşürmez: bir kez uyarır ve RAG'sız (boş sonuçla) devam eder."""

    def __init__(self, factory: Callable[[Reporter], SearchEngine], reporter: Reporter = print_reporter,
                 available: Callable[[], bool] = lambda: True):
        self._factory = factory
        self._available = available
        self._report = reporter
        self._engine: SearchEngine | None = None
        self._failed = False

    @property
    def active(self) -> bool:
        """Arama gerçekten yapılacak mı (belge listesi yoksa "belgeler aranıyor" denmesin)."""
        return self._engine is not None or (not self._failed and self._available())

    def hybrid_search(self, query: str, top_k: int) -> list[dict]:
        if self._engine is None and not self._failed:
            try:
                self._engine = self._factory(self._report)
            except FileNotFoundError as err:
                if self._available():  # liste dosyası var, eksik olan başka bir dosya: sessizce belgesiz cevaplama
                    self._report("warn", t("rag.retry_later", error=err))
                else:  # belge dosyası yok: RAG kullanılmıyor demektir (kütüphane kullanımında olağan), uyarı verme
                    self._failed = True
                    self._report("log", t("rag.off", error=err))
            except (ValueError, ImportError, TypeError) as err:
                # kalıcı sorun (paket yok, yol tanımsız, hatalı parametre): bu oturumda tekrar deneme
                self._failed = True
                self._report("warn", t("rag.disabled", error=err))
            except Exception as err:
                self._report("warn", t("rag.retry_later", error=err))
        if self._engine is None:
            return []
        return self._engine.hybrid_search(query, top_k=top_k)


class _RetrieverAdapter:
    """retrieve(query, k) -> RetrievedChunk listesi sunan nesneleri SearchEngine'e (hybrid_search) çevirir."""

    def __init__(self, retriever: Any):
        self.retriever = retriever

    def hybrid_search(self, query: str, top_k: int) -> list[dict]:
        return [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in self.retriever.retrieve(query, k=top_k)]


def _as_search_engine(knowledge: Any) -> SearchEngine:
    if hasattr(knowledge, "hybrid_search"):
        return knowledge
    if hasattr(knowledge, "retrieve"):
        return _RetrieverAdapter(knowledge)
    raise TypeError(t("rag.bad_knowledge"))


@dataclass
class ChatSession:
    engine: SearchEngine
    assistant: AssistantEngine
    cfg: Config  # oturumun kendi ayarları (assistant.cfg ile aynı nesne); komutlar bunu değiştirir
    previous_model: str | None = None
    previous_provider: str | None = None
    ui_buffer: list[str] = field(default_factory=list, repr=False)  # akışsız modda biriken cevap parçaları
    reporter: Reporter = field(default=print_reporter, repr=False)  # oturumun durum/uyarı çıktıları
    interactive: bool = True  # False: komutlar eksik argümanda input() açmaz (kütüphane oturumu)
    tools: Any = None  # oturumun varsayılan araçları; send(tools=...) o tur için bunun yerine geçer ([] -> araçsız)
    approve: Callable[[Any], bool] | None = field(default=None, repr=False)
    status: bool = False  # tur sürerken terminalde geçici durum yazısı
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8], init=False)  # izleme dosyasındaki oturum kimliği
    _lock: Any = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    _turn_warnings: list[str] | None = field(default=None, init=False, repr=False, compare=False)
    _turn_events: Any = field(default=None, init=False, repr=False, compare=False)
    # asend/astream sırası: event loop başına FIFO asyncio.Lock (bkz. aio.py)
    _async_locks: Any = field(default_factory=weakref.WeakKeyDictionary, init=False, repr=False, compare=False)

    def _report(self, level: str, message: str) -> None:
        """Oturum içi raporlama: reporter'a iletir; tur sürerken uyarıları o turun sonucuna da ekler."""
        if level == "log" and not self.cfg.log:
            return
        if level in ("warn", "error") and self._turn_warnings is not None:
            self._turn_warnings.append(message)
        self.reporter(level, message)
        if self._turn_events is not None:
            self._turn_events(Notice(level, message))

    def drain_ui(self) -> str:
        """Biriken cevabı döndürür ve tamponu boşaltır."""
        collected = "".join(self.ui_buffer)
        self.ui_buffer.clear()
        return collected

    # ── kısayollar: s.send(...) == api.send(s, ...). api bu modülü import ettiği için import çağrı anındadır ──
    def send(self, prompt: Any, **kwargs: Any) -> TurnResult:
        """Tek tur. Argümanlar: zincir.send."""
        from .api import send

        return send(self, prompt, **kwargs)

    def send_stream(self, prompt: Any, **kwargs: Any) -> Any:
        """Olayları geldikçe veren yineleyici. Argümanlar: zincir.send_stream."""
        from .api import send_stream

        return send_stream(self, prompt, **kwargs)

    def send_all(self, items: Any, **kwargs: Any) -> list[TurnResult]:
        """Aynı oturumda sırayla birden çok tur. Argümanlar: zincir.send_all."""
        from .api import send_all

        return send_all(self, items, **kwargs)

    @property
    def thresholds(self) -> RagThresholds:
        """Her turda cfg.rag'dan türetilir."""
        return RagThresholds.from_config(self.cfg.rag)

    @property
    def model(self) -> str:
        return self.cfg.model

    @property
    def provider(self) -> str:
        return self.cfg.provider.name

    @classmethod
    def create(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        system_prompt: str | None = None,
        config: Config | None = None,
        language: str | None = None,
        think: bool | str | None = None,
        stream: bool | None = None,
        record: bool | None = None,
        trusted_input: bool | None = None,
        local_only: bool | None = None,
        reporter: Reporter | None = None,
        interactive: bool = True,
        code_policy: Callable[[str, int], bool] | str | None = None,
        title: str | None = None,
        resume: str | None = None,
        executor: Any = None,
        knowledge: Any = None,
        memory: Any = None,
        tools: Any = None,
        approve: Callable[[Any], bool] | None = None,
        status: bool = False,
    ) -> ChatSession:
        """Yeni, bağımsız oturum. Ayarlar: config'in kopyası (None -> make_config(): varsayılanlar + ortam
        değişkenleri), üstüne bu argümanlar (yalnızca bu oturumda; kaynakları /config'te "session" görünür).

        provider/model: model verilmezse cfg.provider.models'teki varsayılan, ollama'da cihazda yüklü model; yoksa ValueError.
        api_key / base_url: yalnızca bu oturumun sağlayıcısı için.
        think : True/False ya da "low" | "medium" | "high" (açık + derinlik).
        resume: kayıtlı oturumun kimliği (ya da benzersiz başı); geçmişi yüklenir ve kayıt aynı klasöre sürer
                (record verilmediyse kayıt açılır).
        Geçersiz sağlayıcı/eksik anahtar/yüklenemeyen araç dosyası burada ValueError verir (oturum yarım kurulmaz)."""
        tools = _engine.expand_tools(tools)
        reporter = reporter or print_reporter
        cfg = _session_config(config, provider=provider, model=model, api_key=api_key, base_url=base_url,
                              system_prompt=system_prompt, language=language, think=think, stream=stream,
                              record=True if resume and record is None else record, trusted_input=trusted_input,
                              local_only=local_only)
        if not cfg.model:
            found = _engine.default_model(cfg, cfg.provider.name)  # ollama: cihazda yüklü model
            if found:
                cfg.set("provider.model", found)
                reporter("info", t("ollama.model_chosen", model=found))
        if not cfg.model:
            raise ValueError(t("provider.no_default_model", provider=cfg.provider.name) if provider
                             else t("session.no_model", provider=cfg.provider.name))
        if knowledge is not None:
            embedder = getattr(knowledge, "embedder", None)
            if cfg.local_only and getattr(embedder, "local", None) is False:  # her soru gömücüye de gider
                raise ValueError(t("embed.not_local", name=getattr(embedder, "name", type(embedder).__name__)))
            engine = _as_search_engine(knowledge)
        else:  # dosya tabanlı RAG (cfg.rag.doc_file); dosya yoksa sessizce kapalı
            engine = LazySearchEngine(lambda report: _engine.create_search_engine(cfg, report), reporter=reporter,
                                      available=lambda: os.path.exists(cfg.paths.resolve(cfg.rag.doc_file) or ""))
        assistant = _engine.BaseEngine(
            cfg,
            reporter=reporter,
            confirm_code=code_policy,
            session_title=title,
            resume_session=resume,
            approver=terminal_approver if interactive else None,  # kütüphane oturumu input() açmaz
            executor=executor,
            memory=memory,
        )
        session = cls(engine=engine, assistant=assistant, cfg=cfg, reporter=reporter, interactive=interactive,
                      tools=tools, approve=approve, status=status)
        if isinstance(engine, LazySearchEngine):
            engine._report = session._report  # RAG motoru uyarıları da turun sonucuna girsin
        return session

    @classmethod
    def create_default(cls, reporter: Reporter | None = None) -> ChatSession:
        """CLI oturumu: terminale basar, komutlar eksik argümanı sorar, kesilen cevabı işaretler ve terminal
        sohbetinin kod/araç talimatlı sistem prompt'unu kullanır (config'te system_prompt yoksa).
        Kütüphane için create(...) kullanın."""
        cfg = make_config(mark_interrupted=True)
        system_prompt = None if cfg.prompts.system is not None else get_prompt("system_cli", lang=resolve_language(cfg.language))
        return cls.create(reporter=reporter, config=cfg, system_prompt=system_prompt)

    def set_tools(self, tools: Any, approve: Callable[[Any], bool] | None = None) -> list[str]:
        """Terminal sohbeti: oturumun araçlarını kurar, adlarını döndürür. approve yoksa her çağrı terminalde sorulur."""
        tools = _engine.expand_tools(tools)
        names = list(_engine.to_tools(tools))  # hatalı araç sohbet başlamadan görülsün
        self.tools, self.approve = tools, approve or _engine.terminal_tool_approver()
        return names

    def set_model(self, model_name: str) -> None:
        self.assistant.set_model(model_name)  # önce motor: reddederse cfg olduğu gibi kalır
        if model_name != self.cfg.model:
            self.previous_model = self.cfg.model
            self.cfg.set("provider.model", model_name)

    def _default_model_for(self, provider_name: str) -> str:
        return _engine.default_model(self.cfg, provider_name)

    def set_provider(self, provider_name: str, model_name: str | None = None) -> str:
        """Sağlayıcıyı (ve gerekirse modeli) değiştirir, etkin modeli döndürür.

        Motor önce doğrular ve geçişi yapar; başarılıysa oturumun cfg'si güncellenir.
        Hata (ValueError vb.) durumunda cfg olduğu gibi kalır.
        """
        name = (provider_name or "").strip().lower()
        providers = self.assistant.available_providers()
        if name not in providers:
            raise ValueError(
                t("provider.unsupported", provider=name, available=", ".join(providers))
            )
        current = self.cfg.provider.name.lower()
        if name == current and not model_name:
            return self.cfg.model

        model = model_name or self._default_model_for(name)
        if not model:
            raise ValueError(
                t("provider.no_default_model_cli", provider=name)
            )

        self.assistant.set_provider(name, model)

        if name != current:
            self.previous_provider = current
            self.cfg.set("provider.name", name)
        if model != self.cfg.model:
            self.previous_model = self.cfg.model
        self.cfg.set("provider.model", model)
        return model

    def resolve_stream_output(self, call_value: bool | None = None) -> bool:
        """Çağrı argümanı > cfg.stream."""
        if call_value is not None:
            return call_value
        return bool(self.cfg.stream)

    def handle_special_input(self, stripped: str) -> bool:
        """CLI: girdi /clear veya slash komutu ise işler, geri bildirimi basar ve True döndürür."""
        return execute_slash_command(self, stripped)

    def language(self) -> str:
        """Oturumun dili: language ayarı > ZINCIR_LANG > sistem dil ayarı > "en"."""
        return resolve_language(self.cfg.language)

    def run_command(self, stripped: str) -> tuple[bool, str] | None:
        """Komutu basmadan çalıştırır: komut değilse None, değilse (başarılı_mı, geri_bildirim)."""
        with use_language(self.language()):
            return run_slash_command(self, stripped)

    def ask_with_rag_result(
        self,
        user_input: str,
        use_rag: bool = True,
        stream_output: bool | None = None,
        on_content: Callable[[str], None] | None = None,
        **ask_kwargs,
    ) -> TurnResult:
        """RAG bağlamıyla tek tur; TurnResult döndürür, hata basmaz. ask_kwargs assistant.ask_result'a gider
        (think_override, model_name, provider_name, options...).
        user_input: str | Message | parça listesi. RAG sorgusu mesajın metnidir; bağlam metin parçasına eklenir,
        görseller korunur."""
        with use_language(self.language()):
            return self._ask_with_rag_result(user_input, use_rag, stream_output, on_content, **ask_kwargs)

    def _ask_with_rag_result(self, user_input, use_rag, stream_output, on_content, **ask_kwargs) -> TurnResult:
        user_msg = to_message(user_input)
        final_prompt: Message = user_msg
        trusted = ask_kwargs.pop("trusted", None)
        if trusted is None:
            trusted = bool(self.cfg.trusted_input)
        rag_warnings: list[str] = []
        self._turn_warnings = rag_warnings  # oturum tek thread'de kullanılır (process_turn kilidi)
        self._turn_events = ask_kwargs.get("on_event")
        try:
            if use_rag and user_msg.text.strip():
                if getattr(self.engine, "active", True):
                    self._show_retrieving(self.resolve_stream_output(stream_output))
                rag_text, used_context = self._rag_prompt(user_msg.text)
                final_prompt = user_msg.replace_text(rag_text)
                if used_context and not self.cfg.rag.trusted:
                    trusted = False  # getirilen belgeler güvenilmeyen içeriktir (prompt injection riski)
        finally:
            self._turn_warnings = None
            self._turn_events = None

        if ask_kwargs.get("tools") is None:
            ask_kwargs["tools"] = self.tools
        if ask_kwargs.get("approve") is None:
            ask_kwargs["approve"] = self.approve
        # Geçmişe yalnızca ham soru yazılır; her turda getirilen bağlam geçmişi şişirmesin.
        result = self.assistant.ask_result(
            final_prompt,
            stream_output=stream_output,
            on_content=on_content,
            history_prompt=user_msg,
            trusted=trusted,
            **ask_kwargs,
        )
        result.warnings[:0] = [w for w in rag_warnings if w not in result.warnings]
        return result

    def _show_retrieving(self, stream: bool) -> None:
        status = make_status("retrieving")
        if stream:  # motorun terminal çıktısı arama bittikten sonra başlar
            show_status(status.text)
        if self._turn_events is not None:
            self._turn_events(status)

    def _rag_prompt(self, user_input: str) -> tuple[str, bool]:
        """(prompt, bağlam_eklendi_mi); arama başarısızsa uyarı verip ham soruyu döndürür."""
        final_prompt = user_input
        has_context = False
        try:
            with tracing.span("zincir.retrieve", {"zincir.rag.top_k": self.thresholds.top_k}) as retrieve_span:
                has_context, context_text = retrieve_and_format_context(
                    query=user_input,
                    engine=self.engine,
                    thresholds=self.thresholds,
                    report=self._report,
                    debug=self.cfg.debug,
                )
                tracing.set_attributes(retrieve_span, {"zincir.rag.context": has_context,
                                                       "zincir.rag.context_chars": len(context_text)})
            final_prompt = build_prompt(user_input, has_context, context_text)
        except Exception as err:  # gömü sunucusu kapalı vb.: RAG'sız cevapla
            self._report("warn", t("rag.search_failed", error=err))
            has_context = False
        return final_prompt, has_context

    def ask_with_rag(
        self,
        user_input: str,
        use_rag: bool = True,
        stream_output: bool | None = None,
        on_content: Callable[[str], None] | None = None,
        **ask_kwargs,
    ) -> str | None:
        """CLI uyumlu: ask_with_rag_result + hatayı basar, yalnızca metni döndürür (hatada "")."""
        result = self.ask_with_rag_result(
            user_input, use_rag=use_rag, stream_output=stream_output, on_content=on_content, **ask_kwargs
        )
        _engine.BaseEngine.print_result_issues(result)
        return result.text


def _session_config(config: Config | None, *, provider, model, api_key, base_url, system_prompt, language, think,
                    stream, record, trusted_input, local_only=None) -> Config:
    """Oturumun Config kopyası (verilen config nesnesi paylaşılmaz/değiştirilmez) + oturum argümanları."""
    cfg = config.copy() if config is not None else make_config()
    if provider is not None:
        cfg.set("provider.name", str(provider).strip().lower())
        if model is None:
            cfg.set("provider.model", "")  # sağlayıcının varsayılan modeli (provider.models)
    if model is not None:
        cfg.set("provider.model", model)
    name = cfg.provider.name
    if api_key is not None:
        cfg.set("provider.api_keys", {**cfg.provider.api_keys, name: api_key})
    if base_url is not None:
        cfg.set("provider.base_urls", {**cfg.provider.base_urls, name: base_url})
    if system_prompt is not None:
        cfg.set("prompts.system", system_prompt)
    if think is not None:
        if isinstance(think, str):
            cfg.set("thinking.enabled", True)
            cfg.set("thinking.effort", think)
        else:
            cfg.set("thinking.enabled", bool(think))
    for path, value in (("language", language), ("stream", stream), ("record", record),
                        ("trusted_input", trusted_input), ("local_only", local_only)):
        if value is not None:
            cfg.set(path, value)
    return cfg


def saved_sessions(config: Config | None = None) -> list[dict]:
    """Kayıtlı oturumların meta bilgileri (en yeni önce): id, title, created, updated, provider, model, path."""
    cfg = config if config is not None else make_config()
    return _engine.list_sessions(cfg.paths.resolve(cfg.paths.sessions) or "sessions")


def process_turn(
    session: ChatSession,
    text: str,
    *,
    use_rag: bool = True,
    stream_output: bool | None = False,
    on_content: Callable[[str], None] | None = None,
    allow_commands: bool = False,
    on_event: Callable[[Any], None] | None = None,
    wait: bool | float = False,
    **ask_kwargs,
) -> TurnResult:
    """Kütüphane turu: input()/print() yok, satır devamı açılmaz, her zaman TurnResult döner.
    on_event verilirse tur olayları (events.py) iletilir; son olay her zaman TurnDone(result)'tır.
    wait: oturum başka bir thread'de meşgulse False -> hemen RuntimeError, True -> boşalana kadar bekle,
          sayı -> en fazla o kadar saniye bekle (sonra RuntimeError).

    Slash komutu (yalnızca allow_commands=True iken) kind="command" sonucu verir; text = geri bildirim.
    Aynı oturum aynı anda iki thread'den kullanılırsa RuntimeError (bir oturum = bir thread).
    """
    # olayları kendisi alan (send_stream, on_content...) çıktıyı da kendisi basar: araya durum yazısı girmesin
    own_output = stream_output or on_event is not None or on_content is not None or ask_kwargs.get("on_thinking") is not None
    show = session.status and not own_output
    try:
        result = _process_turn(session, text, use_rag, stream_output, on_content, allow_commands,
                               show_only_status if show else on_event, wait, ask_kwargs)
    finally:
        if show:
            clear_status()
    if on_event is not None:
        on_event(TurnDone(result))
    return result


def _acquire(lock, wait) -> bool:
    if wait is True:
        return lock.acquire()
    if wait is not False and isinstance(wait, (int, float)) and wait > 0:
        return lock.acquire(timeout=float(wait))
    return lock.acquire(blocking=False)


def _process_turn(session, text, use_rag, stream_output, on_content, allow_commands, on_event, wait, ask_kwargs) -> TurnResult:
    attributes = {"zincir.provider": session.cfg.provider.name, "zincir.model": session.cfg.model,
                  "zincir.use_rag": bool(use_rag), "zincir.schema": "schema" in ask_kwargs}
    trace, failures = session.cfg.trace, []
    with use_language(session.language()):
        with trace_log.turn(session.cfg.paths.resolve(trace.file), session.trace_id, trace.content, failures.append):
            result = _traced_turn(session, attributes, text, use_rag, stream_output, on_content, allow_commands,
                                  on_event, wait, ask_kwargs)
        for err in failures:
            result.warnings.append(t("trace.write_failed", error=err))
        return result


def _traced_turn(session, attributes, text, use_rag, stream_output, on_content, allow_commands, on_event, wait,
                 ask_kwargs) -> TurnResult:
    with tracing.span("zincir.turn", attributes) as turn_span:
        result = _process_turn_in_language(session, text, use_rag, stream_output, on_content, allow_commands,
                                           on_event, wait, ask_kwargs)
        details = {
            "zincir.turn.kind": result.kind, "zincir.turn.ok": result.ok, "zincir.trusted": result.trusted,
            "zincir.interrupted": result.interrupted, "zincir.cost_usd": result.cost,
            "zincir.code_runs": len(result.code_runs), "zincir.provider": result.provider, "zincir.model": result.model,
        }
        if result.metrics is not None:
            details["gen_ai.usage.input_tokens"] = result.metrics.prompt_tokens
            details["gen_ai.usage.output_tokens"] = result.metrics.generation_tokens
        tracing.set_attributes(turn_span, details)
        if result.error_kind:
            tracing.mark_error(turn_span, result.error_kind, result.error or "")
        return result


def _process_turn_in_language(session, text, use_rag, stream_output, on_content, allow_commands, on_event, wait,
                              ask_kwargs) -> TurnResult:
    provider = session.cfg.provider.name
    is_text = isinstance(text, str) or text is None
    stripped = (text or "").strip() if is_text else ""
    try:
        empty = not stripped if is_text else to_message(text).is_empty()
    except (TypeError, ValueError) as err:
        return TurnResult(error=str(err), error_kind="input", provider=provider, model=session.cfg.model)
    if empty:
        return TurnResult(error=t("turn.empty_request"), error_kind="input", provider=provider, model=session.cfg.model)

    if not _acquire(session._lock, wait):
        raise RuntimeError(
            t("session.busy")
        )
    try:
        if is_text and allow_commands and looks_like_command(stripped):
            ok, feedback = session.run_command(stripped)
            return TurnResult(
                text=feedback,
                ok=ok,
                kind="command",
                error=None if ok else feedback,
                error_kind=None if ok else "command",
                provider=session.cfg.provider.name,  # komut sağlayıcıyı değiştirmiş olabilir
                model=session.cfg.model,
            )
        return session.ask_with_rag_result(
            text, use_rag=use_rag, stream_output=stream_output, on_content=on_content, on_event=on_event, **ask_kwargs
        )
    finally:
        session._lock.release()
