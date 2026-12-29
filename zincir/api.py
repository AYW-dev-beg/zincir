"""Senkron kütüphane yüzeyi: input()/print() yok, her çağrı TurnResult döndürür (send_stream: olay akışı).

Katmanlar: api -> (cli, session) -> engine.

    from zincir import new_session, send, send_all

    s = new_session("openai", "gpt-5-mini")     # bağımsız, sessiz oturum (kod çalıştırma kapalı)
    r = send(s, "RAG nedir?")
    if r.ok: print(r.text, r.cost)
    else:    print(r.error_kind, r.error)

    results = send_all(s, ["soru 1", "soru 2"], on_error=("retry", 2))

Kurallar:
- Oturumlar birbirinden bağımsızdır (hafıza, model/sağlayıcı, ayarlar). Gizli ortak oturum yoktur.
- Bir oturum = bir thread. Aynı oturum aynı anda iki thread'den kullanılırsa RuntimeError.
- Terminal sohbeti (input/print) için: chat() ya da cli.run_chat_loop().
"""
from __future__ import annotations

import contextvars
import inspect
import queue
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Union

from .i18n import t
from .events import Event
from .cli import run_chat_loop
from .messages import Message
from .settings import Config
from .session import ChatSession, Metrics, TurnResult, null_reporter, process_turn, saved_sessions

# on_error: "skip" | "stop" | "retry" | ("retry", n) | ("retry", n, "skip"/"stop") | callable(result, deneme) -> eylem
OnError = Union[str, tuple, Callable[[TurnResult, int], str]]
ACTIONS = ("retry", "skip", "stop")
DEFAULT_RETRIES = 2
MAX_ATTEMPTS = 10  # callable politika sonsuz döngüye sokamasın
MAX_RETRY_DELAY = 30.0


def new_session(
    provider: str | None = None,
    model: str | None = None,
    *,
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
    reporter: Callable[[str, str], None] | None = None,
    code_policy: Callable[[str, int], bool] | str = "never",
    executor: Any = None,
    knowledge: Any = None,
    memory: Any = None,
    tools: Any = None,
    approve: Callable[[Any], bool] | None = None,
    status: bool = False,
    title: str | None = None,
) -> ChatSession:
    """Yeni bağımsız oturum.

        s = new_session("openai", "gpt-5-mini", api_key="sk-...")
        s = new_session()   # ZINCIR_PROVIDER / ZINCIR_MODEL / <SAĞLAYICI>_API_KEY ortam değişkenlerinden
        s = new_session(config=make_config(rag={"k": 5}, code={"timeout": 3}))

    provider / model : verilmezse config (ortam değişkenleri) > varsayılan (ollama). provider verilip model
                       verilmezse cfg.provider.models'teki varsayılan model; o da yoksa ollama'da cihazda yüklü, en son
                       indirilen model (s.model), diğerlerinde ValueError.
    api_key / base_url: yalnızca bu oturumun sağlayıcısı için. Verilmezse <SAĞLAYICI>_API_KEY / _BASE_URL.
    system_prompt    : varsayılan sistem prompt'u yerine (cfg.prompts.system).
    config           : zincir.settings.Config (make_config(...) ile); oturum kendi kopyasını kullanır. Buradaki
                       argümanlarla verilmeyen her ayar (RAG eşikleri, kod çalıştırma, üretim...) config'ten gelir.
    language         : "tr" | "en" (verilmezse ZINCIR_LANG > sistem dil ayarı > "en").
    think            : True/False ya da "low" | "medium" | "high".
    stream           : cevabı terminale akıt (send() bunu çağrı başına False yapar; çoğunlukla CLI içindir).
    record           : True/False -> oturumu diske kaydet/kaydetme; None -> cfg.record.
    trusted_input    : kullanıcı girdisi güvenilir mi (web uygulamasında False; bkz. SECURITY.md).
    local_only       : True -> model çağrıları yalnızca bu cihaza gider: bulut sağlayıcısı, uzak adres ve Ollama'nın bulut modelleri
                       reddedilir (burada ValueError, turda error_kind="config"). Araçlarınızı kapsamaz; bkz. SECURITY.md.
    reporter         : None -> sessiz (uyarılar yine TurnResult.warnings'te). Canlı görmek için zincir.console.print_reporter.
    code_policy      : "never" (varsayılan) | "always" | callable(kod, deneme) -> bool. ("ask" terminal ister.)
    executor         : model kodunu çalıştıran çalıştırıcı (zincir.executors.LocalExecutor / DockerExecutor);
                       None -> cfg.code.executor. Güvenlik notları için SECURITY.md.
    knowledge        : RAG için bilgi bankası (zincir.knowledge.KnowledgeBase ya da retrieve/hybrid_search sunan
                       nesne). Verilmezse dosya tabanlı RAG (data/load_files_to_rag.txt varsa).
    memory           : kendi hafızanız (interfaces.Memory'ye uyan nesne ya da onu kuran sınıf); None -> ChatMemory.
                       Bir hafıza nesnesi tek oturum içindir.
    tools            : modelin çağırabileceği araçlar: hazır araç adı (tools.py), araç dosyası (@tool ile işaretli
                       işlevleri alınır) ve/veya işlev, ör. ["current_time", "araclar.py", hava]. send(tools=[...]) ile tur bazında da
                       verilebilir. Onaysız çalışırlar; güvenilmeyen turda ise yalnızca approve verildiyse.
    approve          : callable(çağrı) -> bool; her araç çağrısından önce sorulur (çağrı.name, çağrı.arguments).
    status           : True -> send sürerken terminalde ne yapıldığı görünür ("[Model bekleniyor...]") ve iş bitince silinir.
                       Dosyaya yönlendirilen çıktıya yazılmaz; send_stream, on_event ve on_content kullanılırken gösterilmez.
    title            : oturum başlığı (kayıt klasörü adında da kullanılır); verilmezse ilk sorudan türetilir.
    """
    return ChatSession.create(
        provider=provider, model=model, api_key=api_key, base_url=base_url, system_prompt=system_prompt,
        config=config, language=language, think=think, stream=stream, record=record, trusted_input=trusted_input,
        local_only=local_only,
        reporter=reporter or null_reporter, interactive=False, code_policy=code_policy, executor=executor,
        knowledge=knowledge, memory=memory, tools=tools, approve=approve, status=status, title=title,
    )


def open_session(
    session_id: str,
    provider: str | None = None,
    model: str | None = None,
    *,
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
    reporter: Callable[[str, str], None] | None = None,
    code_policy: Callable[[str, int], bool] | str = "never",
    executor: Any = None,
    knowledge: Any = None,
    memory: Any = None,
    tools: Any = None,
    approve: Callable[[Any], bool] | None = None,
    status: bool = False,
) -> ChatSession:
    """Kayıtlı oturumu kaldığı yerden açar (kimlik ya da kimliğin benzersiz başı). Kayıt aynı klasöre sürer.
    Bulunamazsa FileNotFoundError, birden çok eşleşirse ValueError. Argümanlar new_session ile aynı."""
    return ChatSession.create(
        provider=provider, model=model, api_key=api_key, base_url=base_url, system_prompt=system_prompt,
        config=config, language=language, think=think, stream=stream, record=record, trusted_input=trusted_input,
        local_only=local_only,
        reporter=reporter or null_reporter, interactive=False, code_policy=code_policy, executor=executor,
        knowledge=knowledge, memory=memory, tools=tools, approve=approve, status=status, resume=session_id,
    )


def list_sessions(config: Config | None = None) -> list[dict]:
    """Kayıtlı oturumlar, en yeni önce: id, title, created, updated, provider, model, last_seq, path."""
    return saved_sessions(config)


def send(
    session: ChatSession,
    prompt: Any,
    *,
    use_rag: bool = True,
    stream_output: bool = False,
    on_content: Callable[[str], None] | None = None,
    on_thinking: Callable[[str], None] | None = None,
    on_event: Callable[[Event], None] | None = None,
    cancel: threading.Event | None = None,
    allow_commands: bool = False,
    wait: bool | float = False,
    trusted: bool | None = None,
    **ask_kwargs: Any,
) -> TurnResult:
    """Tek adımlık senkron çağrı. Terminale basmaz; hata durumunda da TurnResult döner (r.ok, r.error_kind).

    prompt        : str | Message | parça listesi, ör. [TextPart("Bu ne?"), ImagePart.from_path("a.png")]
    on_content    : cevap parçaları geldikçe çağrılır (canlı arayüz için); r.text yine tam metni içerir.
    on_thinking   : düşünme parçaları geldikçe çağrılır (sağlayıcı veriyorsa).
    on_event      : tüm tur olayları (zincir.events): Status, TextDelta, ThinkingDelta, StreamEnd, Notice, CodeProposed,
                    CodeResult ve en son TurnDone. Olay akışını yineleyici olarak almak için send_stream.
    cancel        : threading.Event; başka bir thread set edince akış durur (gelen kısım korunur).
    stream_output : True -> cevabı terminale de bas (yalnızca açıkça istenirse; varsayılan sessiz).
    allow_commands: True -> "/model x" gibi girdiler komut olarak işlenir (r.kind == "command"). Varsayılan kapalı:
                    iş akışında model çıktısı ya da kullanıcı metni girdi olabilir, "/clear" geçmişi silmesin.
    wait          : oturum başka thread'de meşgulse False -> RuntimeError (varsayılan), True -> bekle, sayı -> zaman aşımı (sn).
    trusted       : bu girdi güvenilir mi (None -> oturumun trusted_input ayarı, varsayılan True). Web'den gelen
                    kullanıcı mesajı/dosyası için False verin; RAG bağlamı kendiliğinden güvenilmez sayılır.
                    cfg.code.executor="auto" iken güvenilmeyen turların kodu yalnızca Docker'da çalışır.
    tools/approve : bu turun araçları ve onay işlevi (verilmezse oturumunkiler; tools=[] -> araçsız).
    ask_kwargs    : think_override, model_name, provider_name, options (yalnızca bu tur için) ve
                    schema=dataclass|pydantic modeli|JSON şeması|tip -> r.data, schema_retries=2.
    """
    return process_turn(
        session,
        prompt,
        use_rag=use_rag,
        stream_output=stream_output,
        on_content=on_content,
        on_thinking=on_thinking,
        on_event=on_event,
        cancel=cancel,
        allow_commands=allow_commands,
        wait=wait,
        trusted=trusted,
        **ask_kwargs,
    )


_END = object()


class TurnStream:
    """send_stream'in döndürdüğü olay yineleyicisi. Tur arka planda bir thread'de çalışır.

        stream = send_stream(s, "Uzun bir hikâye anlat")
        for ev in stream:
            if isinstance(ev, TextDelta):
                print(ev.text, end="")
            if kullanici_durdurdu:
                stream.cancel()        # gelen kısım korunur; döngü TurnDone ile biter
        print(stream.result.ok)

    Döngüden erken çıkılırsa (break / close / with bloğunun sonu) tur iptal edilir ve thread beklenir.
    Oturum kilidi (bir oturum = bir thread) tur süresince tutulur.
    """

    def __init__(self, session: ChatSession, prompt: Any, send_kwargs: dict):
        if "cancel" in send_kwargs or "on_event" in send_kwargs:
            raise TypeError(t("api.stream_args"))
        self._cancel = threading.Event()
        self._queue: queue.Queue = queue.Queue()
        self._error: BaseException | None = None
        self.result: TurnResult | None = None
        context = contextvars.copy_context()  # izleme (OTel) ve dil bağlamı iş parçacığına taşınsın
        self._thread = threading.Thread(
            target=context.run, args=(self._run, session, prompt, send_kwargs), name="zincir-turn", daemon=True
        )
        self._done = False
        self._thread.start()

    def _run(self, session, prompt, send_kwargs) -> None:
        try:
            self.result = send(session, prompt, on_event=self._queue.put, cancel=self._cancel, **send_kwargs)
        except BaseException as err:  # ör. oturum başka thread'de kullanılıyor (RuntimeError)
            self._error = err
        finally:
            self._queue.put(_END)

    def __iter__(self) -> Iterator[Event]:
        return self

    def __next__(self) -> Event:
        if self._done:
            raise StopIteration
        item = self._queue.get()
        if item is _END:
            self._done = True
            self._thread.join()
            if self._error is not None:
                raise self._error
            raise StopIteration
        return item

    def cancel(self) -> None:
        """Turu durdurur (başka bir thread'den de çağrılabilir). Kalan olaylar yine okunabilir; son olay TurnDone."""
        self._cancel.set()

    def close(self) -> None:
        """İptal eder, kalan olayları atar ve thread'i bekler."""
        self._cancel.set()
        while not self._done:
            try:
                next(self)
            except StopIteration:
                break
            except BaseException:
                break

    def __enter__(self) -> TurnStream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_done", True):
            self._cancel.set()


def send_stream(session: ChatSession, prompt: Any, **send_kwargs: Any) -> TurnStream:
    """send ile aynı tur, olaylar geldikçe yineleyici olarak (zincir.events). Son olay TurnDone(result).
    send_kwargs: send() argümanları (use_rag, think_override, options...; cancel/on_event hariç)."""
    return TurnStream(session, prompt, send_kwargs)


def as_items(items: Any) -> Any:
    """Tek metin ya da Message tek soru sayılır (metin harf harf gezilmesin); diğerleri olduğu gibi."""
    return [items] if isinstance(items, (str, Message)) else items


def _decide(on_error: OnError, result: TurnResult, attempt: int) -> str:
    """Başarısız tur için eylem: "retry" | "skip" | "stop". attempt = şimdiye kadarki deneme sayısı."""
    if callable(on_error):
        action = on_error(result, attempt)
    else:
        policy = ("retry", DEFAULT_RETRIES) if on_error == "retry" else on_error
        if isinstance(policy, tuple) and policy and policy[0] == "retry":
            retries = int(policy[1]) if len(policy) > 1 else DEFAULT_RETRIES
            fallback = policy[2] if len(policy) > 2 else "skip"
            action = "retry" if result.retryable and attempt <= retries else fallback
        else:
            action = policy
    if action not in ACTIONS:
        raise ValueError(t("api.bad_action", action=repr(action), expected=", ".join(ACTIONS)))
    return action


def _retry_delay(result: TurnResult, attempt: int, base: float) -> float:
    if result.retry_after is not None:
        return min(result.retry_after, MAX_RETRY_DELAY * 4)  # sunucu önerisine uy (makul bir üst sınırla)
    return min(base * (2 ** (attempt - 1)), MAX_RETRY_DELAY)


def _send_with_policy(session, prompt, on_error, retry_delay, sleep, send_kwargs) -> tuple[TurnResult, str]:
    attempt = 1
    failed: TurnResult | None = None
    while True:
        result = send(session, prompt, **send_kwargs)
        result.attempts = attempt
        if failed is not None:
            result.add_failed_attempt(failed)  # r.cost tüm denemeleri kapsar
        if result.ok:
            return result, "continue"
        action = _decide(on_error, result, attempt)
        if action != "retry" or attempt >= MAX_ATTEMPTS:
            return result, ("stop" if action == "stop" else "continue")
        sleep(_retry_delay(result, attempt, retry_delay))
        failed = result
        attempt += 1


def send_all_iter(
    session: ChatSession,
    items: Iterable[str] | Callable[[TurnResult | None], str | None],
    *,
    max_turns: int | None = None,
    stop_fn: Callable[[TurnResult, int], bool] | None = None,
    on_turn: Callable[[int, str, TurnResult], None] | None = None,
    on_error: OnError = "skip",
    retry_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    **send_kwargs: Any,
) -> Iterator[TurnResult]:
    """Döngü odaklı çoklu adım; her turun sonucunu sırayla üretir (TEMBEL: tüketilmeden hiçbir şey çalışmaz).

    items    : tek soru / soru listesi / kuyruk / generator, ya da callable(önceki_sonuç) -> sonraki soru (None = bitir).
    max_turns: en fazla bu kadar tur.
    stop_fn  : stop_fn(sonuç, sıra) True dönerse o turdan sonra durur.
    on_turn  : on_turn(sıra, soru, sonuç) her turdan sonra (sonuç üretilmeden önce) çağrılır.
    on_error : başarısız turda ne yapılacağı:
               "skip"  sonucu ver, devam et (varsayılan)     "stop"  sonucu ver, dur
               "retry" / ("retry", n[, "skip"|"stop"])       yalnızca r.retryable ise n kez yeniden dene
               callable(sonuç, deneme) -> "retry"|"skip"|"stop"   (karar tamamen sizde)
               Bekleme: r.retry_after varsa o, yoksa retry_delay * 2^(deneme-1) (en fazla 30 sn).
               Başarısız/boş turlar hafızaya yazılmadığından yeniden deneme geçmişi bozmaz.
    send_kwargs: send()'e gider (use_rag, stream_output, on_content, allow_commands, think_override, options...).
    """
    if max_turns is not None and max_turns < 0:
        raise ValueError(t("api.max_turns"))
    items = as_items(items)
    source = None if callable(items) else iter(items)
    previous: TurnResult | None = None
    index = 0
    while max_turns is None or index < max_turns:
        if source is None:
            prompt = items(previous)
            if prompt is None:
                return
        else:
            try:
                prompt = next(source)
            except StopIteration:
                return
        result, flow = _send_with_policy(session, prompt, on_error, retry_delay, sleep, send_kwargs)
        previous = result
        if on_turn is not None:
            on_turn(index, prompt, result)
        yield result
        if flow == "stop" or (stop_fn is not None and stop_fn(result, index)):
            return
        index += 1


def send_all(session: ChatSession, items, **kwargs: Any) -> list[TurnResult]:
    """send_all_iter'in hemen çalışan hâli: tüm sonuçları liste olarak döndürür. Argümanlar için send_all_iter.

    Ctrl+C (KeyboardInterrupt) yutulmaz; o ana kadarki sonuçlar istisnanın `results` özelliğindedir.
    """
    results: list[TurnResult] = []
    try:
        for result in send_all_iter(session, items, **kwargs):
            results.append(result)
    except KeyboardInterrupt as interrupt:
        interrupt.results = results
        raise
    return results


_SESSION_ARGS = frozenset(inspect.signature(new_session).parameters)


def split_batch_args(provider, model, session_factory, kwargs: dict) -> tuple[Callable[[], ChatSession], dict]:
    """batch/abatch argümanlarını ayırır: (oturum kuran işlev, send argümanları)."""
    session_args = {k: v for k, v in kwargs.items() if k in _SESSION_ARGS}
    send_args = {k: v for k, v in kwargs.items() if k not in _SESSION_ARGS}
    if provider is not None:
        session_args["provider"] = provider
    if model is not None:
        session_args["model"] = model
    if hasattr(session_args.get("memory"), "add") and not isinstance(session_args["memory"], type):
        raise TypeError(t("api.batch_memory"))  # tek nesne paralel oturumlarca paylaşılırdı
    if session_factory is None:
        return (lambda: new_session(**session_args)), send_args
    if session_args:
        raise TypeError(t("api.batch_factory_args", names=", ".join(sorted(session_args))))
    return session_factory, send_args


def batch(
    prompts: Iterable[Any],
    provider: str | None = None,
    model: str | None = None,
    *,
    session_factory: Callable[[], ChatSession] | None = None,
    concurrency: int = 4,
    on_error: OnError = "skip",
    retry_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> list[TurnResult]:
    """Bağımsız istekleri paralel çalıştırır; sonuçlar istek sırasıyla döner.

        results = batch(["özetle: ...", "çevir: ..."], "openai", "gpt-5-mini", concurrency=8)

    Her istek KENDİ oturumunda çalışır (geçmiş paylaşılmaz; sıralı ve ortak geçmişli olan send_all'dur).
    kwargs         : new_session argümanları (system_prompt, config, think, knowledge...) oturumlara, geri kalanı
                     send'e (schema, use_rag, options...) gider.
    session_factory: oturumu kendiniz kurmak isterseniz callable() -> ChatSession; o zaman provider/model gibi
                     oturum argümanları verilemez.
    concurrency: aynı anda en fazla kaç istek (iş parçacığı) çalışır.
    on_error/retry_delay: send_all ile aynı politika (her istek için ayrı uygulanır).
    Oturum kurulamazsa (eksik anahtar vb.) o isteğin sonucu error_kind="config" olur.
    """
    from concurrent.futures import ThreadPoolExecutor

    items = list(as_items(prompts))
    if concurrency < 1:
        raise ValueError(t("api.concurrency"))
    make_session, send_kwargs = split_batch_args(provider, model, session_factory, kwargs)

    def run(prompt: Any) -> TurnResult:
        try:
            session = make_session()
        except Exception as err:
            return _config_failure(err)
        result, _flow = _send_with_policy(session, prompt, on_error, retry_delay, sleep, send_kwargs)
        return result

    context = contextvars.copy_context()

    def run_in_context(prompt: Any) -> TurnResult:
        return context.copy().run(run, prompt)

    with ThreadPoolExecutor(max_workers=min(concurrency, max(len(items), 1)), thread_name_prefix="zincir-batch") as pool:
        return list(pool.map(run_in_context, items))


def _config_failure(err: BaseException) -> TurnResult:
    return TurnResult(ok=False, error=str(err) or type(err).__name__, error_kind="config", exception=err)


# ── Terminal kısayolları (input/print burada, kütüphane fonksiyonlarında değil) ──
def chat(tools: Any = None, approve: Callable[[Any], bool] | None = None) -> str | None:
    """Terminalde sürekli sohbet (cli.run_chat_loop).

        chat(tools=["current_time", "araclar.py", hava])

    approve: verilmezse her araç çağrısı terminalde sorulur. Sormadan çalışsın: approve=lambda cagri: True."""
    return run_chat_loop(stream_output=True, tools=tools, approve=approve)


def prompt() -> str | None:
    """Terminalden tek soru sorar, cevabı akışla basar."""
    return run_chat_loop(single_prompt=input(t("cli.ask")).strip(), stream_output=True)


__all__ = [
    "new_session", "open_session", "list_sessions", "send", "send_stream", "TurnStream", "send_all", "send_all_iter", "batch",
    "chat", "prompt",
    "TurnResult", "Metrics", "ChatSession",
]
