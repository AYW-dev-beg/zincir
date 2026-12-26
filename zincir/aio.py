"""Async yüzey: asend, astream, asend_all, abatch.

Katmanlar: aio -> api -> session -> engine.

    from zincir import new_session, asend, astream, abatch

    s = new_session("openai", "gpt-5-mini")
    r = await asend(s, "Merhaba")

    async for ev in astream(s, "Uzun bir hikâye"):
        ...

    results = await abatch(prompts, "openai", "gpt-5-mini", concurrency=8)

Nasıl çalışır (dürüst model):
- Tur motoru senkrondur; her tur bir iş parçacığında (executor) çalışır ve event loop'u BLOKLAMAZ.
  Sağlayıcı çağrıları ağ beklemesi olduğundan (GIL bırakılır) eşzamanlılık gerçektir; sınır, executor'un
  iş parçacığı sayısıdır. Varsayılan executor küçük olabilir (min(32, CPU+4)); çok sayıda eşzamanlı tur
  için executor=ThreadPoolExecutor(max_workers=N) verin ya da abatch(concurrency=N) kullanın.
- Aynı oturuma gelen asend/astream çağrıları HATA VERMEZ, çağrı sırasıyla (FIFO) sıraya girer. Senkron send
  ile aynı anda kullanılırsa da bekler (wait=True).
- Görev iptal edilirse (task.cancel(), istemci bağlantıyı kopardı vb.) sağlayıcı akışı durdurulur, iş
  parçacığının bitmesi beklenir ve CancelledError yeniden fırlatılır; oturum kilidi her durumda bırakılır.
"""
from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Any, Awaitable, Callable, Iterable, Union

from .i18n import t
from .api import (
    MAX_ATTEMPTS,
    ChatSession,
    OnError,
    TurnResult,
    _config_failure,
    _decide,
    _retry_delay,
    as_items,
    send,
    split_batch_args,
)
from .events import Event

AsyncSleep = Callable[[float], Awaitable[Any]]
_END = object()


def _session_lock(session: ChatSession) -> asyncio.Lock:
    """Oturumun bu event loop'taki FIFO kilidi."""
    loop = asyncio.get_running_loop()
    locks = session._async_locks
    lock = locks.get(loop)
    if lock is None:
        lock = locks[loop] = asyncio.Lock()
    return lock


def _check_kwargs(send_kwargs: dict) -> None:
    for name in ("cancel", "wait"):
        if name in send_kwargs:
            raise TypeError(t("api.async_arg", name=name))


def _in_context(func: Callable[[], Any]) -> Callable[[], Any]:
    """İş parçacığına geçerken izleme (OTel) ve dil bağlamını (contextvars) taşı."""
    context = contextvars.copy_context()
    return lambda: context.run(func)


async def _run_in_thread(func: Callable[[], TurnResult], cancel: threading.Event, executor: Executor | None) -> TurnResult:
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(executor, _in_context(func))
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        cancel.set()  # akışı durdur
        try:
            await asyncio.shield(future)  # iş parçacığı bitsin (kilit bırakılsın)
        except BaseException:
            pass
        raise


async def asend(session: ChatSession, prompt: Any, *, executor: Executor | None = None, **send_kwargs: Any) -> TurnResult:
    """send'in async karşılığı. send_kwargs: send() argümanları (use_rag, on_content, on_event, think_override...).

    on_content/on_event geri çağırmaları İŞ PARÇACIĞINDA çağrılır; loop'a olay taşımak için astream kullanın.
    """
    _check_kwargs(send_kwargs)
    cancel = threading.Event()
    async with _session_lock(session):
        return await _run_in_thread(
            lambda: send(session, prompt, cancel=cancel, wait=True, **send_kwargs), cancel, executor
        )


class AsyncTurnStream:
    """astream'in döndürdüğü async olay yineleyicisi (TurnStream'in async karşılığı).

        async with astream(s, "Uzun bir hikâye") as stream:
            async for ev in stream:
                if isinstance(ev, TextDelta):
                    await ws.send(ev.text)
                if kullanici_durdurdu:
                    stream.cancel()          # gelen kısım korunur; döngü TurnDone ile biter
        stream.result

    Tur ilk yinelemede başlar. Oturum kilidi tur bitince (iş parçacığı sonlanınca) kendiliğinden bırakılır;
    yineleyici yarıda bırakılsa bile kilit sızmaz. Erken çıkışta turu hemen durdurmak için `async with` ya da
    `await stream.aclose()` kullanın.
    """

    def __init__(self, session: ChatSession, prompt: Any, executor: Executor | None, send_kwargs: dict):
        _check_kwargs(send_kwargs)
        if "on_event" in send_kwargs:
            raise TypeError(t("api.astream_args"))
        self._session, self._prompt = session, prompt
        self._executor, self._send_kwargs = executor, send_kwargs
        self._cancel = threading.Event()
        self._queue: asyncio.Queue | None = None
        self._future: asyncio.Future | None = None
        self._done = False
        self.result: TurnResult | None = None

    async def _start(self) -> None:
        loop = asyncio.get_running_loop()
        self._queue = queue = asyncio.Queue()
        lock = _session_lock(self._session)
        await lock.acquire()

        def push(item: Any) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # loop kapandı
                self._cancel.set()

        def work() -> TurnResult:
            try:
                return send(self._session, self._prompt, cancel=self._cancel, wait=True, on_event=push,
                            **self._send_kwargs)
            except BaseException as err:
                push(err)
                raise
            finally:
                push(_END)

        try:
            self._future = loop.run_in_executor(self._executor, _in_context(work))
        except BaseException:
            lock.release()
            raise
        self._future.add_done_callback(lambda _f: lock.release())

    def __aiter__(self) -> AsyncTurnStream:
        return self

    async def __anext__(self) -> Event:
        if self._done:
            raise StopAsyncIteration
        if self._future is None:
            await self._start()
        try:
            item = await self._queue.get()
        except asyncio.CancelledError:
            self._cancel.set()
            raise
        if item is _END:
            self._done = True
            try:
                self.result = await asyncio.shield(self._future)
            except Exception:
                pass
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            self._done = True
            raise item
        return item

    def cancel(self) -> None:
        """Turu durdurur; kalan olaylar yine okunabilir, son olay TurnDone."""
        self._cancel.set()

    async def aclose(self) -> None:
        """İptal eder, kalan olayları atar ve turun bitmesini bekler."""
        self._cancel.set()
        if self._future is None:
            self._done = True
            return
        while not self._done:
            try:
                await self.__anext__()
            except StopAsyncIteration:
                break
            except Exception:
                break

    async def __aenter__(self) -> AsyncTurnStream:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    def __del__(self) -> None:
        if not getattr(self, "_done", True):
            self._cancel.set()


def astream(session: ChatSession, prompt: Any, *, executor: Executor | None = None, **send_kwargs: Any) -> AsyncTurnStream:
    """Tur olaylarını async yineleyici olarak verir (zincir.events); son olay TurnDone(result). Bkz. AsyncTurnStream."""
    return AsyncTurnStream(session, prompt, executor, send_kwargs)


async def _asend_with_policy(session, prompt, on_error, retry_delay, sleep: AsyncSleep, executor, send_kwargs):
    attempt = 1
    failed: TurnResult | None = None
    while True:
        result = await asend(session, prompt, executor=executor, **send_kwargs)
        result.attempts = attempt
        if failed is not None:
            result.add_failed_attempt(failed)  # r.cost tüm denemeleri kapsar
        if result.ok:
            return result, "continue"
        action = _decide(on_error, result, attempt)
        if action != "retry" or attempt >= MAX_ATTEMPTS:
            return result, ("stop" if action == "stop" else "continue")
        await sleep(_retry_delay(result, attempt, retry_delay))
        failed = result
        attempt += 1


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def asend_all(
    session: ChatSession,
    items: Union[Iterable[Any], Callable[[TurnResult | None], Any]],
    *,
    max_turns: int | None = None,
    stop_fn: Callable[[TurnResult, int], bool] | None = None,
    on_turn: Callable[[int, Any, TurnResult], Any] | None = None,
    on_error: OnError = "skip",
    retry_delay: float = 1.0,
    sleep: AsyncSleep = asyncio.sleep,
    executor: Executor | None = None,
    **send_kwargs: Any,
) -> list[TurnResult]:
    """send_all'in async karşılığı (aynı oturumda sıralı çok adım). items callable ise async de olabilir;
    on_turn da async olabilir. Diğer argümanlar için api.send_all_iter."""
    if max_turns is not None and max_turns < 0:
        raise ValueError(t("api.max_turns"))
    items = as_items(items)
    source = None if callable(items) else iter(items)
    previous: TurnResult | None = None
    results: list[TurnResult] = []
    index = 0
    while max_turns is None or index < max_turns:
        if source is None:
            prompt = await _maybe_await(items(previous))
            if prompt is None:
                break
        else:
            try:
                prompt = next(source)
            except StopIteration:
                break
        result, flow = await _asend_with_policy(session, prompt, on_error, retry_delay, sleep, executor, send_kwargs)
        previous = result
        results.append(result)
        if on_turn is not None:
            await _maybe_await(on_turn(index, prompt, result))
        if flow == "stop" or (stop_fn is not None and stop_fn(result, index)):
            break
        index += 1
    return results


async def abatch(
    prompts: Iterable[Any],
    provider: str | None = None,
    model: str | None = None,
    *,
    session_factory: Callable[[], ChatSession] | None = None,
    concurrency: int = 4,
    on_error: OnError = "skip",
    retry_delay: float = 1.0,
    sleep: AsyncSleep = asyncio.sleep,
    **kwargs: Any,
) -> list[TurnResult]:
    """batch'in async karşılığı (argümanlar aynı). Bağımsız istekleri en fazla `concurrency` kadar eşzamanlı çalıştırır; sonuçlar istek sırasıyla döner.

    Her istek kendi oturumunda çalışır. Kendi iş parçacığı havuzunu kurar
    (boyutu = concurrency), böylece varsayılan executor sınırına takılmaz. Görev iptal edilirse sürmekte olan
    turlar durdurulur.
    """
    if concurrency < 1:
        raise ValueError(t("api.concurrency"))
    make_session, send_kwargs = split_batch_args(provider, model, session_factory, kwargs)
    items = list(as_items(prompts))
    if not items:
        return []
    semaphore = asyncio.Semaphore(concurrency)
    loop = asyncio.get_running_loop()

    with ThreadPoolExecutor(max_workers=min(concurrency, len(items)), thread_name_prefix="zincir-abatch") as pool:

        async def one(prompt: Any) -> TurnResult:
            async with semaphore:
                try:
                    session = await loop.run_in_executor(pool, _in_context(make_session))
                except Exception as err:
                    return _config_failure(err)
                result, _flow = await _asend_with_policy(
                    session, prompt, on_error, retry_delay, sleep, pool, send_kwargs
                )
                return result

        return list(await asyncio.gather(*(one(p) for p in items)))


__all__ = ["asend", "astream", "AsyncTurnStream", "asend_all", "abatch"]
