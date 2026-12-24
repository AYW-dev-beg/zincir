"""Oturum kaydı: hafıza olaylarını (mesaj, özet, temizleme) oturum klasörüne yazar, kayıtlı oturumu açar.

Ayarlar: cfg.record (aç/kapa), cfg.paths (sessions, title_in_session_dir), cfg.memory.max_messages (açılışta bağlam).
Klasör biçimi: session_store.py (yalnızca bu modül kullanır). Kayıt ilk olayda oluşturulur; kayıt sonradan
açıldıysa o ana kadarki geçmiş de yazılır.
"""
from __future__ import annotations

from typing import Callable

from .i18n import t
from .interfaces import Memory
from .messages import Message, now_str
from .session_store import SessionStore, list_sessions
from .settings import Config


class EventingMemory:
    """on_event'i olmayan hafızayı sarar: ekleme ve temizleme çağrılarını kayıt olayına çevirir, gerisini (okuma ve
    atama dahil) asıl nesneye iletir. Böylece basit bir hafıza da oturum kaydıyla çalışır."""

    def __init__(self, memory, on_event: Callable[[dict], None]):
        object.__setattr__(self, "_memory", memory)
        object.__setattr__(self, "_on_event", on_event)
        object.__setattr__(self, "tainted", False)  # güvenilmeyen mesaj eklendi mi (temizlenene kadar kalır)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_memory"), name)

    def __setattr__(self, name, value):
        setattr(self._memory, name, value)

    def add(self, message: Message) -> None:
        self._memory.add(message)
        if message.meta.get("untrusted"):
            object.__setattr__(self, "tainted", True)
        self._on_event({"type": "message", "message": message, "time": message.time})

    def clear_history(self) -> None:
        self._memory.clear_history()
        object.__setattr__(self, "tainted", False)
        self._on_event({"type": "clear", "kept": 0, "time": now_str()})


class Recorder:
    """target(): olayın yazıldığı anda (sağlayıcı, model) — tur sürüyorsa turun hedefi."""

    def __init__(self, cfg: Config, memory: Memory, emit: Callable[[str, str], None],
                 target: Callable[[], tuple[str, str]], title: str | None = None):
        self.cfg = cfg
        self.memory = memory
        self._emit = emit
        self._target = target
        self._title = title
        self._store_obj: SessionStore | None = None

    def sessions_root(self) -> str:
        return self.cfg.paths.resolve(self.cfg.paths.sessions) or "sessions"

    def recording(self) -> bool:
        return bool(self.cfg.record)

    def store(self, skip_last: bool = False) -> SessionStore:
        """Kayıt nesnesi; ilk kez oluşturulurken o ana kadarki geçmiş de (kayıt sonradan açıldıysa) yazılır.
        skip_last: geçmişin son mesajı zaten olay olarak yazılacaksa (ilk kaydı tetikleyen mesaj) atlanır."""
        if self._store_obj is None:
            store = SessionStore(
                self.sessions_root(),
                title=self._title,
                title_in_path=bool(self.cfg.paths.title_in_session_dir),
            )
            self._store_obj = store
            history = list(getattr(self.memory, "total_history", []))
            if history and history[0].role == "system":
                history = history[1:]  # sistem prompt'u olay değil (config'ten gelir)
            if skip_last and history:
                history = history[:-1]
            for m in history:
                store.append({"type": "message", **m.to_dict(), "backfill": True})
        return self._store_obj

    def on_memory_event(self, event: dict) -> None:
        """ChatMemory'den gelen olayları kayıt açıksa oturum dosyasına ekler."""
        if not self.recording():
            return
        is_message = event.get("type") == "message"
        if is_message:
            provider, model = self._target()
            msg: Message = event["message"]
            event = {"type": "message", **msg.to_dict(), "provider": provider, "model": model}
        # hafıza mesajı total_history'ye ekledikten SONRA olayı bildirir: ilk kayıtta o mesaj iki kez yazılmasın
        self.store(skip_last=is_message).append(event)

    def save(self, provider: str, model: str) -> None:
        """Oturum klasörüne modelin güncel bağlamını (context.json) ve meta bilgisini yazar (kayıt açıksa)."""
        if not self.recording():
            return
        try:
            self.store().save_context([m.to_dict() for m in self.memory.messages_history], provider=provider, model=model)
        except Exception as file_err:
            self._emit("warn", t("session.save_failed", error=file_err))

    def resume(self, session_id: str, provider: str, model: str) -> None:
        """Kayıtlı oturumu açar: bağlam context.json'dan, tam geçmiş messages.jsonl'den yüklenir; kayıt aynı
        klasöre, seq kaldığı yerden devam eder."""
        store = SessionStore.open(self.sessions_root(), session_id,
                                  title_in_path=bool(self.cfg.paths.title_in_session_dir))
        full = [Message.from_dict(m) for m in store.load_messages()]
        stored_context = store.load_context()
        history = self.memory.messages_history
        system_msg = history[:1] if history[:1] and history[0].role == "system" else []
        if stored_context is None:  # bağlam dosyası yoksa son mesajlardan kur
            context = system_msg + full[-self.cfg.memory.max_messages:]
        else:
            context = [Message.from_dict(m) for m in stored_context]
        self.memory.messages_history = list(context)
        if hasattr(self.memory, "total_history"):
            self.memory.total_history = system_msg + full
        self._store_obj = store
        self._title = store.title
        store.append({"type": "resume", "provider": provider, "model": model})

    def info(self) -> dict:
        """id, title, path (henüz yazılmadıysa None), recording."""
        store = self._store_obj
        return {
            "id": store.session_id if store else None,
            "title": store.title if store else self._title,
            "path": str(store.path) if store and store.path else None,
            "recording": self.recording(),
        }

    def set_title(self, title: str | None) -> None:
        """Oturum başlığını değiştirir; kayıt klasörü varsa yeniden adlandırılır."""
        self._title = (title or "").strip() or None
        if self._store_obj is not None:
            self._store_obj.set_title(self._title)


__all__ = ["Recorder", "EventingMemory", "list_sessions"]
