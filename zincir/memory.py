import dataclasses
from typing import Callable

from .i18n import t
from .prompts import get_prompt
from .messages import Message, TextPart, now_str, part_as_text

SUMMARY_KIND = "summary"


def _is_summary(m: Message) -> bool:
    return m.role == "system" and m.meta.get("kind") == SUMMARY_KIND


class ChatMemory:
    """Konuşma geçmişi. Mesajlar Message nesneleridir (bkz. messages.py).

    messages_history : modelin bağlam olarak kullandığı (özetlenebilen/kırpılan) geçmiş
    total_history    : oturumun başından beri tutulan TÜM ham mesajlar (özetlenmez)
    """

    def __init__(self, system_prompt=None, max_history_length=12, max_token_limit=4000, summary_prompt=None,
                 report: Callable[[str, str], None] | None = None,
                 on_event: Callable[[dict], None] | None = None):
        # report(seviye, mesaj): durum/uyarı çıktıları için (engine kendi reporter'ını verir); None -> sessiz
        self.report = report or (lambda level, message: None)
        # on_event(olay): geçmişte değişiklik olduğunda (mesaj, özet, temizleme) çağrılır; engine kayda yazar.
        # Mesaj olaylarında "message" anahtarı Message nesnesini taşır.
        self.on_event = on_event
        self.max_history_length = max_history_length
        self.max_token_limit = max_token_limit
        self.system_prompt_text = system_prompt
        self.summary_prompt_text = summary_prompt

        self.messages_history: list[Message] = []
        self.total_history: list[Message] = []
        self.total_token = 0  # özetleme eşiği için son turun bağlam büyüklüğü

        if system_prompt:
            self.set_system_prompt(system_prompt)

    def add(self, message: Message) -> Message:
        """Mesajı hem ham geçmişe hem model geçmişine ekler (kullanıcı, asistan ya da ara sistem notu)."""
        if message.time is None:
            message = dataclasses.replace(message, time=now_str())
        self.total_history.append(message)
        self.messages_history.append(message)
        self._emit_event({"type": "message", "message": message, "time": message.time})
        return message

    def _emit_event(self, event: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception as err:  # kayıt hatası sohbeti bozmasın
            self.report("warn", t("memory.event_failed", error=err))

    def set_system_prompt(self, system_prompt, msg_time=None):
        self.system_prompt_text = system_prompt
        system_msg = Message.of("system", system_prompt or "", time=msg_time)
        for history in (self.messages_history, self.total_history):
            if history and history[0].role == "system" and not _is_summary(history[0]):
                history[0] = system_msg
            else:
                history.insert(0, system_msg)

    def should_summarize(self):
        return 0 < self.max_token_limit <= self.total_token  # sınır 0: özetleme kapalı

    def _system_head(self) -> list[Message]:
        head = self.messages_history[:1]
        return head if head and head[0].role == "system" and not _is_summary(head[0]) else []

    def summarize_and_reset(self, complete: Callable[[list], str], summary_prompt):
        """complete(messages) -> özet metni. Sağlayıcıdan bağımsız geri çağrıdır (engine verir)."""
        self.summary_prompt_text = summary_prompt
        user_assistant_msgs = [m for m in self.messages_history if m.role in ("user", "assistant")]
        if len(user_assistant_msgs) <= 4:
            return

        self.report("info", t("memory.summarizing"))
        summary_request_messages = list(self.messages_history) + [Message.of("system", summary_prompt or "")]

        try:
            summary_text = complete(summary_request_messages)
            tainted = any(m.meta.get("untrusted") for m in self.messages_history)
            if summary_text:
                # Model hafızasını temizle, son 4 user/assistant mesajını koru (total_history'ye dokunulmaz)
                self.keep_recent_messages(keep_count=4)
                summary_msg = Message.of(
                    "system",
                    get_prompt("summary_block", summary=summary_text),
                    time=now_str(),
                    meta={"kind": SUMMARY_KIND, **({"untrusted": True} if tainted else {})},
                )
                if not self._system_head() and self.system_prompt_text:
                    self.set_system_prompt(self.system_prompt_text)
                insert_at = 1 if self._system_head() else 0
                self.messages_history.insert(insert_at, summary_msg)
                self._emit_event({"type": "summary", "content": summary_text, "time": summary_msg.time})
                self.report("info", t("memory.summarized"))
        except Exception as e:
            self.report("warn", t("memory.summary_failed", error=e))

    def keep_recent_messages(self, keep_count=4):
        """Sistem prompt'u hariç, messages_history içindeki son N user/assistant mesajını tutar (özetler atılır)."""
        ua_messages = [m for m in self.messages_history if m.role in ("user", "assistant")]
        recent_ua = ua_messages[-keep_count:] if len(ua_messages) > keep_count else ua_messages
        self.messages_history = self._system_head() + recent_ua

    def clear_history(self, n=0):
        self._emit_event({"type": "clear", "kept": max(int(n or 0), 0), "time": now_str()})
        if n > 0 and self.messages_history:
            self.keep_recent_messages(keep_count=n)
        else:
            self.messages_history = []
            if self.system_prompt_text:
                self.set_system_prompt(self.system_prompt_text)

    def pop_last_user_message(self):
        if self.messages_history and self.messages_history[-1].role == "user":
            popped = self.messages_history.pop()
            if self.total_history and self.total_history[-1] is popped:  # aynı nesne paylaşılır
                self.total_history.pop()
            self._emit_event({"type": "retract", "role": "user", "time": now_str()})
            return popped
        return None

    @staticmethod
    def _format_line(msg: Message) -> str:
        prefix = f"[{msg.time}] " if msg.time else ""
        body = "".join(part_as_text(p) if not isinstance(p, TextPart) else p.text for p in msg.parts)
        return f"{prefix}{msg.role.capitalize()}: {body}\n"

    def export_as_text(self):
        """Model bağlamı (özetlenmiş/kırpılmış geçmiş), her satır zaman damgalı."""
        return "".join(self._format_line(m) for m in self.messages_history)

    def export_as_text2(self):
        """Oturumun tüm ham mesajları, her satır zaman damgalı."""
        return "".join(self._format_line(m) for m in self.total_history)
