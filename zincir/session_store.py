"""Oturum bazlı kayıt. Yaprak modül: proje içinden import yok; yalnızca engine (hub) kullanır.

Klasör: <kök>/<kimlik>[_<başlık-slug>]/
    messages.jsonl : yalnızca sona eklenir; her satır bir olay ({"seq", "time", "type", ...}). Tam geçmiş.
                     type: "message" (role/content|parts/provider/model) | "summary" | "clear" | "retract" | "resume"
                     Yalnızca metin içeren mesajlar "content" ile, görsel vb. parça içerenler "parts" ile yazılır
                     (biçim 2; biçim 1 dosyaları aynen okunur).
    context.json   : modelin o anki bağlamı (özetlenmiş/kırpılmış); her kayıtta atomik olarak yenilenir.
                     Oturumu kaldığı yerden açmak için kullanılır.
    meta.json      : kimlik, başlık, oluşturulma/güncellenme zamanı, son sağlayıcı/model, son seq.

Kimlik  : "YYYYMMDD-HHMMSS-xxxx" (sıralanabilir, çakışmaz, başlık değişse de sabit).
Başlık  : verilmezse komut olmayan ilk kullanıcı mesajından türetilir; klasör adına eklenmesi kapatılabilir.
Sürüm   : her olayın artan `seq` numarası. Anlık görüntüler (özet, /clear) olay satırı olarak tutulur.
Klasör ilk olay yazılırken oluşturulur; hiç mesaj yazılmayan oturum diskte iz bırakmaz.
Aynı oturumu aynı anda iki süreçten açmak desteklenmez (seq çakışabilir).
"""
from __future__ import annotations

from .i18n import t

import datetime
import json
import os
import re
import secrets
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Iterable

FORMAT_VERSION = 2
MESSAGES_FILE = "messages.jsonl"
CONTEXT_FILE = "context.json"
META_FILE = "meta.json"
TITLE_MAX_LEN = 40
_TR_MAP = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "İ": "i", "ö": "o", "ş": "s", "ü": "u",
                         "Ç": "c", "Ğ": "g", "Ö": "o", "Ş": "s", "Ü": "u"})


def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_session_id() -> str:
    """Zaman damgası + 4 haneli rastgele ek: aynı saniyede açılan oturumlar da çakışmaz."""
    return f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def slugify(text: str, max_len: int = TITLE_MAX_LEN) -> str:
    """'RAG ayarları nasıl çalışır?' -> 'rag-ayarlari-nasil-calisir'. Boş kalırsa ''."""
    text = unicodedata.normalize("NFKD", (text or "").translate(_TR_MAP))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    if len(slug) > max_len:
        slug = slug[:max_len].rsplit("-", 1)[0] or slug[:max_len]
    return slug


def _atomic_write(path: Path, text: str) -> None:
    """Geçici dosyaya yazıp os.replace ile yerine koyar: yarım yazılmış dosya kalmaz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _event_text(event: dict) -> str:
    content = event.get("content")
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in event.get("parts") or [] if isinstance(p, dict) and p.get("type") == "text")


def _message_fields(data: dict) -> dict:
    """Olay/bağlam kaydından mesaj alanları (role + content|parts + time + meta)."""
    return {k: data[k] for k in ("role", "content", "parts", "time", "meta") if k in data}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").split("\n"):  # splitlines değil: metindeki U+2028 satırı bölerdi
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except ValueError:
            continue  # yarım kalmış son satır (çökme) okunmayı engellemesin
    return events


class SessionStore:
    def __init__(
        self,
        root: str | os.PathLike,
        session_id: str | None = None,
        title: str | None = None,
        title_in_path: bool = True,
    ):
        self.root = Path(root)
        self.session_id = session_id or new_session_id()
        self.title = (title or "").strip() or None
        self.title_in_path = title_in_path
        self.created = now_str()
        self.seq = 0
        self._dir: Path | None = None  # ilk yazımda oluşturulur
        self.provider: str | None = None
        self.model: str | None = None

    # ── yollar ──
    def _dir_name(self) -> str:
        slug = slugify(self.title) if (self.title and self.title_in_path) else ""
        return f"{self.session_id}_{slug}" if slug else self.session_id

    @property
    def path(self) -> Path | None:
        """Oturum klasörü; henüz hiçbir şey yazılmadıysa None."""
        return self._dir

    def _ensure_dir(self) -> Path:
        if self._dir is None:
            self._dir = self.root / self._dir_name()
            self._dir.mkdir(parents=True, exist_ok=True)
        return self._dir

    # ── başlık ──
    def set_title(self, title: str | None) -> None:
        """Başlığı değiştirir; klasör varsa ve başlık klasör adında kullanılıyorsa yeniden adlandırır."""
        self.title = (title or "").strip() or None
        if self._dir is not None:
            target = self.root / self._dir_name()
            if target != self._dir:
                os.replace(self._dir, target)
                self._dir = target
            self.write_meta()

    # ── yazma ──
    def append(self, event: dict[str, Any]) -> dict[str, Any]:
        """Olayı seq ve zamanla messages.jsonl'e ekler (tek write çağrısı). Yazılan kaydı döndürür."""
        if (
            self.title is None
            and event.get("type", "message") == "message"
            and event.get("role") == "user"
            and slugify(_event_text(event))
        ):
            self.title = " ".join(_event_text(event).split())[:80]  # ilk kullanıcı mesajı
        directory = self._ensure_dir()
        self.seq += 1
        rest = {k: v for k, v in event.items() if k not in ("seq", "time")}
        record = {"seq": self.seq, "time": event.get("time") or now_str(), "type": "message", **rest}
        with open(directory / MESSAGES_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.seq == 1 or record["type"] != "message":  # mesajlarda meta tur sonunda (save_context) yenilenir
            self.write_meta()
        return record

    def save_context(self, messages: Iterable[dict], provider: str | None = None, model: str | None = None) -> None:
        """Modelin o anki bağlamını ve meta bilgisini atomik olarak yeniler."""
        if provider:
            self.provider = provider
        if model:
            self.model = model
        directory = self._ensure_dir()
        context = [_message_fields(m) for m in messages if isinstance(m, dict) and m.get("role")]
        _atomic_write(directory / CONTEXT_FILE, json.dumps(context, ensure_ascii=False, indent=1))
        self.write_meta()

    def meta(self) -> dict[str, Any]:
        return {
            "format": FORMAT_VERSION,
            "id": self.session_id,
            "title": self.title,
            "created": self.created,
            "updated": now_str(),
            "provider": self.provider,
            "model": self.model,
            "last_seq": self.seq,
        }

    def write_meta(self) -> None:
        _atomic_write(self._ensure_dir() / META_FILE, json.dumps(self.meta(), ensure_ascii=False, indent=1))

    # ── okuma / açma ──
    def load_events(self) -> list[dict]:
        return _read_jsonl(self._dir / MESSAGES_FILE) if self._dir is not None else []

    def load_messages(self) -> list[dict]:
        """Tam geçmiş (yalnızca mesaj olayları): role + content|parts + time (+ meta)."""
        return [
            _message_fields(e)
            for e in self.load_events()
            if e.get("type", "message") == "message" and e.get("role")
        ]

    def load_context(self) -> list[dict] | None:
        if self._dir is None or not (self._dir / CONTEXT_FILE).exists():
            return None
        try:
            return json.loads((self._dir / CONTEXT_FILE).read_text(encoding="utf-8"))
        except ValueError:
            return None

    @classmethod
    def open(cls, root: str | os.PathLike, session_id: str, title_in_path: bool = True) -> SessionStore:
        """Var olan oturumu kimliğiyle (ya da kimliğin benzersiz başıyla) açar; seq kaldığı yerden sürer."""
        directory = find_session_dir(root, session_id)
        meta = _read_meta(directory)
        store = cls(root, session_id=meta.get("id") or directory.name.split("_", 1)[0],
                    title=meta.get("title"), title_in_path=title_in_path)
        store._dir = directory
        store.created = meta.get("created") or store.created
        store.provider, store.model = meta.get("provider"), meta.get("model")
        events = store.load_events()
        store.seq = max([int(e.get("seq", 0)) for e in events] + [int(meta.get("last_seq") or 0)])
        return store


def _read_meta(directory: Path) -> dict:
    try:
        return json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def find_session_dir(root: str | os.PathLike, session_id: str) -> Path:
    root = Path(root)
    key = (session_id or "").strip()
    matches = [p for p in root.glob(f"{key}*") if p.is_dir() and p.name.split("_", 1)[0].startswith(key)] if key else []
    exact = [p for p in matches if p.name.split("_", 1)[0] == key]
    matches = exact or matches
    if not matches:
        raise FileNotFoundError(t("session.not_found", id=session_id, root=root))
    if len(matches) > 1:
        raise ValueError(t("session.ambiguous", id=session_id, matches=", ".join(p.name for p in matches[:5])))
    return matches[0]


def list_sessions(root: str | os.PathLike) -> list[dict]:
    """Kayıtlı oturumların meta bilgileri, en yeni önce (path alanı eklenir)."""
    root = Path(root)
    if not root.is_dir():
        return []
    sessions = []
    for directory in root.iterdir():
        if directory.is_dir() and (directory / MESSAGES_FILE).exists():
            meta = _read_meta(directory) or {"id": directory.name.split("_", 1)[0]}
            meta["path"] = str(directory)
            sessions.append(meta)
    return sorted(sessions, key=lambda m: str(m.get("id", "")), reverse=True)
