"""Yerel deneme arayüzü: `zincir ui`. Tarayıcıda tek sayfa (ui.html); ek paket ve internet gerektirmez.

    zincir ui --tools araclar.py
    from zincir.ui import run_ui; run_ui(tools=["current_time", stok])      # kendi işlevlerinizle

Tek kullanıcı içindir: aynı anda tek sohbet. Yalnızca 127.0.0.1'i dinler. Tarayıcıda açık başka bir site de bu adrese
istek gönderebileceği için her istekte açılışta üretilen anahtar istenir, Host ve Origin denetlenir. API anahtarları
sayfaya gönderilmez. Çekirdek bu modülü bilmez; silinirse yalnızca `zincir ui` gider.
"""
from __future__ import annotations

import base64
import difflib
import hmac
import json
import os
import queue
import re
import secrets
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable

from .api import new_session, send
from .documents import load_file
from .engine import (
    available_providers, default_model, expand_tools, get_provider, make_config, provider_needs_key, provider_settings,
    runs_locally, to_tools,
)
from .events import Notice, Status, TextDelta, ThinkingDelta, ToolCalled, ToolFinished
from .i18n import resolve_language, t, use_language
from .i18n_messages import MESSAGES
from .messages import ImagePart, TextPart
from .ollama_server import installed_models, with_auto_start
from .prompts import get_prompt
from .tool_runner import builtin_tools

DEFAULT_PORT = 8765
MAX_BODY = 40_000_000  # bayt; dosyalar base64 olduğu için yaklaşık 30 MB dosya
MAX_DOCUMENT_CHARS = 60_000  # belge metni doğrudan mesaja eklenir; daha uzunu için bilgi bankası (RAG)
IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")
KEY_LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"  # elle yazılabilsin: karışan harfler (i, l, o, 0, 1) yok
_END = object()


class Busy(RuntimeError):
    """Önceki tur sürüyor."""


class LeavesDevice(RuntimeError):
    """Önceki konuşma ilk kez cihaz dışındaki bu hedefe gidecek; sayfa onay sorar ve confirmed=true ile yeniden gönderir."""


def match_model(text: str, models: Iterable[str]) -> str:
    """Yaklaşık yazılan model adı -> listedeki ad: "sonet 5.6" -> "claude-sonnet-5-6". Tek aday kalmazsa "".

    Sürüm numaraları birebir tutmalıdır (yanlış model yanlış ücrettir); harflerde küçük yazım hatası kabul edilir.
    """
    def split(name: str) -> tuple[list[str], list[str]]:
        name = re.sub(r"[-@](\d{8}|\d{4}-\d{2}-\d{2}|latest)$", "", name.lower())  # tarihli sürüm aynı modeldir
        return re.findall(r"[^\W\d_]+", name), re.findall(r"\d+", name)

    def alike(word: str, other: str) -> bool:
        return word == other or (min(len(word), len(other)) >= 4 and difflib.SequenceMatcher(None, word, other).ratio() >= 0.8)

    names = list(models)
    same = next((name for name in names if name.lower() == text.strip().lower()), "")
    words, numbers = split(text.strip())
    if same or not words:
        return same
    found = []
    for name in names:
        have, versions = split(name)
        if (versions == numbers or not numbers) and all(any(alike(w, h) for h in have) for w in words):
            found.append((len(have) - len(words), have, versions, len(name), name))
    if not found or (not numbers and len({tuple(f[2]) for f in found}) > 1):  # sürüm yazılmadı, birden çok sürüm var
        return ""
    closest = min(f[0] for f in found)
    best = [f for f in found if f[0] == closest]
    return min(best, key=lambda f: f[3])[4] if len({(*f[1], *f[2]) for f in best}) == 1 else ""


class UiApp:
    """Arayüzün durumu: tek oturum, ekrandaki konuşma ve bekleyen araç onayı. HTTP'den bağımsızdır."""

    def __init__(self, tools: Iterable[Any] = ()):
        self.cfg = make_config()
        self.language = resolve_language(self.cfg.language)
        self.tools = self._tool_list(list(tools))
        self.session: Any = None
        self._previous: Any = None  # "Yeni sohbet"ten önceki oturum: başka model seçilirse eskisi bellekten boşaltılır
        self.transcript: list[dict] = []  # sayfa yenilenince ekrana geri gelir
        self.turns: list[dict] = []  # "Kodu al" için gönderilen girdiler
        self.used_tools: list[int] = []
        self._always: set[str] = set()
        self._listed: dict[str, list[str]] = {}  # bulut sağlayıcısı -> model listesi (program açıkken bir kez alınır)
        self._pending: dict[str, tuple[threading.Event, dict]] = {}
        self._cancel = threading.Event()
        self._busy = threading.Lock()
        self._events: queue.Queue = queue.Queue()

    # ── sayfanın başlangıç durumu ──
    def _tool_list(self, given: list[Any]) -> list[dict]:
        to_tools(given)  # hatalı dosya, bilinmeyen ad ya da aynı ad: sunucu açılmadan görülsün
        found = [{"item": item, "names": list(to_tools(expand_tools([item]))), "on": True} for item in given]
        taken = {name for entry in found for name in entry["names"]}
        for name in builtin_tools():
            if name not in taken and (self.cfg.tools.folder or name not in ("list_files", "read_file")):
                found.append({"item": name, "names": [name], "on": False})
        return found

    def state(self) -> dict:
        current = self.session.cfg if self.session else self.cfg
        providers = []
        for name in available_providers():
            missing = provider_needs_key(name) and not provider_settings(self.cfg, name).api_key
            providers.append({"name": name, "model": self.cfg.provider.models.get(name, ""),
                              "missing_key": f"{name.upper()}_API_KEY" if missing else "",
                              "blocked": self.cfg.local_only and not runs_locally(self.cfg, name, ask_server=False)})
        with use_language(self.language):
            strings = {key[3:]: t(key) for key in MESSAGES if key.startswith("ui.")}
        return {
            "language": self.language, "strings": strings, "providers": providers, "provider": current.provider.name.lower(),
            "model": current.model, "transcript": self.transcript, "image_types": IMAGE_TYPES,
            "local_only": self.cfg.local_only,
            "tools": [{"id": i, "names": e["names"], "on": e["on"], "file": _file_name(e["item"])}
                      for i, e in enumerate(self.tools)],
        }

    def models(self, provider: str, name: str = "") -> dict:
        """models: seçilebilecek modeller (Ollama'da yüklü olanlar, bulutta sağlayıcının listesi; [] -> ad yazılır),
        default: ad boşken kullanılacak model, match: yaklaşık yazılan name'in karşılığı. Ulaşılamazsa ConnectionError."""
        found = self._ollama_models() if provider == "ollama" else self._cloud_models(provider)
        return {"models": found, "default": default_model(self.cfg, provider) if found else "",
                "match": match_model(name, found) if name else ""}

    def _ollama_models(self) -> list[str]:
        """Sunucu kapalıysa sohbetteki gibi başlatılır."""
        settings = provider_settings(self.cfg, "ollama")
        return with_auto_start(lambda: installed_models(settings.base_url, self.cfg.local_only), settings.base_url, settings.auto_start)

    def _cloud_models(self, provider: str) -> list[str]:
        if self.cfg.local_only and not runs_locally(self.cfg, provider, ask_server=False):
            return []  # listeyi istemek de cihazdan çıkmaktır
        if provider not in self._listed:
            try:
                found = get_provider(provider, provider_settings(self.cfg, provider)).list_models()
            except ImportError:  # sağlayıcı paketi eksik: ad yazmak da işe yaramaz
                raise
            except RuntimeError as err:  # ProviderError: ağ, anahtar, zaman aşımı
                raise ConnectionError(t("ui_error.no_list", error=err)) from err
            if not found:
                return []
            self._listed[provider] = found
        return self._listed[provider]

    # ── tur ──
    def send(self, data: dict) -> Callable[[float], Any]:
        """Turu arka planda başlatır; next_event(zaman_aşımı) döndürür (tur bitince _END)."""
        if not self._busy.acquire(blocking=False):
            raise Busy(t("ui_error.busy"))
        try:
            text = str(data.get("text") or "").strip()
            parts, turn, notices = self._parts(text, data.get("files") or [])
            if not parts:
                raise ValueError(t("turn.empty_request"))
            chosen = [int(i) for i in data.get("tools") or []]
            tools = [self.tools[i]["item"] for i in chosen if 0 <= i < len(self.tools)]
            provider, model = str(data.get("provider") or "").lower(), str(data.get("model") or "").strip()
            if data.get("confirmed") is not True:
                self._check_leaving(provider, model)
            self._use_model(provider, model)
        except BaseException:
            self._busy.release()
            raise
        events: queue.Queue = queue.Queue()  # yerel: okuyucu, sonra başlayan turun kuyruğuna geçmesin
        self._cancel, self._events = threading.Event(), events
        self.used_tools = chosen
        self.turns.append(turn)
        self.transcript.append({"role": "user", "text": text, "files": turn["images"] + turn["documents"]})
        for message in notices:
            events.put(Notice("warn", message))
        kwargs = {"tools": tools, "use_rag": not turn["documents"]}
        if turn["documents"]:
            kwargs["trusted"] = False  # yüklenen dosya gizli talimat taşıyabilir
        threading.Thread(target=self._run, args=(parts, kwargs), name="zincir-ui-turn", daemon=True).start()
        return lambda timeout: events.get(timeout=timeout)

    def _run(self, parts: list, kwargs: dict) -> None:
        events = self._events
        try:
            with use_language(self.language):
                result = send(self.session, parts, on_event=events.put, cancel=self._cancel, **kwargs)
                done = _summary(result)
        except Exception as err:  # beklenmeyen hata sayfada görünsün
            done = {"type": "done", "ok": False, "text": "", "error": f"{type(err).__name__}: {err}", "tools": []}
        self.transcript.append({**done, "role": "assistant"})
        self._busy.release()  # sayfa "bitti"yi gördüğünde yeni tur hemen başlayabilsin
        events.put(done)
        events.put(_END)

    def _check_leaving(self, provider: str, model: str) -> None:
        """Dolu bir konuşma cihaz dışındaki yeni bir hedefe geçiyorsa LeavesDevice. Aynı bulut sağlayıcısında model değişince
        sorulmaz; Ollama'da sorulur (yerel model -> Ollama'nın bulut modeli). local_only iken engeli motor verir."""
        session = self.session
        if session is None or self.cfg.local_only or not any(m.role == "user" for m in session.assistant.memory.messages_history):
            return
        provider = provider or session.provider.lower()
        model = model or self.cfg.provider.models.get(provider, "")
        if provider == session.provider.lower() and (provider != "ollama" or model == session.model):
            return
        if not runs_locally(self.cfg, provider, model):
            raise LeavesDevice(t("ui_error.leaves_device", target=f"{provider}/{model}" if model else provider))

    def _use_model(self, provider: str, model: str) -> None:
        with use_language(self.language):
            if self.session is None:
                self.session = new_session(provider or None, model or None, config=self.cfg, language=self.language,
                                           approve=self._approve)
                old, self._previous = self._previous, None
                if old and (old.provider, old.model) != (self.session.provider, self.session.model):
                    old.assistant.unload()
            elif (provider, model) != (self.session.provider.lower(), self.session.model):
                self.session.set_provider(provider or self.session.provider, model or None)

    def _parts(self, text: str, files: list[dict]) -> tuple[list, dict, list[str]]:
        """Metin ve dosyalar -> mesaj parçaları, "Kodu al" kaydı, uyarılar."""
        parts: list = [TextPart(text)] if text else []
        turn: dict = {"text": text, "images": [], "documents": []}
        notices = []
        for file in files:
            name = os.path.basename(str(file.get("name") or "dosya").replace("\\", "/")) or "dosya"
            raw = base64.b64decode(str(file.get("data") or ""), validate=True)
            mime = str(file.get("type") or "")
            if mime in IMAGE_TYPES:
                parts.append(ImagePart.from_bytes(raw, mime))
                turn["images"].append(name)
                continue
            content = _document_text(name, raw)
            if len(content) > MAX_DOCUMENT_CHARS:
                notices.append(t("ui_error.document_cut", name=name, limit=MAX_DOCUMENT_CHARS))
                content = content[:MAX_DOCUMENT_CHARS]
            parts.append(TextPart("\n\n" + get_prompt("attached_document", name=name, text=content)))
            turn["documents"].append(name)
        return parts, turn, notices

    # ── araç onayı ──
    def _approve(self, call: Any) -> bool:
        """Tur thread'inde çalışır: soruyu sayfaya gönderir, cevabı ya da iptali bekler."""
        if call.name in self._always:
            return True
        key, answered, answer = secrets.token_hex(8), threading.Event(), {}
        self._pending[key] = (answered, answer)
        self._events.put({"type": "approval", "id": key, "name": call.name, "arguments": _plain(call.arguments)})
        try:
            while not answered.wait(0.1):
                if self._cancel.is_set():
                    return False
        finally:
            self._pending.pop(key, None)
        if answer.get("always"):
            self._always.add(call.name)
        return bool(answer.get("ok"))

    def answer(self, data: dict) -> None:
        pending = self._pending.get(str(data.get("id")))
        if pending is not None:
            answered, answer = pending
            answer.update(ok=data.get("ok") is True, always=data.get("ok") is True and data.get("always") is True)
            answered.set()

    def cancel(self) -> None:
        self._cancel.set()

    def reset(self) -> None:
        """Yeni sohbet: hafıza, konuşma ve "hep izin ver" kararları silinir."""
        if not self._busy.acquire(blocking=False):
            raise Busy(t("ui_error.busy"))
        try:
            self._previous = self.session or self._previous
            self.session, self.transcript, self.turns, self.used_tools = None, [], [], []
            self._always.clear()
        finally:
            self._busy.release()

    # ── "Kodu al" ──
    def code(self) -> str:
        """Bu sohbeti yineleyen main.py. Bir kez üretilir, geri okunmaz: sonrası kullanıcının editöründe."""
        current = self.session.cfg if self.session else self.cfg
        with use_language(self.language):
            return _main_py(current.provider.name.lower(), current.model, [self.tools[i]["item"] for i in self.used_tools],
                            self.turns, self.cfg.local_only)


def _file_name(item: Any) -> str:
    text = os.fspath(item) if isinstance(item, (str, os.PathLike)) else ""
    return os.path.basename(text) if text.lower().endswith(".py") else ""


def _document_text(name: str, raw: bytes) -> str:
    """Yükleyiciler dosya yolu ister: geçici klasöre yazılır, okununca silinir. Metin olmayan dosya reddedilir."""
    suffix = Path(name).suffix.lower()
    if suffix not in (".pdf", ".docx") and b"\0" in raw[:8192]:
        raise ValueError(t("ui_error.not_text", name=name))
    with tempfile.TemporaryDirectory(prefix="zincir-ui-") as folder:
        path = Path(folder) / f"belge{suffix if suffix[1:].isalnum() else ''}"
        path.write_bytes(raw)
        try:
            text = "\n\n".join(doc.text for doc in load_file(path))
        except Exception as err:  # eksik paket, bozuk PDF, geçersiz JSON...
            raise ValueError(t("ui_error.document_failed", name=name, error=err)) from err
    if not text.strip():
        raise ValueError(t("ui_error.no_text", name=name))
    return text


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _summary(result: Any) -> dict:
    metrics = result.metrics
    return {
        "type": "done", "ok": result.ok, "text": result.text, "error": result.error, "interrupted": result.interrupted,
        "model": result.model, "cost": result.cost, "cost_parts": result.cost_parts,
        "metrics": None if metrics is None else {
            "tokens": metrics.total_tokens, "seconds": metrics.total_sec, "estimated": metrics.estimated,
            "session_cost": metrics.session_cost, "unpriced_turns": metrics.unpriced_turns},
        "tools": [_tool_run(run) for run in result.tool_runs],
    }


def _tool_run(run: Any) -> dict:
    return {"name": run.name, "arguments": _plain(run.arguments), "ok": run.ok, "output": run.output[:2000],
            "blocked": bool(run.blocked_by), "seconds": run.duration}


def event_to_dict(event: Any) -> dict | None:
    """Tur olayı -> sayfaya giden sözlük; None: sayfayı ilgilendirmiyor."""
    if isinstance(event, dict):
        return event
    if isinstance(event, TextDelta):
        return {"type": "text", "text": event.text}
    if isinstance(event, ThinkingDelta):
        return {"type": "thinking", "text": event.text}
    if isinstance(event, Status):
        return {"type": "status", "state": event.state, "text": event.text}
    if isinstance(event, Notice):
        return {"type": "notice", "text": event.message} if event.level in ("warn", "error") else None
    if isinstance(event, ToolCalled):
        return {"type": "tool_call", "name": event.name, "arguments": _plain(event.arguments)}
    if isinstance(event, ToolFinished):
        return {"type": "tool_result", **_tool_run(event.run)}
    return None


def _main_py(provider: str, model: str, tools: list[Any], turns: list[dict],
             local_only: bool = False) -> str:
    names = {"new_session"}
    documents, images = any(turn["documents"] for turn in turns), any(turn["images"] for turn in turns)
    names |= {"TextPart"} if documents or images else set()
    names |= {"ImagePart"} if images else set()
    lines = [f'"""{t("ui_code.title")}"""', f"from zincir import {', '.join(sorted(names, key=str.lower))}"]
    if tools:
        lines.append("from zincir.console import terminal_tool_approver")
    if documents:
        lines += ["from zincir.documents import load_file", "", "",
                  "def document(path):",
                  '    text = "\\n\\n".join(page.text for page in load_file(path))',
                  f'    return TextPart(f"\\n\\n{{path}}:\\n{{text[:{MAX_DOCUMENT_CHARS}]}}")', ""]
    own = [item for item in tools if not isinstance(item, (str, os.PathLike))]
    lines.append("")
    if own:
        lines.append("# " + t("ui_code.own_tools", names=", ".join(to_tools(own))))
    arguments = [repr(provider), repr(model)] + (["local_only=True"] if local_only else [])
    if tools:
        items = [repr(os.fspath(item)) if isinstance(item, (str, os.PathLike)) else getattr(item, "__name__", item.__class__.__name__)
                 for item in tools]
        arguments += [f"tools=[{', '.join(items)}]", "approve=terminal_tool_approver()"]
    call = f"s = new_session({', '.join(arguments)})"
    if len(call) > 100:
        call = "s = new_session(\n    " + ",\n    ".join(arguments) + ",\n)"
    lines += [call, ""]
    if documents or images:
        lines.append("# " + t("ui_code.files"))
    for turn in turns or [{"text": t("ui_code.sample"), "images": [], "documents": []}]:
        prompt, extra = repr(turn["text"]), ""
        if turn["images"] or turn["documents"]:
            pieces = [f"TextPart({prompt})"] if turn["text"] else []
            pieces += [f"ImagePart.from_path({name!r})" for name in turn["images"]]
            pieces += [f"document({name!r})" for name in turn["documents"]]
            prompt = f"[{', '.join(pieces)}]"
        if turn["documents"]:
            extra = ", use_rag=False, trusted=False"
        lines += [f"r = s.send({prompt}{extra})", 'print(r.text if r.ok else f"{r.error_kind}: {r.error}")', ""]
    lines.append('print("USD:", r.cost, r.cost_parts)')
    return "\n".join(lines) + "\n"


# ── HTTP ──
class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # Windows'ta aynı kapıyı iki programın açmasına izin verir

    def __init__(self, port: int, app: UiApp):
        self.app, self.token = app, "".join(secrets.choice(KEY_LETTERS) for _ in range(8))
        self._wrong_key = threading.Lock()
        self.page = Path(__file__).with_name("ui.html").read_text(encoding="utf-8")
        super().__init__(("127.0.0.1", port), _Handler)

    def accepts(self, key: str) -> bool:
        """Anahtar kısa olduğu için yanlış denemeler tek sırada bekletilir (saniyede en fazla iki deneme)."""
        if hmac.compare_digest(key.encode(), self.token.encode()):
            return True
        if key:
            with self._wrong_key:
                time.sleep(0.5)
        return False

    @property
    def url(self) -> str:
        # Anahtar # sonrasında: tarayıcı bu kısmı sunucuya da başka siteye de göndermez.
        return f"http://127.0.0.1:{self.server_port}/#{self.token}"


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    timeout = 60

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self._serve({"/api/state": lambda: self.server.app.state(), "/api/code": lambda: {"code": self.server.app.code()}})

    def do_POST(self) -> None:
        app = self.server.app
        self._serve({"/api/send": self._send_turn, "/api/approve": lambda: app.answer(self._body()),
                     "/api/cancel": lambda: self._without_body(app.cancel), "/api/new": lambda: self._without_body(app.reset),
                     "/api/models": self._models})

    def _models(self) -> dict:
        body = self._body()
        return self.server.app.models(str(body.get("provider")), str(body.get("name") or ""))

    def _serve(self, routes: dict[str, Callable[[], Any]]) -> None:
        with use_language(self.server.app.language):
            port = self.server.server_port
            hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or (origin and origin not in [f"http://{h}" for h in hosts]):
                return self._reject(403, {"error": t("ui_error.forbidden")})
            if self.command == "GET" and self.path == "/":
                return self._page()
            if not self.server.accepts(self.headers.get("X-Zincir-Token") or ""):
                return self._reject(401, {"error": t("ui_error.key"), "title": t("ui_error.key_title"),
                                          "label": t("ui_error.key_label"), "button": t("ui_error.key_button")})
            route = routes.get(self.path)
            if route is None:
                return self._reject(404, {"error": "404"})
            try:
                result = route()
            except Busy as err:
                return self._json(409, {"error": str(err)})
            except LeavesDevice as err:
                return self._json(409, {"error": str(err), "confirm": True})
            except (ValueError, TypeError, ImportError, AttributeError, ConnectionError) as err:  # eksik anahtar/paket, Ollama kapalı
                return self._json(400, {"error": str(err)})
            if self.path != "/api/send":
                self._json(200, result or {})

    def _body(self) -> dict:
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BODY:
            self._skip_body(size)
            raise ValueError(t("ui_error.too_big", limit=MAX_BODY * 3 // 4 // 1_000_000))
        data = json.loads(self.rfile.read(size) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("JSON object expected")
        return data

    def _skip_body(self, size: int) -> None:
        """Gövdeyi okuyup atar: okunmadan kapatılırsa bağlantı kopar, tarayıcı hata metnini göremez."""
        while size > 0:
            size -= len(self.rfile.read(min(size, 1 << 20)) or b" " * size)

    def _without_body(self, action: Callable[[], Any]) -> Any:
        """Gövdeyi kullanmayan iş: gövde yine de okunup atılır."""
        length = self.headers.get("Content-Length") or ""
        if length.isdecimal() and int(length) <= MAX_BODY:
            self._skip_body(int(length))
        return action()

    def _reject(self, status: int, data: Any) -> None:
        self._without_body(lambda: self._json(status, data))

    def _headers(self, status: int, kind: str, length: int | None = None, policy: str = "default-src 'none'") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", policy + "; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()

    def _json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _page(self) -> None:
        nonce = secrets.token_urlsafe(16)
        body = self.server.page.replace("__NONCE__", nonce).encode("utf-8")
        # Dışarıya hiçbir istek çıkamaz: model cevabı sayfaya bir adres yazsa bile veri sızdıramaz.
        self._headers(200, "text/html; charset=utf-8", len(body),
                      f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; connect-src 'self'; "
                      "img-src data: blob:")
        self.wfile.write(body)

    def _send_turn(self) -> None:
        """Olaylar geldikçe satır satır JSON. Sayfa kapanırsa tur durdurulur."""
        app = self.server.app
        next_event = app.send(self._body())
        try:
            self._headers(200, "application/x-ndjson; charset=utf-8")
            while True:
                try:
                    event = next_event(1.0)
                except queue.Empty:
                    line: dict | None = {}  # yoklama: bağlantı koptuysa yazma hata verir
                else:
                    if event is _END:
                        return
                    line = event_to_dict(event)
                if line is not None:
                    self.wfile.write(json.dumps(line, ensure_ascii=False).encode("utf-8") + b"\n")
                    self.wfile.flush()
        except OSError:
            app.cancel()


def create_server(tools: Iterable[Any] = (), port: int = DEFAULT_PORT) -> _Server:
    """Sunucuyu kurar ama çalıştırmaz (serve_forever çağırana aittir). port doluysa boş bir kapı seçilir."""
    app = UiApp(tools)
    try:
        return _Server(port, app)
    except OSError:
        return _Server(0, app)


def run_ui(tools: Iterable[Any] | None = None, port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    """Arayüzü açar, Ctrl+C'ye kadar çalışır."""
    server = create_server(tools or (), port)
    with use_language(server.app.language):
        print(t("ui_cli.ready", url=server.url, code=server.token), flush=True)
        if open_browser:
            threading.Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print(t("ui_cli.stopped"))
        finally:
            server.app.cancel()
            server.server_close()


__all__ = ["run_ui", "create_server", "UiApp"]
