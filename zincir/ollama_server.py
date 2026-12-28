"""Yerel Ollama sunucusunu gerekince başlatır (cfg.ollama.auto_start), yüklü modelleri bulur. providers ve embeddings kullanır.

Yalnızca bağlantı kurulamayınca devreye girer; çalışan sunucuya dokunmaz, yeniden başlatmaz (başka bir programın süren
işini keserdi). Uzak adreste hiçbir şey yapmaz. Başlatılan sunucu program bitince de açık kalır.
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, TypeVar
from urllib.parse import urlsplit

from .i18n import t

DEFAULT_PORT = 11434
START_TIMEOUT = 20.0  # saniye; sunucunun yanıt vermesi için
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::")
SYSTEMD_UNITS = ("/etc/systemd/system/ollama.service", "/usr/lib/systemd/system/ollama.service",
                 "/lib/systemd/system/ollama.service")

_lock = threading.Lock()  # paralel oturumlar sunucuyu birden çok kez başlatmasın
T = TypeVar("T")


def is_connection_error(exc: BaseException) -> bool:
    """Sunucuya hiç bağlanılamadı mı. ollama paketi akışlı çağrıda httpx.ConnectError'ı sarmadan verir."""
    return isinstance(exc, ConnectionError) or type(exc).__name__ == "ConnectError"


def with_auto_start(call: Callable[[], T], host: str | None, auto_start: bool) -> T:
    """call()'ı çalıştırır; bağlanılamazsa sunucuyu başlatıp bir kez daha dener. Başlatılamazsa ConnectionError."""
    try:
        return call()
    except Exception as err:
        if not auto_start or not is_connection_error(err):
            raise
        ensure_running(host)
    return call()


def ensure_running(host: str | None = None, timeout: float = START_TIMEOUT) -> None:
    """Sunucu yanıt vermiyorsa başlatır ve hazır olmasını bekler. Olmazsa nedenini söyleyen ConnectionError."""
    name, port, https = _address(host)
    if https or name not in LOCAL_HOSTS:
        raise ConnectionError(t("ollama.remote", host=f"{name}:{port}"))
    name = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(name, name)
    with _lock:
        if _responds(name, port):
            return
        if _port_open(name, port):
            raise ConnectionError(t("ollama.port_busy", port=port))
        process = _start(name, port)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _responds(name, port):
                return
            if process is not None and process.poll() is not None:
                raise ConnectionError(t("ollama.start_failed", code=process.returncode))
            time.sleep(0.2)
        raise ConnectionError(t("ollama.start_timeout", seconds=round(timeout)))


def _address(host: str | None) -> tuple[str, int, bool]:
    raw = (host or os.environ.get("OLLAMA_HOST") or "").strip()
    parts = urlsplit(raw if "://" in raw else f"http://{raw}")
    port = parts.port or ({"http": 80, "https": 443}[parts.scheme] if "://" in raw and parts.scheme in ("http", "https")
                          else DEFAULT_PORT)
    return parts.hostname or "127.0.0.1", port, parts.scheme == "https"


def _port_open(name: str, port: int) -> bool:
    try:
        with socket.create_connection((name, port), timeout=1.5):
            return True
    except OSError:
        return False


def _responds(name: str, port: int) -> bool:
    connection = http.client.HTTPConnection(name, port, timeout=2)
    try:
        connection.request("GET", "/api/version")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _request(host: str | None, path: str, body: dict | None = None) -> Any:
    name, port, secure = _address(host)
    name = "127.0.0.1" if name in ("0.0.0.0", "::") else name
    connection = (http.client.HTTPSConnection if secure else http.client.HTTPConnection)(name, port, timeout=2)
    try:
        connection.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body))
        return json.loads(connection.getresponse().read())
    finally:
        connection.close()


def _chat_models(host: str | None) -> list[dict]:
    """Yüklü sohbet modelleri (gömme modelleri hariç), en son indirilen önce; bulutta çalışanlar en sonda."""
    try:
        models = [m for m in _request(host, "/api/tags")["models"] if not _is_embedder(m)]
        models.sort(key=lambda m: str(m["name"]))
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as err:
        raise ConnectionError(t("ollama.no_models", error=f"{type(err).__name__}: {err}")) from err
    models.sort(key=lambda m: str(m.get("modified_at") or ""), reverse=True)
    return sorted(models, key=_is_remote)


def _is_embedder(model: dict) -> bool:
    family = str((model.get("details") or {}).get("family") or "")
    return "embed" in str(model["name"]).lower() or family.endswith("bert")


def _is_remote(model: dict) -> bool:
    """Ollama'nın bulutunda çalışan model: listede görünür ama mesajlar cihazdan çıkar."""
    return bool(model.get("remote_model") or model.get("remote_host")) or str(model["name"]).endswith("cloud")


def installed_models(host: str | None = None) -> list[str]:
    """Sunucudaki sohbet modelleri (sunucuyu başlatmaz). Sunucuya ulaşılamazsa ConnectionError."""
    return [str(model["name"]) for model in _chat_models(host)]


def pick_model(host: str | None = None) -> str:
    """Model verilmediğinde kullanılacak model: cihazda çalışan, en son indirilen sohbet modeli; yoksa "".
    Bulut modeli kendiliğinden seçilmez. Sunucuya ulaşılamazsa ConnectionError."""
    return next((str(m["name"]) for m in _chat_models(host) if not _is_remote(m) and _can_chat(host, m["name"])), "")


def _can_chat(host: str | None, name: str) -> bool:
    try:
        capabilities = _request(host, "/api/show", {"model": name}).get("capabilities")
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        capabilities = None
    return not capabilities or "completion" in capabilities  # eski sürümler bildirmez: kullanılabilir say


def _start(name: str, port: int) -> subprocess.Popen | None:
    # Linux kurulumu Ollama'yı kendi kullanıcısıyla çalışan bir servis yapar; modeller o kullanıcının klasöründedir.
    # Burada "ollama serve" açılsaydı indirilmiş modeller görünmezdi: servisin kendisi başlatılır.
    if sys.platform.startswith("linux") and any(os.path.exists(unit) for unit in SYSTEMD_UNITS):
        try:
            subprocess.run(["systemctl", "--no-ask-password", "start", "ollama"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=START_TIMEOUT, check=True)
        except (OSError, subprocess.SubprocessError) as err:
            raise ConnectionError(t("ollama.service")) from err
        return None
    program = _find_program()
    if program is None:
        raise ConnectionError(t("ollama.not_installed"))
    shown = f"[{name}]" if ":" in name else name
    options: dict[str, Any] = {"env": {**os.environ, "OLLAMA_HOST": f"{shown}:{port}"}}
    if sys.platform == "win32":  # konsol penceresi açılmasın, Ctrl+C sunucuyu kapatmasın
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True
    try:
        return subprocess.Popen([program, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, **options)
    except OSError as err:
        raise ConnectionError(t("ollama.start_failed", code=err)) from err


def _find_program() -> str | None:
    """PATH'teki ollama; yoksa kurulumun varsayılan yerleri (IDE'ler PATH'i eksik görebilir)."""
    found = shutil.which("ollama")
    if found:
        return found
    if sys.platform == "win32":
        candidates = [Path(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")]
    else:
        candidates = [Path("/usr/local/bin/ollama"), Path("/opt/homebrew/bin/ollama"),
                      Path("/Applications/Ollama.app/Contents/Resources/ollama")]
    return next((str(path) for path in candidates if path.is_file()), None)
