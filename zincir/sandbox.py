# Yaprak modül: proje içinden yalnızca çekirdek (i18n) import edilir; ayarlar çağıran (engine) tarafından verilir.

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Literal

from .i18n import current_language, t, template
from .settings import DEFAULT_ALLOWED_IMPORTS, DEFAULT_PRELUDE  # noqa: F401 (dışa açık)

SANDBOX_RUNNER_CODE = r"""
import builtins as _b
import json
import os
import sys
import traceback

try:
    import resource
    ram_limit = 1024 * 1024 * 1024  # 1 GB sanal adres alanı
    resource.setrlimit(resource.RLIMIT_AS, (ram_limit, ram_limit))
except (ImportError, ValueError, OSError):
    resource = None


def baslat():
    for akis in (sys.stdout, sys.stderr):  # Windows'ta yerel kodlama (cp1254) emoji ve bazı harfleri yazamaz
        akis.reconfigure(encoding="utf-8", errors="replace")
    payload = json.loads(sys.stdin.read())
    hedef_kod = payload["code"]
    mod = payload.get("mode", "files")

    if resource is not None:
        limits = [
            ("RLIMIT_CPU", int(payload.get("cpu_seconds", 10)) + 1),
            ("RLIMIT_NPROC", 0),
        ]
        fsize_mb = payload.get("fsize_mb", 50)
        if fsize_mb is not None:
            limits.append(("RLIMIT_FSIZE", max(0, int(fsize_mb)) * 1024 * 1024))
        for ad, deger in limits:
            try:
                resource.setrlimit(getattr(resource, ad), (deger, deger))
            except (ValueError, OSError, AttributeError):
                pass

    calisma_dizini = os.path.realpath(os.getcwd())
    kok_dizinler = [os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)]
    for ekstra in (payload.get("project_dir"), payload.get("helpers_dir")):
        if ekstra:
            kok_dizinler.append(os.path.realpath(ekstra))
    if payload.get("helpers_dir"):
        sys.path.insert(0, payload["helpers_dir"])

    M = payload.get("messages") or {}
    izinli_moduller = set(payload.get("allowed_imports") or ())
    hazirlik_kodu = payload.get("prelude") or ""
    hazirlik_modulleri = set(payload.get("prelude_modules") or ())
    yasak_onekler = (
        "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
        "os.forkpty", "os.kill", "os.killpg", "os.startfile", "os.chdir", "os.fchdir",
        "os.chroot", "os.chmod", "os.chown", "os.lchown", "os.link", "os.symlink",
        "os.putenv", "os.unsetenv", "os.setuid", "os.setgid", "os.mkfifo", "os.mknod",
        "socket.", "ctypes.", "_ctypes.", "ssl.", "urllib.", "http.", "ftplib.",
        "smtplib.", "telnetlib.", "webbrowser", "pty.", "shutil.", "winreg.", "msvcrt.",
        "mmap.", "multiprocessing.", "sys.addaudithook", "sys.settrace", "sys.setprofile",
        "sys.monitoring", "pickle.find_class",
        "code.", "glob.", "tempfile.", "resource.", "signal.", "fcntl.", "syslog.",
    )
    yazma_olaylari = {"os.remove", "os.unlink", "os.rename", "os.replace", "os.mkdir", "os.rmdir", "os.truncate"}
    okuma_olaylari = {"os.listdir", "os.scandir", "os.stat"}

    def _icinde_mi(gercek_yol, kok):
        try:
            return os.path.commonpath([gercek_yol, kok]) == kok
        except ValueError:
            return False

    gizli_adlar = (".env", ".netrc", ".pypirc", ".npmrc", ".git-credentials", "credentials", "credentials.json",
                   "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "secrets.toml", "secrets.json")
    gizli_uzantilar = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks")
    gizli_klasorler = (".git", ".ssh", ".aws", ".gnupg", ".docker", ".kube", ".azure", ".config")

    # Proje klasöründe bile okunmaması gereken sır dosyaları (kazara sızıntıya karşı; güvenlik sınırı değil).
    def gizli_mi(gercek_yol):
        ad = os.path.basename(gercek_yol).lower()
        if ad in gizli_adlar or ad.startswith(".env.") or ad.endswith(gizli_uzantilar):
            return True
        parcalar = set(gercek_yol.replace("\\", "/").lower().split("/"))
        return any(k in parcalar for k in gizli_klasorler)

    def yol_guvenli_mi(yol, yazma_modu=False):
        if yazma_modu and mod == "code":
            return False
        if isinstance(yol, os.PathLike):
            yol = os.fspath(yol)
        if isinstance(yol, bytes):
            try:
                yol = os.fsdecode(yol)
            except Exception:
                return False
        if not isinstance(yol, str):
            return False
        gercek = os.path.realpath(yol)
        if gizli_mi(gercek) and not _icinde_mi(gercek, os.path.realpath(sys.prefix)):
            return False
        if _icinde_mi(gercek, calisma_dizini):
            return mod != "code" or not yazma_modu
        if yazma_modu:
            return False
        return any(_icinde_mi(gercek, kok) for kok in kok_dizinler)

    def olay_kancasi(olay, argumanlar):
        if olay.startswith(yasak_onekler):
            raise PermissionError(M["sandbox.blocked"].format(event=olay))
        if olay == "open":
            yol = argumanlar[0]
            if isinstance(yol, int):
                return
            acma_modu = argumanlar[1] if len(argumanlar) > 1 else None  # "mod" adı dıştaki çalışma modudur: gölgeleme
            bayrak = argumanlar[2] if len(argumanlar) > 2 else None
            yazma = isinstance(acma_modu, str) and any(c in acma_modu for c in "wax+")
            if isinstance(bayrak, int):
                yazma = yazma or bool(bayrak & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
            if not yol_guvenli_mi(yol, yazma_modu=yazma):
                raise PermissionError(M["sandbox.file_access"].format(path=yol))
        elif olay in yazma_olaylari:
            if mod == "code":
                raise PermissionError(M["sandbox.write_code_mode"].format(event=olay))
            for arg in argumanlar:
                if isinstance(arg, (str, bytes, os.PathLike)) and not yol_guvenli_mi(arg, yazma_modu=True):
                    raise PermissionError(M["sandbox.outside_workdir"].format(event=olay))
        elif olay in okuma_olaylari:
            yol = argumanlar[0] if argumanlar else None
            if isinstance(yol, (str, bytes, os.PathLike)) and not yol_guvenli_mi(yol):
                raise PermissionError(M["sandbox.dir_access"].format(path=yol))

    ek_izinli = set()
    toplam_karakter = 0
    gercek_stdout = sys.stdout

    def guvenli_print(*args, sep=" ", end="\n", file=None, flush=False):
        nonlocal toplam_karakter
        hedef = gercek_stdout if file is None else file
        metin = (" " if sep is None else sep).join(str(a) for a in args) + ("\n" if end is None else end)
        toplam_karakter += len(metin)
        if toplam_karakter > 50_000:
            raise RuntimeError(M["sandbox.output_limit"])
        hedef.write(metin)
        if flush:
            hedef.flush()

    def guvenli_import(ad, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or ad.split(".")[0] not in izinli_moduller | ek_izinli:
            raise PermissionError(M["sandbox.module"].format(module=ad))
        return _b.__import__(ad, globals, locals, fromlist, level)

    def _ozel_ad_kontrol(ad):
        if isinstance(ad, str) and ad.startswith("_"):
            raise PermissionError(M["sandbox.private_attr"].format(name=ad))

    _eksik = object()

    def guvenli_getattr(nesne, ad, varsayilan=_eksik):
        _ozel_ad_kontrol(ad)
        return getattr(nesne, ad) if varsayilan is _eksik else getattr(nesne, ad, varsayilan)

    def guvenli_hasattr(nesne, ad):
        _ozel_ad_kontrol(ad)
        return hasattr(nesne, ad)

    yasak_yerlesikler = {
        "eval", "exec", "compile", "input", "breakpoint", "help", "exit", "quit",
        "copyright", "credits", "license", "globals", "locals", "vars", "memoryview",
        "setattr", "delattr", "__loader__", "__spec__", "__import__", "getattr", "hasattr", "print",
    }
    guvenli_builtins = {ad: getattr(_b, ad) for ad in dir(_b) if ad not in yasak_yerlesikler}
    guvenli_builtins.update(
        print=guvenli_print, __import__=guvenli_import, getattr=guvenli_getattr, hasattr=guvenli_hasattr
    )

    guvenli_globals = {"__builtins__": guvenli_builtins, "__name__": "__main__"}
    for mod_adi, takma in (("pandas", "pd"), ("numpy", "np")):
        try:
            modul = __import__(mod_adi)
        except ImportError:
            continue
        guvenli_globals[mod_adi] = modul
        guvenli_globals[takma] = modul
    for mod_adi in ("csv", "json"):
        guvenli_globals[mod_adi] = __import__(mod_adi)
    sade_hata = None
    sys.addaudithook(olay_kancasi)
    try:
        if hazirlik_kodu:  # hazırlık kodu (prelude): yardımcı modülleri yalnızca bu aşamada import edebilir
            ek_izinli.update(hazirlik_modulleri)
            exec(compile(hazirlik_kodu, "<prelude>", "exec"), guvenli_globals)
            ek_izinli.clear()
        exec(compile(hedef_kod, "<sandbox>", "exec"), guvenli_globals)
    except SystemExit:
        raise
    except BaseException as hata:
        sade_hata = hata
    if sade_hata is not None:
        iz = sade_hata.__traceback__
        while iz is not None and iz.tb_frame.f_code.co_filename not in ("<sandbox>", "<prelude>"):
            iz = iz.tb_next
        sys.stderr.write("".join(traceback.format_exception(type(sade_hata), sade_hata, iz)))
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    baslat()"""


# Varsayılan izin listesi ve hazırlık kodu: settings.py (CodeConfig).
PRELUDE_MODULES = frozenset({"code_helpers"})
SANDBOX_MESSAGE_KEYS = (
    "sandbox.blocked", "sandbox.file_access", "sandbox.write_code_mode", "sandbox.outside_workdir",
    "sandbox.dir_access", "sandbox.output_limit", "sandbox.module", "sandbox.private_attr",
)
PRELUDE_HELPERS = ("get_definition", "outline", "read_file", "search", "find_usages")


CODE_LANGS = frozenset({"python", "py", "python3", "tool_code"})
_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,})[ \t]*([\w+.-]*)[^\n`]*$")


def _fenced_blocks(text: str) -> list[tuple[str, str]]:
    lines = (text or "").splitlines()
    blocks: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        opening = _FENCE_OPEN.match(lines[i])
        if not opening:
            i += 1
            continue
        fence, lang = opening.group(1), opening.group(2).lower()
        closing = re.compile(r"^[ \t]*`{%d,}[ \t]*$" % len(fence))
        body: list[str] = []
        j = i + 1
        while j < len(lines) and not closing.match(lines[j]):
            body.append(lines[j])
            j += 1
        if j >= len(lines):
            break
        blocks.append((lang, "\n".join(body)))
        i = j + 1
    return blocks


def python_blocks(text: str) -> list[str]:
    blocks = _fenced_blocks(text)
    tagged = [textwrap.dedent(code).strip() for lang, code in blocks if lang in CODE_LANGS]
    tagged = [code for code in tagged if code]
    if tagged:
        return tagged
    if len(blocks) == 1 and blocks[0][0] == "":
        code = textwrap.dedent(blocks[0][1]).strip()
        try:
            ast.parse(code)
        except SyntaxError:
            return []
        return [code] if code else []
    return []


def has_code_block(text: str) -> bool:
    return bool(python_blocks(text))


def extract_and_prepare_code(code_string: str, timeout_seconds: int = 5, prelude: str = "") -> dict:
    blocks = python_blocks(code_string)
    if not blocks:
        return {
            "success": False,
            "output": t("code.no_block"),
        }

    code_to_run = "\n\n".join(blocks)
    try:
        ast.parse(code_to_run)
    except SyntaxError as err:
        return {"success": False, "output": t("code.syntax", error=err.msg, line=err.lineno)}

    return {"success": True, "code": code_to_run.strip(), "prelude": (prelude or "").strip(),
            "blocks": len(blocks), "timeout_seconds": timeout_seconds}


def run_code(code: str, timeout_seconds: int = 10, python: str | None = None, project_dir: str | None = None,
             prelude: str = "", allowed_imports: frozenset | set | None = None) -> dict:
    """Yalnızca kod: girdi/çıktı dosyası yok, dosya yazma yok."""
    return run_sandboxed(code, python=python, timeout_seconds=timeout_seconds, file_ops=False,
                         project_dir=project_dir, mode="code", prelude=prelude, allowed_imports=allowed_imports)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(path: str) -> str:
    return os.path.basename(path).replace("/", "_").replace("\\", "_") or "input"


def _unique_target(folder: str, name: str) -> str:
    target = os.path.join(folder, name)
    stem, ext = os.path.splitext(name)
    counter = 1
    while os.path.exists(target):
        target = os.path.join(folder, f"{stem}_{counter}{ext}")
        counter += 1
    return target


def run_sandboxed(
    code: str,
    input_files: list[str] | None = None,
    output_dir: str | None = None,
    python: str | None = None,
    timeout_seconds: int = 10,
    max_input_mb: int = 50,
    max_output_mb: int | None = None,
    file_ops: bool = True,
    project_dir: str | None = None,
    mode: Literal["code", "files"] = "files",
    prelude: str = "",
    allowed_imports: frozenset | set | None = None,
) -> dict:
    """Kodu ayrı bir Python sürecinde, kısıtlarla çalıştırır. {"success", "output", "files"} döndürür.

    input_files : çalışma klasörüne kopyalanan girdi dosyaları (mode="files")
    output_dir  : üretilen/değişen dosyaların kopyalanacağı klasör
    project_dir : verilirse salt okunur kök (code_helpers yardımcıları için); verilmezse proje görünmez
    prelude     : model kodundan önce ayrı aşamada çalışan güvenilir hazırlık kodu
    """
    python_exec = python or sys.executable
    code_only = mode == "code"
    inputs = [] if code_only else (list(input_files) if (file_ops and input_files) else [])
    collect = False if code_only else bool(file_ops and output_dir)
    fsize_mb = 0 if code_only else (max_output_mb if max_output_mb is not None else max_input_mb)
    if collect:
        os.makedirs(output_dir, exist_ok=True)

    child_env = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PATH": os.path.dirname(os.path.realpath(python_exec)) if python else os.environ.get("PATH", ""),
        "ZINCIR_LANG": current_language(),  # code_helpers çıktılarının dili
    }
    if python:
        child_env["VIRTUAL_ENV"] = os.path.dirname(os.path.dirname(os.path.realpath(python_exec)))
    # Proje klasörü yalnızca açıkça verilirse okunabilir kök olur. Verilmezse model kodu yalnızca geçici
    # çalışma klasörünü ve Python kurulumunu görebilir.
    project_dir = os.path.realpath(project_dir) if project_dir else None
    if project_dir:
        child_env["ZINCIR_PROJECT_DIR"] = project_dir
    if os.name == "nt":
        for name in ("SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP"):
            if os.environ.get(name):
                child_env[name] = os.environ[name]

    try:
        with tempfile.TemporaryDirectory(prefix="zincir_sandbox_") as workdir:
            input_hashes: dict[str, str] = {}
            seen: dict[str, int] = {}
            for path in inputs:
                if not os.path.isfile(path) or os.path.islink(path):
                    continue
                if os.path.getsize(path) / (1024 * 1024) > max_input_mb:
                    return {"success": False, "files": [],
                            "output": t("code.input_too_large", limit=max_input_mb, name=os.path.basename(path))}
                base = _safe_name(path)
                seen[base] = seen.get(base, 0) + 1
                name = base if seen[base] == 1 else f"{seen[base]}_{base}"
                target = os.path.join(workdir, name)
                shutil.copy2(path, target)
                input_hashes[name] = _sha256_file(target)

            payload = json.dumps({
                "code": code,
                "mode": mode,
                "cpu_seconds": timeout_seconds,
                "fsize_mb": fsize_mb,
                "project_dir": project_dir,
                "helpers_dir": os.path.dirname(os.path.abspath(__file__)),
                "messages": {key: template(key) for key in SANDBOX_MESSAGE_KEYS},
                "prelude": prelude or "",
                "prelude_modules": sorted(PRELUDE_MODULES),
                "allowed_imports": sorted(allowed_imports if allowed_imports is not None else DEFAULT_ALLOWED_IMPORTS),
            })
            result = subprocess.run(
                [python_exec, "-I", "-c", SANDBOX_RUNNER_CODE],
                input=payload, capture_output=True, encoding="utf-8", errors="replace",
                timeout=timeout_seconds, cwd=workdir, env=child_env,
            )
            if result.returncode != 0:
                return {"success": False, "files": [], "output": (result.stderr or result.stdout)[:50_000].strip()}
            produced: list[str] = []
            if collect:
                for name in sorted(os.listdir(workdir)):
                    source = os.path.join(workdir, name)
                    if not os.path.isfile(source) or os.path.islink(source):
                        continue
                    if input_hashes.get(name) == _sha256_file(source):
                        continue  # değişmemiş girdi dosyası
                    target = _unique_target(output_dir, name)
                    shutil.copy2(source, target)
                    produced.append(target)
            return {"success": True, "output": result.stdout[:50_000].strip(), "files": produced}
    except subprocess.TimeoutExpired:
        return {"success": False, "files": [], "output": t("code.timeout", seconds=timeout_seconds)}
    except Exception as exc:
        return {"success": False, "files": [], "output": t("code.system_error", error=exc)}
