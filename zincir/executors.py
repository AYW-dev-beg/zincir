"""Model kodunu çalıştıran takılabilir çalıştırıcılar.

    from zincir import new_session
    from zincir.executors import DockerExecutor, LocalExecutor

    s = new_session(..., code_policy="always", executor=DockerExecutor(image="zincir-sandbox:latest"))

LocalExecutor  : aynı makinede, ayrı bir Python sürecinde (audit hook + yerleşik kısıtlamaları + rlimit).
                 Kazaları önler; kararlı bir saldırgana karşı GÜVENLİK SINIRI DEĞİLDİR (bkz. SECURITY.md).
DockerExecutor : her kod, kullanılıp atılan bir container'da: ağ kapalı, salt okunur kök, root olmayan
                 kullanıcı, tüm yetkiler kaldırılmış, bellek/CPU/süreç/süre sınırlı. Docker'ı zincir kurmaz;
                 bulunamazsa kod çalıştırılmaz ve açık bir hata döner.

Kendi çalıştırıcınızı yazmak için Executor protokolünü uygulayın (name + run).
Bu modülün özel alt modülü sandbox.py.dir (yerel sandbox ve kod ayıklama).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import Sequence

from .i18n import current_language, t
from . import sandbox
from .interfaces import Executor

MAX_OUTPUT_CHARS = 50_000
HELPERS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_helpers.py")


@dataclass
class ExecutionResult:
    success: bool
    output: str = ""  # stdout (başarılı) ya da hata metni/stderr (başarısız)
    files: list[str] = field(default_factory=list)  # output_dir'e kopyalanan, üretilen/değişen dosyalar
    error: str | None = None
    duration: float = 0.0
    executor: str = ""


class LocalExecutor:
    """Bugünkü yerel sandbox (sandbox.run_sandboxed).

    project_dir : verilirse salt okunur kök olur ve code_helpers yardımcıları (get_definition, outline, search...)
                  o klasörü tarar. Verilmezse (varsayılan) model kodu proje dosyalarını göremez.
                  Sır dosyaları (.env, *.pem, .git/, .ssh/ ...) proje klasöründe bile engellenir.
    python      : başka bir yorumlayıcı (ör. sanal ortam) kullanmak için tam yol.
    """
    name = "local"

    def __init__(
        self,
        project_dir: str | None = None,
        python: str | None = None,
        max_input_mb: int = 50,
        allowed_imports: Sequence[str] | None = None,
    ):
        self.project_dir = os.path.realpath(project_dir) if project_dir else None
        self.allowed_imports = frozenset(allowed_imports) if allowed_imports is not None else sandbox.DEFAULT_ALLOWED_IMPORTS
        self.python = python
        self.max_input_mb = max_input_mb

    def run(self, code, *, timeout=10, input_files=None, output_dir=None, prelude="") -> ExecutionResult:
        started = time.perf_counter()
        raw = sandbox.run_sandboxed(
            code,
            input_files=list(input_files or []),
            output_dir=output_dir,
            python=self.python,
            timeout_seconds=int(timeout),
            max_input_mb=self.max_input_mb,
            project_dir=self.project_dir,
            mode="files",
            prelude=prelude,
            allowed_imports=self.allowed_imports,
        )
        success = bool(raw.get("success"))
        output = str(raw.get("output", ""))
        return ExecutionResult(
            success=success, output=output, files=list(raw.get("files") or []),
            error=None if success else output, duration=time.perf_counter() - started, executor=self.name,
        )


class DockerExecutor:
    """Her kod için `docker run --rm` ile yeni bir container.

    image       : Python içeren imaj. pandas/numpy gerekiyorsa kendi imajınızı kurun (SECURITY.md'de örnek).
                  İmaj yerelde yoksa çekilmez (--pull=never); önce `prepare()` ya da `docker pull <imaj>`.
    project_dir : verilirse /project olarak SALT OKUNUR bağlanır (code_helpers yardımcıları için). Sır dosyaları
                  container'da da görünür; hassas dosya içeren klasörleri bağlamayın.
    network     : False (varsayılan) -> --network none.
    memory/cpus/pids: kaynak sınırları. runtime: ör. "runsc" (gVisor) daha güçlü çekirdek yalıtımı için.
    docker      : docker komutunun yolu (podman uyumlu CLI da verilebilir).
    """
    name = "docker"

    def __init__(
        self,
        image: str = "python:3.12-slim",
        *,
        project_dir: str | None = None,
        network: bool = False,
        memory: str = "512m",
        cpus: float = 1.0,
        pids: int = 64,
        user: str = "65534:65534",
        runtime: str | None = None,
        tmp_size: str = "64m",
        docker: str = "docker",
        extra_args: Sequence[str] = (),
    ):
        self.image = image
        self.project_dir = os.path.realpath(project_dir) if project_dir else None
        self.network = network
        self.memory, self.cpus, self.pids, self.user = memory, cpus, pids, user
        self.runtime, self.tmp_size, self.docker = runtime, tmp_size, docker
        self.extra_args = list(extra_args)

    # ── kurulum ──
    def docker_path(self) -> str | None:
        return shutil.which(self.docker)

    def check(self) -> None:
        """Docker erişilebilir mi ve imaj yerelde var mı; değilse RuntimeError."""
        path = self.docker_path()
        if not path:
            raise RuntimeError(t("docker.missing", docker=self.docker))
        probe = subprocess.run([path, "image", "inspect", self.image], capture_output=True, timeout=30)
        if probe.returncode != 0:
            raise RuntimeError(t("docker.no_image", image=self.image))

    def prepare(self, timeout: float = 600) -> None:
        """İmajı çeker (ağ gerekir; container'ın kendisi yine ağsız çalışır)."""
        path = self.docker_path()
        if not path:
            raise RuntimeError(t("docker.missing", docker=self.docker))
        subprocess.run([path, "pull", self.image], check=True, timeout=timeout)

    # ── çalıştırma ──
    def command(self, workdir: str, container_name: str) -> list[str]:
        """Container'ı başlatan komut (kod stdin'den okunur). Test ve denetim için ayrı tutulur."""
        cmd = [
            self.docker_path() or self.docker, "run", "--rm", "-i",
            "--name", container_name, "--label", "zincir.executor=1",
            "--pull=never",
            "--read-only",
            "--tmpfs", f"/tmp:rw,noexec,nosuid,size={self.tmp_size}",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(self.pids),
            "--memory", self.memory, "--memory-swap", self.memory,
            "--cpus", str(self.cpus),
            "--user", self.user,
            "--workdir", "/work",
            "-v", f"{workdir}:/work:rw",
            "-v", f"{HELPERS_FILE}:/opt/zincir/code_helpers.py:ro",
            "-e", "PYTHONPATH=/opt/zincir",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "PYTHONUNBUFFERED=1",
            "-e", "PYTHONIOENCODING=utf-8",
            "-e", "HOME=/tmp",
            "-e", f"ZINCIR_LANG={current_language()}",
        ]
        if not self.network:
            cmd += ["--network", "none"]
        if self.runtime:
            cmd += ["--runtime", self.runtime]
        if self.project_dir:
            cmd += ["-v", f"{self.project_dir}:/project:ro", "-e", "ZINCIR_PROJECT_DIR=/project"]
        cmd += self.extra_args
        cmd += [self.image, "python", "-u", "-"]
        return cmd

    def run(self, code, *, timeout=10, input_files=None, output_dir=None, prelude="") -> ExecutionResult:
        started = time.perf_counter()
        path = self.docker_path()
        if prelude:  # container sınırdır; hazırlık kodu doğrudan önüne eklenir
            code = f"{prelude}\n{code}"
        if not path:
            message = t("docker.missing_not_run", docker=self.docker)
            return ExecutionResult(False, message, error=message, executor=self.name)

        name = f"zincir-exec-{uuid.uuid4().hex[:12]}"
        with tempfile.TemporaryDirectory(prefix="zincir_docker_") as workdir:
            os.chmod(workdir, 0o777)  # root olmayan container kullanıcısı yazabilsin
            before = _copy_inputs(input_files, workdir)
            try:
                proc = subprocess.run(
                    self.command(workdir, name), input=code, capture_output=True, timeout=timeout,
                    encoding="utf-8", errors="replace",  # Windows'un yerel kodlaması (cp1254) değil: container UTF-8 okur
                )
            except subprocess.TimeoutExpired:
                subprocess.run([path, "kill", name], capture_output=True, timeout=30)
                message = t("code.timeout", seconds=timeout)
                return ExecutionResult(False, message, error=message, duration=time.perf_counter() - started,
                                       executor=self.name)
            except OSError as err:
                message = t("docker.failed", error=err)
                return ExecutionResult(False, message, error=message, executor=self.name)

            duration = time.perf_counter() - started
            if proc.returncode == 0:
                files = _collect_outputs(workdir, before, output_dir)
                return ExecutionResult(True, proc.stdout[:MAX_OUTPUT_CHARS].strip(), files=files,
                                       duration=duration, executor=self.name)
            stderr = (proc.stderr or proc.stdout or "")[:MAX_OUTPUT_CHARS].strip()
            if "No such image" in stderr or "pull access denied" in stderr or "Unable to find image" in stderr:
                stderr = t("docker.no_image", image=self.image) + "\n" + stderr
            elif proc.returncode == 137:
                stderr = t("docker.oom", limit=self.memory) + "\n" + stderr
            return ExecutionResult(False, stderr, error=stderr, duration=duration, executor=self.name)


def _copy_inputs(input_files, workdir: str) -> dict[str, float]:
    """Girdi dosyalarını çalışma klasörüne kopyalar; (ad -> mtime) anlık görüntüsü döndürür."""
    for path in input_files or []:
        if os.path.isfile(path) and not os.path.islink(path):
            shutil.copy2(path, os.path.join(workdir, os.path.basename(path)))
    return {name: os.path.getmtime(os.path.join(workdir, name)) for name in os.listdir(workdir)}


def _collect_outputs(workdir: str, before: dict[str, float], output_dir: str | None) -> list[str]:
    if not output_dir:
        return []
    os.makedirs(output_dir, exist_ok=True)
    produced = []
    for name in sorted(os.listdir(workdir)):
        source = os.path.join(workdir, name)
        if not os.path.isfile(source) or os.path.islink(source):
            continue
        if name in before and os.path.getmtime(source) == before[name]:
            continue
        target = os.path.join(output_dir, name)
        stem, ext = os.path.splitext(name)
        counter = 1
        while os.path.exists(target):
            target = os.path.join(output_dir, f"{stem}_{counter}{ext}")
            counter += 1
        shutil.copy2(source, target)
        produced.append(target)
    return produced


def executor_from_config(code) -> Executor:
    """cfg.code'dan çalıştırıcı: executor = "local" | "docker" ("auto" seçimi engine'dedir)."""
    kind = str(code.executor or "local").strip().lower()
    if kind == "local":
        return LocalExecutor(project_dir=code.project_dir, allowed_imports=code.allowed_imports)
    if kind == "docker":
        return DockerExecutor(image=code.docker_image, project_dir=code.project_dir)
    raise ValueError(t("code.unknown_executor", kind=kind))


__all__ = ["Executor", "ExecutionResult", "LocalExecutor", "DockerExecutor", "executor_from_config"]
