"""Çalıştırıcılar: yerel sandbox, Docker (komut ve akış; gerçek Docker gerekmez), oturuma bağlanma."""
from __future__ import annotations

import os
import subprocess

import pytest

from zincir import send
from zincir import executors as ex
from zincir.settings import make_config
from zincir.executors import DockerExecutor, ExecutionResult, Executor, LocalExecutor

CODE_REPLY = "```python\nprint(6 * 7)\n```"


# ── LocalExecutor ──
def test_local_runs_code():
    r = LocalExecutor().run("print('merhaba')")
    assert r.success and r.output == "merhaba" and r.executor == "local" and r.duration > 0
    assert isinstance(LocalExecutor(), Executor)


def test_local_project_dir_is_opt_in(tmp_path):
    project = tmp_path / "proje"
    project.mkdir()
    (project / "islem.py").write_text("def topla(a, b):\n    return a + b\n", encoding="utf-8")
    prelude = "from code_helpers import *"
    assert "Python tanımı bulunamadı" in LocalExecutor().run("print(outline())", prelude=prelude).output
    assert "def topla(a, b)" in LocalExecutor(project_dir=str(project)).run("print(outline())", prelude=prelude).output


@pytest.mark.parametrize("secret", [".env", ".env.production", "server.pem", "id_ed25519", ".git/config"])
def test_local_blocks_secret_files_even_in_project(tmp_path, secret):
    path = tmp_path / secret
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("GIZLI=1", encoding="utf-8")
    r = LocalExecutor(project_dir=str(tmp_path)).run(f"print(open({str(path)!r}).read())")
    assert not r.success and "Yetkisiz" in r.output


def test_local_project_file_readable(tmp_path):
    (tmp_path / "veri.txt").write_text("okunur", encoding="utf-8")
    r = LocalExecutor(project_dir=str(tmp_path)).run(f"print(open({str(tmp_path / 'veri.txt')!r}).read())")
    assert r.success and r.output == "okunur"


def test_local_input_and_output_files(tmp_path):
    source = tmp_path / "girdi.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    out = tmp_path / "cikti"
    code = "import csv\nrows = list(csv.reader(open('girdi.csv')))\nopen('sonuc.txt', 'w').write(str(len(rows)))"
    r = LocalExecutor().run(code, input_files=[str(source)], output_dir=str(out))
    assert r.success and [os.path.basename(f) for f in r.files] == ["sonuc.txt"]
    assert (out / "sonuc.txt").read_text() == "2"


def test_local_timeout():
    r = LocalExecutor().run("while True:\n    pass", timeout=1)
    assert not r.success and "zaman aşımı" in r.output


# ── DockerExecutor (Docker gerekmez: komut ve akış sahte subprocess ile denetlenir) ──
def test_docker_command_is_locked_down(tmp_path, monkeypatch):
    monkeypatch.setattr(ex.shutil, "which", lambda name: "/usr/bin/docker")
    d = DockerExecutor(image="img:1", project_dir=str(tmp_path), runtime="runsc")
    cmd = d.command("/tmp/w", "zincir-exec-x")
    joined = " ".join(cmd)
    for flag in ("--rm", "--read-only", "--pull=never", "--network none", "--cap-drop ALL",
                 "--security-opt no-new-privileges", "--pids-limit 64", "--memory 512m", "--memory-swap 512m",
                 "--user 65534:65534", "--runtime runsc", "-v /tmp/w:/work:rw"):
        assert flag in joined, flag
    assert f"{tmp_path}:/project:ro" in joined and "ZINCIR_PROJECT_DIR=/project" in joined
    assert cmd[-4:] == ["img:1", "python", "-u", "-"]
    assert "--network" not in DockerExecutor(network=True).command("/w", "n")


def test_docker_missing_is_clear_error(monkeypatch):
    monkeypatch.setattr(ex.shutil, "which", lambda name: None)
    r = DockerExecutor().run("print(1)")
    assert not r.success and "Docker bulunamadı" in r.output
    with pytest.raises(RuntimeError, match="Docker bulunamadı"):
        DockerExecutor().check()


class FakeDocker:
    """subprocess.run yerine: docker run komutunu kaydeder, /work'e dosya yazar, sonucu taklit eder."""

    def __init__(self, returncode=0, stdout="42\n", stderr="", write=None, timeout=False):
        self.returncode, self.stdout, self.stderr, self.write, self.timeout = returncode, stdout, stderr, write, timeout
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        if cmd[1] == "kill":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
        workdir = cmd[cmd.index("-v") + 1].split(":/work")[0]
        for name, content in (self.write or {}).items():
            with open(os.path.join(workdir, name), "w") as fh:
                fh.write(content)
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


@pytest.fixture
def fake_docker(monkeypatch):
    monkeypatch.setattr(ex.shutil, "which", lambda name: "/usr/bin/docker")

    def install(**kwargs):
        fake = FakeDocker(**kwargs)
        monkeypatch.setattr(ex.subprocess, "run", fake)
        return fake

    return install


def test_docker_run_success_and_outputs(fake_docker, tmp_path):
    fake = fake_docker(write={"rapor.txt": "ok"})
    source = tmp_path / "girdi.txt"
    source.write_text("x")
    r = DockerExecutor().run("print(42)", input_files=[str(source)], output_dir=str(tmp_path / "out"))
    cmd, kwargs = fake.calls[0]
    assert kwargs["input"] == "print(42)" and kwargs["timeout"] == 10
    assert r.success and r.output == "42" and r.executor == "docker"
    assert [os.path.basename(f) for f in r.files] == ["rapor.txt"]  # girdi dosyası değişmediği için alınmaz


def test_docker_timeout_kills_container(fake_docker):
    fake = fake_docker(timeout=True)
    r = DockerExecutor().run("while True: pass", timeout=2)
    assert not r.success and "zaman aşımı" in r.output
    run_cmd, kill_cmd = fake.calls[0][0], fake.calls[1][0]
    assert kill_cmd[1:] == ["kill", run_cmd[run_cmd.index("--name") + 1]]


def test_docker_missing_image_hint(fake_docker):
    fake_docker(returncode=125, stdout="", stderr="Unable to find image 'x' locally")
    r = DockerExecutor(image="x").run("print(1)")
    assert not r.success and "docker pull x" in r.output


def test_docker_oom_hint(fake_docker):
    fake_docker(returncode=137, stdout="", stderr="")
    assert "bellek sınırını" in DockerExecutor().run("x").output


# ── oturuma bağlanma ──
class RecordingExecutor:
    name = "kayit"

    def __init__(self):
        self.codes = []

    def run(self, code, *, timeout=10, input_files=None, output_dir=None, prelude=""):
        self.codes.append((code, timeout, prelude))
        return ExecutionResult(True, "sahte çıktı", executor=self.name)


def test_session_uses_given_executor(make_session):
    rec = RecordingExecutor()
    s = make_session(CODE_REPLY, code_policy="always", executor=rec)
    r = send(s, "x", use_rag=False)
    assert r.code_runs[0].output == "sahte çıktı" and r.code_runs[0].executor == "kayit"
    code, timeout, prelude = rec.codes[0]
    assert code == "print(6 * 7)" and "from code_helpers import *" in prelude and timeout == 10.0


def test_executor_from_config(fake, fake_docker):
    fake_docker(stdout="42\n")
    fake._queue.append(CODE_REPLY)
    from zincir import new_session

    cfg = make_config(env=False, code={"executor": "docker", "docker_image": "benim/imaj", "timeout": 3})
    s = new_session("fake", "m", config=cfg, code_policy="always")
    r = send(s, "x", use_rag=False)
    assert r.code_runs[0].executor == "docker" and r.code_runs[0].output == "42"


def test_unknown_executor_setting_does_not_crash(fake):
    fake._queue.append(CODE_REPLY)
    from zincir import new_session

    s = new_session("fake", "m", config=make_config(env=False, code={"executor": "uzay"}), code_policy="always")
    r = send(s, "x", use_rag=False)
    assert r.ok and r.code_runs[0].success is False
    assert any("code.executor" in w for w in r.warnings)


def test_prelude_works_without_bytecode_cache(tmp_path, monkeypatch):
    """Önbellek yokken (temiz kurulum, PYTHONDONTWRITEBYTECODE) Python'un .pyc yazma denemesi kodu düşürmemeli."""
    import shutil
    from pathlib import Path

    import zincir
    from zincir import sandbox

    shutil.copy(Path(zincir.__file__).with_name("code_helpers.py"), tmp_path)
    monkeypatch.setattr(sandbox, "__file__", str(tmp_path / "sandbox.py"))
    result = LocalExecutor().run("print(2 + 2)", prelude="from code_helpers import *")
    assert result.success and result.output.strip() == "4"


def test_output_encoding_does_not_depend_on_system(fake_docker):
    """Windows'ta yerel kodlama cp1254: Türkçe harf container'da bozulur, emoji yerelde hata verirdi."""
    assert LocalExecutor().run("print('ığş 🎉')").output == "ığş 🎉"
    fake = fake_docker()
    DockerExecutor().run("print('ığş 🎉')")
    cmd, kwargs = fake.calls[0]
    assert kwargs["encoding"] == "utf-8" and "PYTHONIOENCODING=utf-8" in cmd
