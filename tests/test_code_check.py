"""AST denetimi, prelude ayrımı, yetenek tabanlı onay, güven izleme ve code_executor="auto"."""
from __future__ import annotations

import builtins

import pytest

from zincir.messages import Message
from zincir import new_session, send
from zincir import executors as ex
from zincir.session import ChatSession
from zincir.code_check import check_code
from zincir.settings import make_config
from zincir.events import CodeProposed
from zincir.executors import LocalExecutor
from zincir.memory import ChatMemory
from zincir.sandbox import DEFAULT_ALLOWED_IMPORTS

ALLOWED = DEFAULT_ALLOWED_IMPORTS


def code_reply(code: str) -> str:
    return f"```python\n{code}\n```"


# ── statik denetim ──
@pytest.mark.parametrize("code, rule", [
    ("import socket", "import"),
    ("import code_helpers", "import"),  # yardımcı modül yalnızca prelude'da
    ("from os import path", "import"),
    ("from . import x", "relative_import"),
    ("().__class__.__base__", "private_attr"),
    ("x = []\nx._gizli", "private_attr"),
    ("getattr(object, ad)", "dynamic_getattr"),
    ("getattr(object, '__subclasses__')", "private_attr"),
    ("eval('1+1')", "forbidden_call"),
    ("exec('x=1')", "forbidden_call"),
    ("__builtins__", "dunder_name"),
    ("async def f():\n    pass", "async"),
    ("def f(:\n", "syntax"),
])
def test_violations(code, rule):
    report = check_code(code, ALLOWED)
    assert not report.ok and rule in {v.rule for v in report.violations}


def test_clean_code_passes_with_capabilities():
    code = (
        "import pandas as pd\nimport json\n"
        "df = pd.read_csv('girdi.csv')\ndf.to_csv('cikti.csv')\n"
        "veri = open('a.txt').read()\nopen('b.txt', 'w').write(veri)\n"
        "url = 'https://ornek.com'\nif __name__ == '__main__':\n    print(getattr(df, 'shape'))"
    )
    report = check_code(code, ALLOWED)
    assert report.ok, report.violations
    assert report.capabilities == {"file_read", "file_write", "network"}
    assert report.imports == {"pandas", "json"}


def test_feedback_lists_rules_and_helpers():
    report = check_code("import os", ALLOWED)
    text = report.feedback(["math"], ["ana_hat"])
    assert "satır 1: 'os' modülü izinli değil" in text and "İzinli modüller: math." in text and "ana_hat" in text


# ── prelude ayrımı (çalışma zamanı) ──
def test_prelude_helpers_available_but_module_not_importable():
    prelude = "from code_helpers import *"
    ok = LocalExecutor().run("print(callable(outline))", prelude=prelude)
    assert ok.success and ok.output == "True"
    blocked = LocalExecutor().run("import code_helpers", prelude=prelude)
    assert not blocked.success and "yasaklı" in blocked.output


def test_custom_allowed_imports():
    assert not LocalExecutor(allowed_imports=["math"]).run("import json").success
    assert LocalExecutor(allowed_imports=["math"]).run("import math\nprint(math.pi > 3)").output == "True"


# ── oturumda denetim ──
def test_rejected_code_goes_back_to_model(make_session, fake):
    s = make_session(code_reply("import os\nprint(os.listdir('.'))"), code_reply("print(2 + 2)"),
                     code_policy="always")
    r = send(s, "x", use_rag=False)
    first, second = r.code_runs
    assert first.blocked_by == "check" and not first.approved and "'os' modülü izinli değil" in first.output
    assert second.success and second.output == "4"
    note = [m for m in s.assistant.memory.messages_history if m.meta.get("kind") == "code_check"][0]
    assert "read_file" in note.text  # prelude yardımcıları önerilir
    assert "'os' modülü izinli değil" in fake.calls[1].messages[-2].text  # model reddi gördü


def test_private_attribute_escape_blocked_in_session(make_session):
    s = make_session(code_reply("print(().__class__.__base__.__subclasses__())"), "vazgeçtim", code_policy="always")
    r = send(s, "x", use_rag=False)
    assert r.code_runs[0].blocked_by == "check"


def test_code_check_can_be_disabled(fake):
    fake._queue.extend([code_reply("import socket"), "tamam"])
    s = new_session("fake", "m", config=make_config(env=False, code={"check": False}), code_policy="always")
    r = send(s, "x", use_rag=False)
    assert r.code_runs[0].blocked_by is None and "yasaklı" in r.code_runs[0].output  # çalışma zamanı yakaladı


def test_capabilities_in_event_and_run(make_session):
    s = make_session(code_reply("open('rapor.txt', 'w').write('x')"), code_policy="always")
    events = []
    r = send(s, "x", use_rag=False, on_event=events.append)
    [proposed] = [e for e in events if isinstance(e, CodeProposed)]
    assert proposed.capabilities == ("file_write",) and r.code_runs[0].capabilities == ["file_write"]


def test_capability_requires_approval_even_when_always(fake):
    fake._queue.append(code_reply("open('rapor.txt', 'w').write('x')"))
    cfg = make_config(env=False, code={"require_approval": ("file_write",)})
    s = new_session("fake", "m", config=cfg, code_policy="always")
    r = send(s, "x", use_rag=False)
    assert r.code_runs[0].blocked_by == "policy" and not r.code_runs[0].approved

    fake._queue.append(code_reply("print('okuma yok')"))
    assert send(s, "y", use_rag=False).code_runs[0].approved  # yetenek gerekmiyor -> always geçerli


def test_capability_approval_uses_terminal_in_cli(fake, monkeypatch):
    fake._queue.append(code_reply("open('r.txt', 'w').write('x')"))
    monkeypatch.setattr(builtins, "input", lambda prompt="": "e")
    cfg = make_config(env=False, code={"require_approval": ("file_write",)})
    s = ChatSession.create(provider="fake", model="m", code_policy="always", interactive=True, config=cfg)
    r = s.ask_with_rag_result("x", use_rag=False, stream_output=False)
    assert r.code_runs[0].approved


# ── güven izleme ──
def test_untrusted_input_taints_context_until_cleared(make_session):
    s = make_session("a", "b", "c")
    r1 = send(s, "web kullanıcısından", use_rag=False, trusted=False)
    assert not r1.trusted
    assert all(m.meta.get("untrusted") for m in s.assistant.memory.messages_history if m.role != "system")
    r2 = send(s, "geliştiriciden", use_rag=False)
    assert not r2.trusted  # bağlamda güvenilmeyen içerik var
    send(s, "/clear", allow_commands=True)
    assert send(s, "temiz", use_rag=False).trusted


def test_session_default_trusted_input(make_session):
    s = make_session("a", trusted_input=False)
    assert not send(s, "x", use_rag=False).trusted


def test_rag_context_is_untrusted_by_default(make_session, fake):
    class Engine:
        def hybrid_search(self, query, top_k):
            return [{"id": 1, "rank": 1, "text": "belge", "vector_score": 0.9}]

    s = make_session("a")
    s.engine = Engine()
    assert not send(s, "soru").trusted

    fake._queue.append("b")
    trusted_rag = new_session("fake", "m", config=make_config(env=False, rag={"trusted": True}))
    trusted_rag.engine = Engine()
    assert send(trusted_rag, "soru").trusted


def test_rag_without_relevant_results_stays_trusted(make_session):
    class Empty:
        def hybrid_search(self, query, top_k):
            return []

    s = make_session("a")
    s.engine = Empty()
    assert send(s, "soru").trusted


def test_summary_of_tainted_context_stays_tainted():
    mem = ChatMemory(system_prompt="S")
    for i in range(3):
        mem.add(Message.of("user", f"q{i}", meta={"untrusted": True} if i == 0 else {}))
        mem.add(Message.of("assistant", f"a{i}"))
    mem.total_token = 10 ** 6
    mem.summarize_and_reset(lambda msgs: "özet", "özetle")
    summary = [m for m in mem.messages_history if m.meta.get("kind") == "summary"][0]
    assert summary.meta.get("untrusted") is True


def test_taint_survives_resume(make_session):
    from zincir import open_session

    s = make_session("a", record=True)
    send(s, "x", use_rag=False, trusted=False)
    resumed = open_session(s.assistant.session_info()["id"], "fake", "fake-model")
    resumed.assistant.memory  # bağlam context.json'dan
    assert not resumed.assistant._context_trusted()


# ── code_executor="auto" ──
def _auto_session(fake, *replies):
    fake._queue.extend(replies)
    return new_session("fake", "m", config=make_config(env=False, code={"executor": "auto"}), code_policy="always")


def test_auto_trusted_turn_runs_locally(fake):
    s = _auto_session(fake, code_reply("print(6 * 7)"))
    r = send(s, "x", use_rag=False)
    assert r.code_runs[0].executor == "local" and r.code_runs[0].output == "42"


def test_auto_untrusted_without_docker_refuses(fake, monkeypatch):
    monkeypatch.setattr(ex.shutil, "which", lambda name: None)
    s = _auto_session(fake, code_reply("print(6 * 7)"))
    r = send(s, "x", use_rag=False, trusted=False)
    run = r.code_runs[0]
    assert run.blocked_by == "executor" and not run.approved
    assert any("Docker bulunamadı" in w for w in r.warnings)


def test_auto_untrusted_uses_docker(fake, monkeypatch):
    import subprocess

    monkeypatch.setattr(ex.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(ex.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "42\n", ""))
    s = _auto_session(fake, code_reply("print(6 * 7)"))
    r = send(s, "x", use_rag=False, trusted=False)
    assert r.code_runs[0].executor == "docker" and r.code_runs[0].output == "42"


def test_explicit_executor_wins_over_auto(fake):
    fake._queue.append(code_reply("print(1)"))
    cfg = make_config(env=False, code={"executor": "auto"})
    s = new_session("fake", "m", config=cfg, code_policy="always", executor=LocalExecutor())
    r = send(s, "x", use_rag=False, trusted=False)
    assert r.code_runs[0].executor == "local"  # geliştiricinin açık seçimi


def test_forbidden_calls_come_from_config(make_session):
    from zincir.settings import DEFAULT_FORBIDDEN_CALLS

    assert check_code("eval('1')", ALLOWED).violations and check_code("sorted([1])", ALLOWED).ok
    cfg = make_config(env=False, code={"forbidden_calls": DEFAULT_FORBIDDEN_CALLS | {"sorted"}, "max_fix_attempts": 0})
    s = make_session("```python\nprint(sorted([2, 1]))\n```", config=cfg, code_policy="always")
    run = send(s, "kod", use_rag=False).code_runs[0]
    assert run.blocked_by == "check" and "sorted" in run.output
