"""Model kodunun politika ve sandbox ile çalıştırılması."""
from __future__ import annotations

import pytest

from zincir import send
from zincir import sandbox

CODE_REPLY = "Hesaplıyorum:\n```python\nprint(2 + 2)\n```"


def test_library_default_policy_never_runs_code(make_session):
    s = make_session(CODE_REPLY)
    r = send(s, "2+2?", use_rag=False)
    assert len(r.code_runs) == 1
    run = r.code_runs[0]
    assert run.attempt == 1 and not run.approved and run.success is None
    assert run.code == "print(2 + 2)"


def test_callable_policy_receives_code_and_attempt(make_session):
    seen = []
    s = make_session(CODE_REPLY, code_policy=lambda code, attempt: seen.append((code, attempt)) or False)
    send(s, "2+2?", use_rag=False)
    assert seen == [("print(2 + 2)", 1)]


def test_always_policy_runs_in_sandbox(make_session):
    s = make_session(CODE_REPLY, code_policy="always")
    r = send(s, "2+2?", use_rag=False)
    run = r.code_runs[0]
    assert run.approved and run.success is True and run.output == "4"
    # sonuç bağlama sistem notu olarak girer
    last = s.assistant.memory.messages_history[-1]
    assert (last.role, last.text, last.meta["kind"]) == ("system", "Çalıştırılan kod sonucu: 4", "code_result")


def test_failed_code_asks_model_for_fix(make_session, fake):
    bad = "```python\nprint(1 / 0)\n```"  # denetimden geçer, çalışırken hata verir
    s = make_session(bad, "düzeltme önerim yok", code_policy="always")
    r = send(s, "x", use_rag=False)
    assert [c.attempt for c in r.code_runs] == [1, 2]
    assert r.code_runs[0].success is False and "ZeroDivisionError" in r.code_runs[0].output
    assert r.code_runs[1].code == "" and r.code_runs[1].source_text == "düzeltme önerim yok"
    assert fake.calls[1].options.temperature == 0.3  # AUX_TEMPERATURE


@pytest.mark.parametrize(
    "code, fragment",
    [
        ("import os", "yasaklı"),
        ("open('/etc/passwd').read()", "Yetkisiz"),
        ("().__class__", None),  # özel öznitelik getattr dışında ENGELLENMİYOR: bilinen sınır (SECURITY.md)
    ],
)
def test_sandbox_known_behaviour(code, fragment):
    result = sandbox.run_code(code)
    if fragment is None:
        assert result["success"] is True
    else:
        assert result["success"] is False and fragment in result["output"]


def test_python_blocks_extraction():
    assert sandbox.python_blocks("```python\na=1\n```\n```bash\nls\n```") == ["a=1"]
    assert sandbox.python_blocks("```\nx = 1\n```") == ["x = 1"]  # etiketsiz tek blok, geçerli Python
    assert sandbox.python_blocks("```\nbu python değil\n```") == []


@pytest.mark.parametrize("output, success", [
    ("Error rate: 5%", True), ("custom exception: 0 kayıt", True), ("Error: dosya yok", False),
])
def test_only_reported_errors_ask_for_fix(make_session, output, success):
    s = make_session(f"```python\nprint({output!r})\n```", "düzeltme yok", code_policy="always")
    r = send(s, "x", use_rag=False)
    assert r.code_runs[0].success is success and len(r.code_runs) == (1 if success else 2)
