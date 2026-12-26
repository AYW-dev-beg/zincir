"""examples/ klasöründeki örnekler sahte sağlayıcıyla uçtan uca çalışıyor mu (ağ/anahtar gerekmez)."""
from __future__ import annotations

import py_compile
import runpy
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
CODE = "```python\nprint(sum(n for n in range(2, 101) if all(n % d for d in range(2, int(n ** 0.5) + 1))))\n```"


def smart_reply(call):
    last = call.messages[-1].text
    if "asal" in last:
        return CODE
    if call.options is not None and call.options.response_format is not None:
        return None  # FakeProvider şemaya uyan örnek JSON üretsin (auto_json)
    return "Örnek cevap (kaynak: kargo.md)."


@pytest.fixture
def example_env(fake, monkeypatch, tmp_path):
    fake.replies, fake._queue = smart_reply, None
    monkeypatch.setenv("ZINCIR_PROVIDER", "fake")
    monkeypatch.setenv("ZINCIR_MODEL", "demo")
    monkeypatch.setenv("ZINCIR_EMBEDDER", "hash")
    monkeypatch.setenv("ZINCIR_DATA_DIR", str(tmp_path / "veri"))
    monkeypatch.setattr(sys, "argv", ["ornek"])
    return fake


RUNNABLE = sorted(p.name for p in EXAMPLES.glob("[0-9][0-9]_*.py") if p.name != "09_fastapi_sse.py")


@pytest.mark.parametrize("name", RUNNABLE)
def test_example_runs(name, example_env, capsys):
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    out = capsys.readouterr().out
    assert out.strip(), "örnek hiçbir şey yazdırmadı"
    assert "Traceback" not in out


def test_examples_expected_output(example_env, capsys):
    runpy.run_path(str(EXAMPLES / "03_structured_output.py"), run_name="__main__")
    assert "Toplam:" in capsys.readouterr().out  # auto_json ile şemaya uyan cevap

    runpy.run_path(str(EXAMPLES / "08_code_execution.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "çalıştı | çalıştırıcı=local" in out and "çıktı: 1060" in out
    assert "trusted=False" in out


def test_fastapi_example_compiles():
    py_compile.compile(str(EXAMPLES / "09_fastapi_sse.py"), doraise=True)


def test_fastapi_example_streams(example_env):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    module = runpy.run_path(str(EXAMPLES / "09_fastapi_sse.py"))
    with TestClient(module["app"]) as client:
        body = client.get("/chat", params={"session_id": "a", "q": "Merhaba"}).text
    assert '"text"' in body and '"done": true' in body and '"ok": true' in body
    assert module["sessions"]["a"].cfg.trusted_input is False
