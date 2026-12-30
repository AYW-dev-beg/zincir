"""README'deki Python örnekleri sahte sağlayıcıyla sırayla çalışır (belge koddan kopmasın)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import zincir.embeddings
from zincir.providers import PROVIDER_FACTORIES
from zincir.testing import FakeProvider, HashEmbedder, use_fake_provider

README = Path(__file__).resolve().parent.parent / "README.md"
BLOCK = re.compile(r"(<!-- çalıştırma -->\n)?```python\n(.*?)```", re.S)


def test_readme_examples_run(monkeypatch, tmp_path):
    (tmp_path / "belgeler").mkdir()
    (tmp_path / "belgeler" / "iade.md").write_text("# İade\n\nİade süresi 14 gündür.", encoding="utf-8")
    monkeypatch.setattr(zincir.embeddings, "OpenAIEmbedder", HashEmbedder)
    blocks = BLOCK.findall(README.read_text(encoding="utf-8"))
    assert len(blocks) > 12
    namespace: dict = {}
    real = PROVIDER_FACTORIES["openai"]
    with use_fake_provider(FakeProvider(), name="openai"):
        for index, (skip, code) in enumerate(blocks):
            program = compile(code, f"README örnek {index + 1}", "exec")
            if not skip:
                exec(program, namespace)
    assert PROVIDER_FACTORIES["openai"] is real


def test_llms_txt_examples_run():
    """Yapay zekâ asistanına verilen dosya: yanlış bir örnek, yazdırılan her programa geçer."""
    text = (README.parent / "llms.txt").read_text(encoding="utf-8")
    blocks = re.findall(r"(<!-- skip -->\n)?```python\n(.*?)```", text, re.S)
    assert len(blocks) > 10
    namespace: dict = {}
    with use_fake_provider(FakeProvider(), name="openai"):
        for index, (skip, code) in enumerate(blocks):
            program = compile(code, f"llms.txt block {index + 1}", "exec")
            if not skip:
                exec(program, namespace)


@pytest.mark.parametrize("name", ["README.md", "llms.txt"])
def test_links_exist(name):
    text = (README.parent / name).read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^#)][^)]*)\)", text):
        # README PyPI'da da görünür: depo dosyalarına tam adresle bağlanır, dosya burada var mı diye bakılır
        path = re.sub(r"^https://github\.com/AYW-dev-beg/zincir/(blob|tree|raw)/main/", "", target)
        assert path != target, f"göreli ya da dış bağlantı: {target}"
        assert (README.parent / path).exists(), target
