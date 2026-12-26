import ast
import pathlib
import string

import pytest

import zincir
from zincir import new_session, send
from zincir.i18n_messages import MESSAGES
from zincir.prompts import PROMPTS, _extra, get_prompt, register_prompts


@pytest.fixture(autouse=True)
def _clean_overrides():
    yield
    _extra.clear()


def test_prompts_have_both_languages_and_same_placeholders():
    formatter = string.Formatter()
    for key, entry in PROMPTS.items():
        assert set(entry) == {"tr", "en"}, key
        fields = [{f for _, f, _, _ in formatter.parse(text) if f} for text in entry.values()]
        assert fields[0] == fields[1], key


def test_every_used_prompt_key_exists():
    root = pathlib.Path(zincir.__file__).parent
    missing = set()
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "get_prompt" and node.args
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                if node.args[0].value not in PROMPTS:
                    missing.add((path.name, node.args[0].value))
    assert not missing


def test_prompts_not_in_user_message_catalog():
    assert not [key for key in MESSAGES if key.startswith("prompt.")]


def test_get_prompt_language_and_placeholders():
    assert get_prompt("continue", lang="tr") == "Devam et."
    assert get_prompt("continue", lang="en") == "Continue."
    assert get_prompt("rag_source", lang="tr", source="a.md") == "kaynak: a.md"
    assert get_prompt("continue", lang="de") == "Continue."  # bilinmeyen dil İngilizceye düşer


def test_register_prompts_overrides_and_new_language():
    register_prompts("tr", {"summary": "Kısa özetle."})
    register_prompts("de", {"continue": "Weiter."})
    assert get_prompt("summary", lang="tr") == "Kısa özetle."
    assert get_prompt("summary", lang="en") == PROMPTS["summary"]["en"]
    assert get_prompt("continue", lang="de") == "Weiter."
    assert get_prompt("recovery", lang="de") == PROMPTS["recovery"]["en"]
    with pytest.raises(KeyError):
        register_prompts("tr", {"yok_boyle_bir_anahtar": "x"})


def test_registered_system_prompt_reaches_model(fake):
    register_prompts("tr", {"system_default": "Sen bir test asistanısın."})
    fake._queue.append("tamam")
    s = new_session("fake", "m", language="tr")
    send(s, "selam", use_rag=False)
    assert fake.calls[0].messages[0].text == "Sen bir test asistanısın."
