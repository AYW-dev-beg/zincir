"""Yapılandırılmış çıktı: şema dönüşümü, doğrulama, düzeltme döngüsü, adaptör eşlemeleri."""
from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Literal, Optional

import pytest

from zincir import batch, send
from zincir.providers import (
    OPENAI_COMPAT_SPECS,
    AnthropicProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderRequestError,
)
from zincir.events import StreamEnd
from zincir.settings import GenerationOptions, ResponseFormat
from zincir.messages import Message
from zincir.structured import SchemaValidationError, extract_json, to_spec
from zincir.testing import Reply


class Renk(enum.Enum):
    KIRMIZI = "kırmızı"
    MAVI = "mavi"


@dataclass
class Kalem:
    ad: str
    adet: int
    fiyat: float


@dataclass
class Fatura:
    """Fatura özeti."""
    firma: str
    kalemler: list[Kalem]
    para_birimi: Literal["TRY", "USD"]
    renk: Renk
    not_: Optional[str]


@dataclass
class Esnek:
    baslik: str
    etiketler: list[str] = field(default_factory=list)


FATURA_JSON = {
    "firma": "Acme", "kalemler": [{"ad": "kalem", "adet": 2, "fiyat": 1.5}],
    "para_birimi": "TRY", "renk": "mavi", "not_": None,
}


# ── şema dönüşümü ──
def test_dataclass_schema():
    spec = to_spec(Fatura)
    schema = spec.json_schema
    assert spec.name == "Fatura" and spec.strict
    assert schema["required"] == ["firma", "kalemler", "para_birimi", "renk", "not_"]
    assert schema["additionalProperties"] is False and schema["description"] == "Fatura özeti."
    assert schema["properties"]["kalemler"]["items"]["properties"]["adet"] == {"type": "integer"}
    assert schema["properties"]["para_birimi"] == {"enum": ["TRY", "USD"]}
    assert schema["properties"]["not_"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert not to_spec(Esnek).strict  # varsayılanlı alan -> strict değil
    assert to_spec(Esnek).json_schema["required"] == ["baslik"]


def test_dataclass_conversion_and_errors():
    spec = to_spec(Fatura)
    data = spec.parse(json.dumps(FATURA_JSON))
    assert isinstance(data, Fatura) and isinstance(data.kalemler[0], Kalem) and data.renk is Renk.MAVI
    assert spec.parse(json.dumps({**FATURA_JSON, "kalemler": [{"ad": "x", "adet": 3.0, "fiyat": 2}]})).kalemler[0].adet == 3

    bad = [
        ({**FATURA_JSON, "kalemler": [{"ad": "x", "adet": "iki", "fiyat": 1}]}, "$.kalemler[0].adet: tam sayı"),
        ({**FATURA_JSON, "kalemler": [{"ad": "x", "adet": True, "fiyat": 1}]}, "tam sayı"),
        ({k: v for k, v in FATURA_JSON.items() if k != "firma"}, "'firma' alanı eksik"),
        ({**FATURA_JSON, "fazla": 1}, "bilinmeyen alan"),
        ({**FATURA_JSON, "para_birimi": "EUR"}, "değerlerinden biri"),
    ]
    for payload, fragment in bad:
        with pytest.raises(SchemaValidationError, match=fragment.replace("[", r"\[").replace("$", r"\$")):
            spec.parse(json.dumps(payload))
    with pytest.raises(SchemaValidationError, match="Geçerli JSON değil"):
        spec.parse("{bozuk")


def test_extract_json():
    assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json('İşte sonuç: {"a": "} değil", "b": [1, {"c": 2}]} umarım işe yarar') == \
        '{"a": "} değil", "b": [1, {"c": 2}]}'
    assert extract_json("[1, 2]") == "[1, 2]"
    assert extract_json('{"a": 1}\n\nUmarım işe yarar.') == '{"a": 1}'  # sondaki açıklama onarım çağrısına yol açmasın
    assert extract_json('{"a": 1') == '{"a": 1'


def test_plain_type_and_dict_schemas():
    words = to_spec(list[str])
    assert words.wrapped and words.json_schema["properties"]["value"] == {"type": "array", "items": {"type": "string"}}
    assert words.parse('{"value": ["a", "b"]}') == ["a", "b"]
    with pytest.raises(SchemaValidationError):
        words.parse('["a"]')

    schema = {"type": "object", "properties": {"puan": {"type": "integer"}}, "required": ["puan"]}
    spec = to_spec(schema)
    assert spec.parse('{"puan": 5}') == {"puan": 5}
    with pytest.raises(SchemaValidationError):
        spec.parse('{"puan": "beş"}')
    with pytest.raises(SchemaValidationError):
        spec.parse("{}")


def test_pydantic_model():
    pydantic = pytest.importorskip("pydantic")

    class Kisi(pydantic.BaseModel):
        ad: str
        yas: int

    spec = to_spec(Kisi)
    assert spec.json_schema["title"] == "Kisi" and not spec.strict
    assert spec.parse('{"ad": "Ayşe", "yas": 30}') == Kisi(ad="Ayşe", yas=30)
    with pytest.raises(SchemaValidationError):
        spec.parse('{"ad": "Ayşe", "yas": "otuz"}')


def test_unsupported_schema():
    with pytest.raises(TypeError):
        to_spec(object())


# ── send(schema=...) ──
def test_send_with_schema(make_session, fake):
    s = make_session(json.dumps(FATURA_JSON))
    r = send(s, "Faturayı oku", schema=Fatura, use_rag=False)
    assert r.ok and isinstance(r.data, Fatura) and r.data.firma == "Acme"
    call = fake.calls[0]
    assert call.options.response_format == ResponseFormat("Fatura", to_spec(Fatura).json_schema, strict=True)
    assert "JSON şeması" in call.messages[-1].text
    user, answer = [m for m in s.assistant.memory.messages_history if m.role != "system"]
    assert user.text == "Faturayı oku"  # talimat geçmişe yazılmaz
    assert json.loads(answer.text) == FATURA_JSON


def test_schema_repair_loop(make_session, fake):
    from zincir.providers import Usage

    s = make_session(
        Reply("Tabii! İşte: {\"baslik\": 5}", usage=Usage(prompt_tokens=10, generation_tokens=5)),
        Reply('{"baslik": "Düzeltildi"}', usage=Usage(prompt_tokens=20, generation_tokens=7)),
    )
    events = []
    r = send(s, "x", schema=Esnek, use_rag=False, on_event=events.append)
    assert r.ok and r.data == Esnek("Düzeltildi")
    assert "$.baslik: metin bekleniyordu" in fake.calls[1].messages[-1].text
    assert fake.calls[1].messages[-2].text.startswith("Tabii!")  # hatalı cevap bağlamda
    assert [e.phase for e in events if isinstance(e, StreamEnd)] == ["answer", "repair"]
    assert (r.metrics.prompt_tokens, r.metrics.generation_tokens) == (30, 12)


def test_schema_failure_after_retries(make_session, fake):
    s = make_session("hayır", "yine hayır")
    r = send(s, "x", schema=Esnek, schema_retries=1, use_rag=False)
    assert not r.ok and r.error_kind == "schema" and r.text == "yine hayır" and r.data is None
    assert len(fake.calls) == 2
    assert [m.role for m in s.assistant.memory.messages_history] == ["system"]


def test_native_format_rejection_falls_back_to_prompt(make_session, fake):
    s = make_session(ProviderRequestError("response_format desteklenmiyor"), '{"baslik": "ok"}')
    r = send(s, "x", schema=Esnek, use_rag=False)
    assert r.ok and r.data == Esnek("ok")
    assert fake.calls[1].options.response_format is None
    assert any("yerel yapılandırılmış çıktıyı reddetti" in w for w in r.warnings)


def test_schema_turn_does_not_run_code(make_session):
    s = make_session(json.dumps({"value": "```python\nprint(1)\n```"}), code_policy="always")
    r = send(s, "x", schema=str, use_rag=False)
    assert r.ok and r.data.startswith("```python") and r.code_runs == []


def test_invalid_schema_is_input_error(make_session, fake):
    s = make_session()
    r = send(s, "x", schema=object(), use_rag=False)
    assert r.error_kind == "input" and fake.calls == []


def test_batch_with_schema(fake):
    fake.replies = lambda call: json.dumps({"baslik": call.messages[-1].text.split("\n")[0].upper()})
    fake._queue = None
    results = batch(["a", "b"], "fake", "m", schema=Esnek, use_rag=False)
    assert [r.data for r in results] == [Esnek("A"), Esnek("B")]


# ── adaptörler ──
FMT = ResponseFormat("Esnek", {"type": "object", "properties": {"baslik": {"type": "string"}}}, strict=False)
MSGS = [Message.of("user", "x")]


def _openai(name):
    p = object.__new__(OpenAICompatibleProvider)
    p.spec, p.name = OPENAI_COMPAT_SPECS[name], name
    return p


def test_openai_response_format():
    params = _openai("openai").build_params("gpt-5-mini", MSGS, GenerationOptions(response_format=FMT))
    assert params["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "Esnek", "schema": dict(FMT.schema), "strict": False}
    }
    assert _openai("deepseek").build_params("deepseek-chat", MSGS, GenerationOptions(response_format=FMT))[
        "response_format"] == {"type": "json_object"}


def test_anthropic_structured_modern_and_legacy():
    p = object.__new__(AnthropicProvider)
    modern = p.build_params("claude-opus-4-6", MSGS, GenerationOptions(response_format=FMT), effort="low")
    assert modern["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": dict(FMT.schema)}}
    assert "tools" not in modern
    legacy = p.build_params("claude-sonnet-4-5", MSGS, GenerationOptions(response_format=FMT))
    assert legacy["tool_choice"] == {"type": "tool", "name": "Esnek"}
    assert legacy["tools"][0]["input_schema"] == dict(FMT.schema)
    thinking = p.build_params("claude-sonnet-4-5", MSGS, GenerationOptions(response_format=FMT), thinking_mode="budget")
    assert "tools" not in thinking  # düşünme açıkken zorunlu araç seçilemez -> talimat + doğrulama


def test_ollama_format():
    kw = OllamaProvider._chat_kwargs("qwen", MSGS, GenerationOptions(response_format=FMT), None)
    assert kw["format"] == dict(FMT.schema)


def test_gemini_response_schema():
    pytest.importorskip("google.genai")
    from zincir.providers import GeminiProvider, ProviderSettings

    _contents, cfg = GeminiProvider(ProviderSettings(api_key="t")).build_request(
        "gemini-2.5-flash", MSGS, GenerationOptions(response_format=FMT)
    )
    assert cfg.response_mime_type == "application/json" and cfg.response_json_schema == dict(FMT.schema)


def test_dict_schema_without_jsonschema(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "jsonschema", None)  # temel doğrulayıcı yolu
    spec = to_spec({"type": "object", "properties": {"etiket": {"enum": ["a", "b"]},
                    "n": {"type": "integer"}}, "required": ["n"]})
    assert spec.parse('{"n": 1, "etiket": "a"}') == {"n": 1, "etiket": "a"}
    for bad, fragment in (('{"n": true}', "integer"), ('{"etiket": "a"}', "'n' alanı eksik"),
                          ('{"n": 1, "etiket": "c"}', "değerlerinden biri")):
        with pytest.raises(SchemaValidationError, match=fragment):
            spec.parse(bad)


@pytest.mark.parametrize("text, opening, expected", [
    ('Kaynak [1]: {"a": 1}', "{", '{"a": 1}'),
    ('{firma} için: {"a": 1}', "{", '{"a": 1}'),
    ('5" ekran: {"a": 1}', "{", '{"a": 1}'),  # blok dışındaki tırnak düz metindir
    ('Not {x}: [1, 2]', "[", "[1, 2]"),
    ('{"a": {"b": 1}', "{", '{"a": {"b": 1}'),  # kesik nesnenin iç parçası cevap sanılmaz
])
def test_extract_json_skips_brackets_in_prose(text, opening, expected):
    assert extract_json(text, opening) == expected


def test_citation_before_json_needs_no_repair(make_session):
    r = make_session('Kaynak [1]: {"a": 1}').send("x", schema={"type": "object", "required": ["a"]}, use_rag=False)
    assert r.ok and r.data == {"a": 1} and list(r.cost_parts) == ["answer"]
