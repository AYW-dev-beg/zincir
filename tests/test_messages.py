"""Parçalı mesaj modeli: tipler, kalıcı biçim, send ile görsel girdi, adaptör çevirileri, kayıt uyumluluğu."""
from __future__ import annotations

import json

import pytest

from zincir import open_session, send
from zincir.providers import (
    OPENAI_COMPAT_SPECS,
    AnthropicProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderRequestError,
    normalize_messages,
)
from zincir.messages import (
    ImagePart,
    Message,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    to_message,
)

PNG = b"\x89PNG\r\n\x1a\nsahte"
IMG = ImagePart.from_bytes(PNG, "image/png")


# ── tipler ──
def test_text_only_message_uses_compact_format():
    m = Message.of("user", "selam", time="t")
    assert m.to_dict() == {"role": "user", "content": "selam", "time": "t"}
    assert Message.from_dict(m.to_dict()) == m


def test_parts_round_trip():
    m = Message("assistant", [
        TextPart("bak"), IMG, ImagePart.from_url("https://x/y.jpg"),
        ToolCallPart("c1", "ara", {"q": "x"}), ToolResultPart("c1", "sonuç", name="ara"),
        ThinkingPart("hmm", signature="sig", provider="anthropic"),
    ], meta={"kind": "test"})
    data = json.loads(json.dumps(m.to_dict()))  # JSON'a yazılabilir olmalı
    assert "parts" in data and Message.from_dict(data) == m
    assert m.text == "bak" and len(m.images) == 2 and not m.is_text_only


def test_legacy_dicts_and_coercion():
    assert to_message({"role": "assistant", "content": "x"}).role == "assistant"
    assert to_message(["metin", IMG]).parts == [TextPart("metin"), IMG]
    assert to_message(IMG).images == [IMG]


def test_validation():
    with pytest.raises(ValueError):
        ImagePart()
    with pytest.raises(ValueError):
        ImagePart(data=b"x", url="http://x")
    with pytest.raises(ValueError):
        ImagePart.from_bytes(b"x", "application/pdf")
    with pytest.raises(ValueError):
        Message("robot", [])


def test_image_from_path(tmp_path):
    path = tmp_path / "kedi.jpg"
    path.write_bytes(b"jpegdata")
    img = ImagePart.from_path(path)
    assert img.mime_type == "image/jpeg" and img.data_url().startswith("data:image/jpeg;base64,")


# ── send ile görsel girdi ──
def test_send_with_image(make_session, fake):
    s = make_session("bir kedi")
    r = send(s, [TextPart("Bu ne?"), IMG], use_rag=False)
    assert r.ok
    sent = fake.calls[0].messages[-1]
    assert sent.text == "Bu ne?" and sent.images == [IMG]
    stored = s.assistant.memory.messages_history[-2]
    assert stored.role == "user" and stored.images == [IMG]


def test_image_only_prompt_is_not_empty(make_session):
    s = make_session("görsel aldım")
    assert send(s, [IMG], use_rag=False).ok


def test_empty_parts_is_input_error(make_session):
    s = make_session()
    assert send(s, []).error_kind == "input"
    assert send(s, [TextPart("  ")]).error_kind == "input"


def test_rag_keeps_image_and_stores_raw_question(make_session, fake):
    class Engine:
        def hybrid_search(self, query, top_k):
            assert query == "Bu hangi şehir?"
            return [{"id": 1, "rank": 1, "text": "Galata Kulesi İstanbul'dadır.", "vector_score": 0.9}]

    s = make_session("İstanbul")
    s.engine = Engine()
    send(s, Message("user", [TextPart("Bu hangi şehir?"), IMG]))
    sent = fake.calls[0].messages[-1]
    assert "<BAĞLAM>" in sent.text and sent.images == [IMG]
    assert s.assistant.memory.messages_history[-2].text == "Bu hangi şehir?"


# ── normalizasyon ve adaptörler ──
def test_normalize_flattens_tool_parts_and_drops_thinking():
    msgs = [
        Message.of("user", "soru"),
        Message("assistant", [ThinkingPart("gizli"), ToolCallPart("c1", "ara", {"q": "x"})]),
        Message("tool", [ToolResultPart("c1", "bulundu", name="ara")]),
    ]
    out = normalize_messages(msgs)
    assert [m.role for m in out] == ["user", "assistant", "user"]
    assert "gizli" not in out[1].text and "ara" in out[1].text
    assert "bulundu" in out[2].text


def test_merge_keeps_images_between_texts():
    out = normalize_messages([Message("user", ["a", IMG]), Message.of("user", "b")])
    assert len(out) == 1 and out[0].parts == [TextPart("a"), IMG, TextPart("b")]


def test_openai_native_image():
    p = object.__new__(OpenAICompatibleProvider)
    p.spec, p.name = OPENAI_COMPAT_SPECS["openai"], "openai"
    params = p.build_params("gpt-4o", [Message("user", ["Bu ne?", IMG])])
    content = params["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Bu ne?"}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    text_only = p.build_params("gpt-4o", [Message.of("user", "x")])
    assert text_only["messages"][0]["content"] == "x"


def test_anthropic_native_image():
    p = object.__new__(AnthropicProvider)
    params = p.build_params("claude-sonnet-4-5", [Message("user", ["Bu ne?", IMG, ImagePart.from_url("https://x/a.png")])])
    blocks = params["messages"][0]["content"]
    assert blocks[1]["source"] == {"type": "base64", "media_type": "image/png", "data": IMG.base64()}
    assert blocks[2]["source"] == {"type": "url", "url": "https://x/a.png"}


def test_ollama_native_image():
    kw = OllamaProvider._chat_kwargs("llava", [Message("user", ["Bu ne?", IMG])], None, None)
    assert kw["messages"][0] == {"role": "user", "content": "Bu ne?", "images": [IMG.base64()]}
    with pytest.raises(ProviderRequestError):
        OllamaProvider._chat_kwargs("llava", [Message("user", [ImagePart.from_url("https://x/a.png")])], None, None)


# ── kayıt ──
def test_recording_with_image_and_resume(make_session):
    s = make_session("kedi", record=True)
    send(s, ["Bu ne?", IMG], use_rag=False)
    info = s.assistant.session_info()
    with open(f"{info['path']}/messages.jsonl", encoding="utf-8") as fh:
        lines = [json.loads(l) for l in fh]
    assert "parts" in lines[0] and lines[1]["content"] == "kedi"
    assert info["title"] == "Bu ne?"

    resumed = open_session(info["id"], "fake", "fake-model")
    user = [m for m in resumed.assistant.memory.total_history if m.role == "user"][0]
    assert user.images == [IMG]


def test_format_1_sessions_still_open(fake, tmp_path):
    folder = tmp_path / "data" / "sessions" / "20260101-000000-abcd_eski"
    folder.mkdir(parents=True)
    events = [
        {"seq": 1, "time": "t1", "type": "message", "role": "user", "content": "eski soru"},
        {"seq": 2, "time": "t2", "type": "message", "role": "assistant", "content": "eski cevap"},
    ]
    (folder / "messages.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps({"format": 1, "id": "20260101-000000-abcd", "last_seq": 2}))
    (folder / "context.json").write_text(json.dumps([{"role": "user", "content": "eski soru", "time": "t1"},
                                                     {"role": "assistant", "content": "eski cevap", "time": "t2"}]))
    s = open_session("20260101-000000-abcd", "fake", "m")
    assert [(m.role, m.text) for m in s.assistant.memory.messages_history] == [
        ("user", "eski soru"), ("assistant", "eski cevap")
    ]


def test_gemini_native_image():
    pytest.importorskip("google.genai")
    from zincir.providers import GeminiProvider, ProviderSettings

    g = GeminiProvider(ProviderSettings(api_key="test"))
    contents, cfg = g.build_request("gemini-2.5-flash", [
        Message.of("system", "S"), Message("user", ["Bu ne?", IMG, ImagePart.from_url("gs://kova/a.png")]),
    ])
    parts = contents[0].parts
    assert parts[0].text == "Bu ne?" and parts[1].inline_data.data == PNG
    assert parts[2].file_data.file_uri == "gs://kova/a.png" and cfg.system_instruction == "S"
