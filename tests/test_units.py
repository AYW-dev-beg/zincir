"""Saf fonksiyonlar ve adaptörlerin istek parametreleri (SDK paketleri gerekmez)."""
from __future__ import annotations


import pytest

from zincir import rag
from zincir.bm25_index import WeightedBM25Index, tr_lower
from zincir.providers import (
    OPENAI_COMPAT_SPECS,
    AnthropicProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    normalize_messages,
)
from zincir.settings import GenerationOptions, ThinkingOptions
from zincir.pricing import Price, find_price
from zincir.session_store import slugify
from zincir.settings import Config, make_config

MSGS = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "a", "time": "t"},
    {"role": "system", "content": "kod çıktı"},
    {"role": "assistant", "content": "b"},
    {"role": "assistant", "content": "c"},
]


# ── mesaj normalizasyonu ──
def _pairs(messages):
    return [(m.role, m.text) for m in messages]


def test_normalize_converts_system_notes_and_merges():
    assert _pairs(normalize_messages(MSGS)) == [
        ("system", "S"),
        ("user", "a\n\n[Sistem notu] kod çıktı"),
        ("assistant", "b\n\nc"),
    ]


def test_normalize_strict_ends_with_user():
    out = normalize_messages(MSGS, strict=True)
    assert _pairs(out)[-1] == ("user", "Devam et.")
    starts_with_assistant = normalize_messages([{"role": "assistant", "content": "x"}], strict=True)
    assert _pairs(starts_with_assistant)[0] == ("user", "(Konuşma devam ediyor.)")


# ── adaptör parametreleri ──
def _openai(name="openai"):
    p = object.__new__(OpenAICompatibleProvider)
    p.spec, p.name = OPENAI_COMPAT_SPECS[name], name
    return p


def test_openai_reasoning_model_drops_sampling():
    params = _openai().build_params(
        "gpt-5-mini", MSGS, GenerationOptions(temperature=0.5, max_output_tokens=100), think="high"
    )
    assert "temperature" not in params and "top_p" not in params
    assert params["max_completion_tokens"] == 100 and params["reasoning_effort"] == "high"


def test_openai_chat_model_keeps_sampling():
    params = _openai().build_params("gpt-4o", MSGS, GenerationOptions(temperature=0.5), think="high")
    assert params["temperature"] == 0.5 and params["top_p"] == 0.9
    assert "reasoning_effort" not in params and "extra_body" not in params


def test_vllm_top_k_goes_to_extra_body():
    params = _openai("vllm").build_params("m", MSGS, GenerationOptions(top_k=20))
    assert params["extra_body"]["top_k"] == 20


def test_anthropic_params_by_generation():
    p = object.__new__(AnthropicProvider)
    old = p.build_params("claude-sonnet-4-5", MSGS, GenerationOptions(temperature=1.5))
    assert old["extra_body"] == {"temperature": 1.0, "top_k": 40} and old["max_tokens"] == 8192
    assert old["system"] == "S" and old["messages"][-1]["role"] == "user"
    new = p.build_params("claude-opus-4-7", MSGS, GenerationOptions(temperature=0.5))
    assert "extra_body" not in new and new["max_tokens"] == 16000
    assert AnthropicProvider.thinking_mode("claude-sonnet-4-5", True) == "budget"
    assert AnthropicProvider.thinking_mode("claude-opus-4-6", True) == "adaptive"
    assert AnthropicProvider.thinking_mode("claude-opus-4-6", False) is None


def test_ollama_kwargs():
    opts = GenerationOptions(max_output_tokens=50, extra={"num_ctx": 8192, "keep_alive": 0})
    kw = OllamaProvider._chat_kwargs("gemma", MSGS, opts, ThinkingOptions(enabled=False))
    assert kw["keep_alive"] == 0 and "keep_alive" not in kw["options"]
    assert kw["options"]["num_predict"] == 50 and kw["options"]["num_ctx"] == 8192
    assert kw["think"] is False
    assert OllamaProvider._think_value("gpt-oss:20b", ThinkingOptions(effort="low")) == "low"


# ── fiyat ──
def test_price_matching():
    table = {"anthropic": {"claude-sonnet-4": (3, 15)}, "openai": {"gpt-4o": (2.5, 10)}, "ollama": {"*": (0, 0)}}
    assert find_price(table, "anthropic", "claude-sonnet-4-20250514") == Price(3, 15)
    assert find_price(table, "openai", "gpt-4o-mini") is None  # önek eşleşmesi yok
    assert find_price(table, "ollama", "herhangi") == Price(0, 0)
    assert Price(1, 2).cost(1_000_000, 500_000) == 2.0


def test_builtin_prices_and_user_override():
    from zincir.pricing import builtin_prices_date, resolve_price

    builtin = resolve_price({}, "openai", "gpt-5-mini")
    assert builtin is not None and builtin.output_per_m > builtin.input_per_m > 0
    assert resolve_price({"openai": {"gpt-5-mini": (7, 8)}}, "openai", "gpt-5-mini") == Price(7, 8)
    assert resolve_price({}, "openai", "olmayan-model") is None
    assert resolve_price(make_config(env=False).provider.prices, "ollama", "herhangi") == Price(0, 0)
    assert len(builtin_prices_date()) == 10


def test_long_prompt_price():
    from zincir.pricing import resolve_price

    haiku = resolve_price({}, "anthropic", "claude-haiku-4-5")
    assert haiku.long_above is None  # tek fiyatlı model
    haiku = resolve_price({}, "anthropic", "claude-haiku-5-5")
    assert haiku == Price(0.1, 0.5, 100_000, 0.5, 2.5)
    assert haiku.cost(100_000, 1000) == pytest.approx(0.0105)   # eşikte: normal fiyat
    assert haiku.cost(100_001, 1000) == pytest.approx(0.0525005)  # üstünde: çağrının tamamı uzun fiyattan
    own = {"openai": {"benim": (1, 2, 1000, 3, 4)}}
    assert find_price(own, "openai", "benim").cost(2000, 1000) == pytest.approx(0.01)


# ── ayarlar (Config) ──
def test_config_sections_and_sources(monkeypatch):
    monkeypatch.setenv("ZINCIR_MODEL", "env-model")
    cfg = make_config(rag={"k": 5}, provider={"api_keys": {"b": "2"}})
    assert cfg.rag.k == 5 and cfg.source("rag.k") == "config"
    assert cfg.model == "env-model" and cfg.source("model") == "env"
    assert cfg.log is False and cfg.source("log") == "default"
    cfg.set("rag.k", 9)
    assert cfg.rag.k == 9 and cfg.source("rag.k") == "session"
    [(_path, shown, _source)] = cfg.snapshot(["provider.api_keys"])
    assert shown == {"b": "***"}  # anahtarlar maskelenir


def test_config_dict_fields_merge_with_defaults():
    cfg = make_config(env=False, provider={"prices": {"openai": {"gpt-x": (1, 2)}}})
    assert "ollama" in cfg.provider.prices and "openai" in cfg.provider.prices


def test_config_frozen_sections_can_be_set():
    cfg = Config()
    cfg.set("gen.temperature", 0.1)
    cfg.set("ollama.num_ctx", 1024)
    assert cfg.gen.temperature == 0.1 and cfg.ollama.num_ctx == 1024
    assert Config().gen.temperature == 0.7  # varsayılan değişmedi


def test_config_unknown_fields_rejected():
    with pytest.raises(KeyError):
        Config().get("rag.kk")
    with pytest.raises(KeyError):
        make_config(env=False, rag={"kk": 1})
    with pytest.raises(TypeError):
        make_config(env=False, rag_k=1)  # eski düz adlar yok


def test_config_paths_resolve():
    cfg = make_config(env=False, paths={"data_dir": "veri"})
    assert cfg.paths.resolve("x.txt").replace("\\", "/") == "veri/x.txt"
    assert cfg.paths.resolve(None) is None


# ── RAG yardımcıları ──
def test_is_relevant():
    th = rag.RagThresholds(top_k=3, min_vector=0.5, min_coverage=0.5)
    assert rag.is_relevant({"vector_score": 0.6}, th)
    assert not rag.is_relevant({"vector_score": 0.4, "bm25_score": 0.0, "bm25_coverage": 0.0}, th)
    assert rag.is_relevant({"vector_score": 0.1, "bm25_score": 2.0, "bm25_coverage": 0.5}, th)
    assert rag.is_relevant({"matched_phrases": ["x"], "vector_score": 0.0}, th)


def test_bm25_search_and_turkish_lowercase():
    assert tr_lower("İSTANBUL Işık") == "istanbul ışık"
    docs = [
        {"id": 0, "title": "Kediler", "text": "Kediler bağımsız hayvanlardır."},
        {"id": 1, "title": "Köpekler", "text": "Köpekler sadık hayvanlardır."},
    ]
    idx = WeightedBM25Index(docs, stem_len=5)
    hits = idx.search("sadık köpek")
    assert hits[0]["id"] == 1 and hits[0]["bm25_coverage"] == 1.0
    phrase = idx.search('"bağımsız hayvanlardır"')
    assert phrase[0]["id"] == 0 and phrase[0]["matched_phrases"]
    assert WeightedBM25Index.from_dict(idx.to_dict()).search("sadık")[0]["id"] == 1


def test_slugify():
    assert slugify("RAG ayarları nasıl çalışır?") == "rag-ayarlari-nasil-calisir"
    assert slugify("!!!") == ""
