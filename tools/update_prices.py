"""zincir/prices.json'u günceller (USD / 1M token). LiteLLM PAKETİ kurulmaz; yalnızca açık fiyat listesi (JSON) okunur.

    python tools/update_prices.py                 # GitHub'dan indir
    python tools/update_prices.py liste.json      # indirilmiş dosyadan

Sonucu commit'lemeden önce `git diff zincir/prices.json` ile göz atın.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import re
import sys
import urllib.request

SOURCE = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
TARGET = pathlib.Path(__file__).resolve().parent.parent / "zincir" / "prices.json"
# zincir sağlayıcı adı -> listedeki sağlayıcı adı
PROVIDERS = {
    "openai": "openai", "anthropic": "anthropic", "gemini": "gemini", "groq": "groq", "deepseek": "deepseek",
    "mistral": "mistral", "together": "together_ai", "openrouter": "openrouter",
}
MODES = ("chat", "responses")


def long_prompt(entry: dict) -> list:
    """[eşik, girdi, çıktı]: uzun istem fiyatı; yoksa []. Birden çok eşik varsa en düşüğü alınır."""
    limits = sorted(int(m[1]) for key in entry if (m := re.fullmatch(r"input_cost_per_token_above_(\d+)k_tokens", key)))
    if not limits:
        return []
    costs = [entry.get(f"{side}_cost_per_token_above_{limits[0]}k_tokens") for side in ("input", "output")]
    return [] if None in costs else [limits[0] * 1000, *(round(c * 1e6, 6) for c in costs)]


def convert(raw: dict) -> dict:
    out: dict = {}
    for name, source_name in PROVIDERS.items():
        prefix = source_name + "/"
        models: dict = {}
        # önekli kayıtlar ("deepseek/deepseek-chat") sonra işlenir: aynı ad iki kez geçerse onlar geçerli
        for key in sorted(raw, key=lambda k: (k.startswith(prefix), k)):
            entry = raw[key]
            if not isinstance(entry, dict) or entry.get("litellm_provider") != source_name or entry.get("mode") not in MODES:
                continue
            cost_in, cost_out = entry.get("input_cost_per_token"), entry.get("output_cost_per_token")
            if cost_in is None or cost_out is None or not (cost_in or cost_out):
                continue  # fiyatı bilinmeyen ya da 0/0 yazılmış model: "ücretsiz" sanılmasın
            models[key.removeprefix(prefix).lower()] = [round(cost_in * 1e6, 6), round(cost_out * 1e6, 6), *long_prompt(entry)]
        out[name] = dict(sorted(models.items()))
    return out


def main() -> None:
    if len(sys.argv) > 1:
        raw = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            raw = json.load(response)
    prices = convert(raw)
    empty = [name for name, models in prices.items() if not models]
    if empty:
        sys.exit(f"Fiyat bulunamadı: {', '.join(empty)} (liste biçimi değişmiş olabilir); dosya değiştirilmedi.")
    head = {
        "updated": datetime.date.today().isoformat(),
        "source": SOURCE,
        "license": "MIT, Copyright (c) Berri AI (LiteLLM)",
        "unit": "USD / 1M token [input, output] or [input, output, threshold, input above, output above]",
    }
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()] + ['  "prices": {']
    for i, (name, models) in enumerate(prices.items()):
        lines.append(f"    {json.dumps(name)}: {{")
        rows = [f"      {json.dumps(m)}: {json.dumps(p)}" for m, p in models.items()]
        lines.append(",\n".join(rows))
        lines.append("    }" + ("," if i < len(prices) - 1 else ""))
    TARGET.write_text("{\n" + "\n".join(lines) + "\n  }\n}\n", encoding="utf-8")
    print({name: len(models) for name, models in prices.items()})


if __name__ == "__main__":
    main()
