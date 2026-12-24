"""Tur ölçümleri (Metrics) ve oturum toplamları. Fiyat engine tarafından pricing.py'den çözülüp verilir."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .i18n import t


@dataclass(frozen=True)
class Metrics:
    """Tek turun ölçümleri ve oturum toplamları. Süreler saniye; maliyetler USD.

    turn_cost / session_cost : fiyatı bilinmeyen modellerde turn_cost None'dır ve session_cost'a eklenmez
                               (unpriced_turns sayılır).
    estimated                : token sayıları sağlayıcıdan gelmedi, karakter sayısından tahmin edildi.
    """
    prompt_tokens: int = 0
    generation_tokens: int = 0
    total_tokens: int = 0
    total_sec: float = 0.0
    load_sec: float = 0.0
    prompt_sec: float = 0.0
    tokens_per_sec: float = 0.0
    time_to_first_token: float = 0.0
    turn_cost: float | None = None
    session_prompt_tokens: int = 0
    session_generation_tokens: int = 0
    session_total_tokens: int = 0
    session_cost: float = 0.0
    unpriced_turns: int = 0
    estimated: bool = False

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)



class MetricsTracker:
    """Oturum toplamları: token, maliyet ve fiyatı bilinmeyen tur sayısı."""

    def __init__(self) -> None:
        self.total_session_prompt_tokens = 0
        self.total_session_generation_tokens = 0
        self.total_session_cost = 0.0
        self.unpriced_turns = 0  # fiyatı bilinmeyen (tabloda olmayan) bulut turları

    def record(self, usage, price) -> Metrics:
        """Turun Metrics'i; oturum toplamlarını günceller. price: pricing.Price | None (bilinmiyor)."""
        had_usage = usage is not None
        prompt_tokens = usage.prompt_tokens if had_usage else 0
        generation_tokens = usage.generation_tokens if had_usage else 0
        total_token = prompt_tokens + generation_tokens

        total_sec = round(usage.total_sec, 2) if had_usage else 0.0
        load_sec = round(usage.load_sec, 2) if had_usage else 0.0
        prompt_sec = round(usage.prompt_sec, 2) if had_usage else 0.0
        eval_duration_sec = usage.eval_sec if had_usage else 0.0

        tokens_per_sec = 0.0
        if eval_duration_sec > 0 and generation_tokens > 0:
            tokens_per_sec = round(generation_tokens / eval_duration_sec, 2)

        ttft_sec = round(load_sec + prompt_sec, 3)

        turn_cost = price.cost(prompt_tokens, generation_tokens) if price is not None else None

        self.total_session_prompt_tokens += prompt_tokens
        self.total_session_generation_tokens += generation_tokens
        if turn_cost is None:
            self.unpriced_turns += 1
        else:
            self.total_session_cost += turn_cost

        raw = usage.raw if had_usage and isinstance(usage.raw, dict) else {}
        return Metrics(
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            total_tokens=total_token,
            total_sec=total_sec,
            load_sec=load_sec,
            prompt_sec=prompt_sec,
            tokens_per_sec=tokens_per_sec,
            time_to_first_token=ttft_sec,
            turn_cost=turn_cost,
            session_prompt_tokens=self.total_session_prompt_tokens,
            session_generation_tokens=self.total_session_generation_tokens,
            session_total_tokens=self.total_session_prompt_tokens + self.total_session_generation_tokens,
            session_cost=self.total_session_cost,
            unpriced_turns=self.unpriced_turns,
            estimated=bool(raw.get("estimated")) or not had_usage,
        )


def add_usage(first, second):
    """Düzeltme çağrılarının token/süresi tura eklenir (maliyet eksik hesaplanmasın)."""
    if first is None or second is None:
        return second or first
    return type(first)(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        generation_tokens=first.generation_tokens + second.generation_tokens,
        total_sec=first.total_sec + second.total_sec,
        load_sec=first.load_sec + second.load_sec,
        prompt_sec=first.prompt_sec,
        eval_sec=first.eval_sec + second.eval_sec,
        raw=second.raw,
    )



def format_cost(value) -> str:
    return t("report.no_price") if value is None else f"{value:.6f} USD"


def unpriced_note(metrics: Metrics) -> str:
    count = metrics.unpriced_turns
    return t("report.unpriced_turns", count=count) if count else ""


__all__ = ["Metrics", "MetricsTracker", "add_usage", "format_cost", "unpriced_note"]
