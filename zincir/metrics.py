"""Tur ölçümleri (Metrics) ve oturum toplamları. Fiyat engine tarafından pricing.py'den çözülüp verilir."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .i18n import t

_MIN_EVAL_SEC = 0.1  # daha kısa üretimde cevap tek seferde gelmiştir: süre ağ tamponunu ölçer, hızı değil


@dataclass(frozen=True)
class ModelCall:
    """Tur içindeki tek model çağrısı. phase: "answer" | "recovery" | "repair" | "code_fix" | "summary".
    usage: providers.Usage; sağlayıcı bildirmediyse None. price: pricing.Price; fiyat bilinmiyorsa None."""
    phase: str
    usage: Any
    price: Any

    @property
    def cost(self) -> float | None:
        if self.price is None:
            return None
        return self.price.cost(self.usage.prompt_tokens, self.usage.generation_tokens) if self.usage is not None else 0.0


@dataclass(frozen=True)
class Metrics:
    """Tek turun ölçümleri ve oturum toplamları. Süreler saniye; maliyetler USD.

    Tur değerleri turdaki TÜM model çağrılarının toplamıdır: cevap, araç turları, kurtarma, şema onarımı, kod düzeltme,
    özetleme ve (send_all/batch) önceki başarısız denemeler.
    turn_cost    : çağrılardan birinin bile fiyatı bilinmiyorsa None (eksik tutar tam sanılmasın).
    session_cost : fiyatı bilinen çağrıların toplamı; bilinmeyen çağrı içeren turlar unpriced_turns'te sayılır.
    tokens_per_sec : üretim süresi ölçülebilen çağrıların hızı; hiçbiri ölçülemediyse (çok kısa cevap) 0.
    estimated    : en az bir çağrının token sayısını sağlayıcı bildirmedi (tahmin edildi ya da sayılamadı).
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

    def record(self, calls: Sequence[ModelCall]) -> Metrics:
        """Turun Metrics'i; oturum toplamlarını günceller. calls: turdaki model çağrıları."""
        usage = total_usage(calls)
        had_usage = usage is not None
        prompt_tokens = usage.prompt_tokens if had_usage else 0
        generation_tokens = usage.generation_tokens if had_usage else 0
        total_token = prompt_tokens + generation_tokens

        total_sec = round(usage.total_sec, 2) if had_usage else 0.0
        load_sec = round(usage.load_sec, 2) if had_usage else 0.0
        prompt_sec = round(usage.prompt_sec, 2) if had_usage else 0.0

        ttft_sec = round(load_sec + prompt_sec, 3)

        turn_cost = sum_costs(call.cost for call in calls)

        self.total_session_prompt_tokens += prompt_tokens
        self.total_session_generation_tokens += generation_tokens
        if turn_cost is None:
            self.unpriced_turns += 1
        self.total_session_cost += sum(call.cost or 0.0 for call in calls)
        return Metrics(
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            total_tokens=total_token,
            total_sec=total_sec,
            load_sec=load_sec,
            prompt_sec=prompt_sec,
            tokens_per_sec=_speed(calls),
            time_to_first_token=ttft_sec,
            turn_cost=turn_cost,
            session_prompt_tokens=self.total_session_prompt_tokens,
            session_generation_tokens=self.total_session_generation_tokens,
            session_total_tokens=self.total_session_prompt_tokens + self.total_session_generation_tokens,
            session_cost=self.total_session_cost,
            unpriced_turns=self.unpriced_turns,
            estimated=any(_is_estimated(call.usage) for call in calls),
        )


def _speed(calls: Iterable[ModelCall]) -> float:
    """Üretim hızı (token/sn). Süresi ölçülemeyen çağrının token'ı da sayılmaz, yoksa hız şişer."""
    timed = [call.usage for call in calls if call.usage is not None and call.usage.eval_sec >= _MIN_EVAL_SEC]
    return round(sum(u.generation_tokens for u in timed) / sum(u.eval_sec for u in timed), 2) if timed else 0.0


def _is_estimated(usage) -> bool:
    return usage is None or usage.partial or (isinstance(usage.raw, dict) and bool(usage.raw.get("estimated")))


def sum_costs(costs: Iterable[float | None]) -> float | None:
    """Toplam; biri bile bilinmiyorsa (None) sonuç da bilinmiyordur."""
    values = list(costs)
    return None if any(value is None for value in values) else float(sum(values))


def total_usage(calls: Iterable[ModelCall]):
    """Çağrıların toplam Usage'ı; hiçbiri bildirilmediyse None."""
    total = None
    for call in calls:
        total = add_usage(total, call.usage)
    return total


def cost_parts(calls: Iterable[ModelCall]) -> dict[str, float | None]:
    """Aşama -> maliyet, ör. {"answer": 0.002, "summary": 0.001}."""
    parts: dict[str, list] = {}
    for call in calls:
        parts.setdefault(call.phase, []).append(call.cost)
    return {phase: sum_costs(costs) for phase, costs in parts.items()}


def add_attempt(current: Metrics | None, earlier: Metrics) -> Metrics:
    """Önceki başarısız denemenin token/süre/maliyetini ekler. Oturum toplamları zaten her denemede güncellenir."""
    if current is None:
        return earlier
    return dataclasses.replace(
        current,
        prompt_tokens=current.prompt_tokens + earlier.prompt_tokens,
        generation_tokens=current.generation_tokens + earlier.generation_tokens,
        total_tokens=current.total_tokens + earlier.total_tokens,
        total_sec=round(current.total_sec + earlier.total_sec, 2),
        turn_cost=sum_costs((current.turn_cost, earlier.turn_cost)),
        estimated=current.estimated or earlier.estimated,
    )


def add_usage(first, second):
    """İki Usage'ın toplamı; biri None ise diğeri."""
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


__all__ = ["Metrics", "MetricsTracker", "ModelCall", "add_attempt", "add_usage", "cost_parts", "format_cost", "sum_costs",
           "total_usage", "unpriced_note"]
