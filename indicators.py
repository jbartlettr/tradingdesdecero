"""Indicadores técnicos en Python puro (EMA, ATR y ADX con suavizado de Wilder)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class Bar:
    """Vela OHLCV normalizada."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


def ema(values: Sequence[float], period: int) -> List[Optional[float]]:
    """Calcula la Media Móvil Exponencial (EMA) estándar sembrada con SMA."""
    n = len(values)
    result: List[Optional[float]] = [None] * n
    if period <= 0 or n < period:
        return result

    sma = sum(values[:period]) / period
    result[period - 1] = sma
    alpha = 2.0 / (period + 1.0)
    prev = sma
    for i in range(period, n):
        curr = (values[i] - prev) * alpha + prev
        result[i] = curr
        prev = curr
    return result


def atr(bars: Sequence[Bar], period: int = 14) -> List[Optional[float]]:
    """Calcula el Average True Range (ATR) usando suavizado de Wilder."""
    n = len(bars)
    result: List[Optional[float]] = [None] * n
    if period <= 0 or n < period + 1:
        return result

    trs: List[float] = [0.0] * n
    trs[0] = bars[0].high - bars[0].low
    for i in range(1, n):
        high_low = bars[i].high - bars[i].low
        high_prev = abs(bars[i].high - bars[i - 1].close)
        low_prev = abs(bars[i].low - bars[i - 1].close)
        trs[i] = max(high_low, high_prev, low_prev)

    first_atr = sum(trs[1 : period + 1]) / period
    result[period] = first_atr
    prev = first_atr
    for i in range(period + 1, n):
        curr = (prev * (period - 1) + trs[i]) / period
        result[i] = curr
        prev = curr
    return result


def adx(bars: Sequence[Bar], period: int = 14) -> List[Optional[float]]:
    """Calcula el Average Directional Index (ADX) usando suavizado de Wilder."""
    n = len(bars)
    result: List[Optional[float]] = [None] * n
    if period <= 0 or n < 2 * period + 1:
        return result

    trs = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n

    for i in range(1, n):
        high_diff = bars[i].high - bars[i - 1].high
        low_diff = bars[i - 1].low - bars[i].low

        plus_dm[i] = high_diff if (high_diff > low_diff and high_diff > 0.0) else 0.0
        minus_dm[i] = low_diff if (low_diff > high_diff and low_diff > 0.0) else 0.0

        high_low = bars[i].high - bars[i].low
        high_prev = abs(bars[i].high - bars[i - 1].close)
        low_prev = abs(bars[i].low - bars[i - 1].close)
        trs[i] = max(high_low, high_prev, low_prev)

    smooth_tr = sum(trs[1 : period + 1])
    smooth_plus = sum(plus_dm[1 : period + 1])
    smooth_minus = sum(minus_dm[1 : period + 1])

    dxs: List[Optional[float]] = [None] * n

    def _dx(tr_val: float, p_val: float, m_val: float) -> float:
        if tr_val <= 0.0:
            return 0.0
        plus_di = 100.0 * (p_val / tr_val)
        minus_di = 100.0 * (m_val / tr_val)
        denom = plus_di + minus_di
        if denom <= 0.0:
            return 0.0
        return 100.0 * abs(plus_di - minus_di) / denom

    dxs[period] = _dx(smooth_tr, smooth_plus, smooth_minus)

    for i in range(period + 1, n):
        smooth_tr = smooth_tr - (smooth_tr / period) + trs[i]
        smooth_plus = smooth_plus - (smooth_plus / period) + plus_dm[i]
        smooth_minus = smooth_minus - (smooth_minus / period) + minus_dm[i]
        dxs[i] = _dx(smooth_tr, smooth_plus, smooth_minus)

    first_adx_idx = 2 * period - 1
    dx_slice = [d for d in dxs[period : first_adx_idx + 1] if d is not None]
    if len(dx_slice) < period:
        return result

    prev_adx = sum(dx_slice) / period
    result[first_adx_idx] = prev_adx

    for i in range(first_adx_idx + 1, n):
        dx_val = dxs[i]
        if dx_val is None:
            continue
        curr_adx = ((prev_adx * (period - 1)) + dx_val) / period
        result[i] = curr_adx
        prev_adx = curr_adx

    return result
