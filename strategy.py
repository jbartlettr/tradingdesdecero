"""Motor de señales y gestión activa para la estrategia de 3 EMAs (30/50/100) en H1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from indicators import Bar, adx, atr, ema


@dataclass(frozen=True)
class IndicatorSnapshot:
    """Valores de indicadores en la última vela H1 cerrada."""

    bar: Bar
    ema30: float
    ema50: float
    ema100: float
    atr14: float
    adx14: float


@dataclass(frozen=True)
class EntrySignal:
    """Señal de entrada validada por todas las reglas técnicas."""

    pair: str
    side: str  # "buy" o "sell" (en dirección del par de señal)
    entry_price: float
    stop_loss: float
    risk_distance: float
    snapshot: IndicatorSnapshot
    trigger_reason: str


@dataclass(frozen=True)
class ManagementDecision:
    """Acción de gestión activa sobre una operación abierta."""

    action: str  # "HOLD", "MOVE_SL", "TAKE_PARTIAL", "CLOSE_ALL"
    new_stop_loss: Optional[float] = None
    partial_pct: float = 0.0
    reason: str = ""
    current_r: float = 0.0


def compute_indicators(
    bars: Sequence[Bar], config: Dict[str, Any]
) -> Dict[str, List[Optional[float]]]:
    """Calcula todas las series de indicadores requeridas por la estrategia."""
    closes = [b.close for b in bars]
    return {
        "ema30": ema(closes, int(config["ema_fast"])),
        "ema50": ema(closes, int(config["ema_mid"])),
        "ema100": ema(closes, int(config["ema_slow"])),
        "atr": atr(bars, int(config["atr_period"])),
        "adx": adx(bars, int(config["adx_period"])),
    }


def get_snapshot_at_index(
    bars: Sequence[Bar], series: Dict[str, List[Optional[float]]], idx: int
) -> Optional[IndicatorSnapshot]:
    """Devuelve el snapshot en el índice idx si todos los indicadores están disponibles."""
    if not bars or idx < 0 or idx >= len(bars):
        return None
    e30 = series["ema30"][idx]
    e50 = series["ema50"][idx]
    e100 = series["ema100"][idx]
    a14 = series["atr"][idx]
    x14 = series["adx"][idx]
    if None in (e30, e50, e100, a14, x14):
        return None
    return IndicatorSnapshot(
        bar=bars[idx],
        ema30=float(e30),
        ema50=float(e50),
        ema100=float(e100),
        atr14=float(a14),
        adx14=float(x14),
    )


def get_latest_snapshot(
    bars: Sequence[Bar], series: Dict[str, List[Optional[float]]]
) -> Optional[IndicatorSnapshot]:
    """Devuelve el snapshot de la última vela cerrada si todos los indicadores existen."""
    return get_snapshot_at_index(bars, series, len(bars) - 1)


def _count_ema100_crosses(
    bars: Sequence[Bar],
    ema100_series: Sequence[Optional[float]],
    end_idx: int,
    lookback: int = 20,
) -> int:
    """Cuenta cuántos cruces de cierre contra la EMA 100 hubo en las últimas N velas hasta end_idx."""
    start = max(1, end_idx - lookback + 1)
    crosses = 0
    prev_sign = 0
    for i in range(start, end_idx + 1):
        e100 = ema100_series[i]
        if e100 is None:
            continue
        diff = bars[i].close - e100
        sign = 1 if diff > 0 else (-1 if diff < 0 else 0)
        if sign != 0 and prev_sign != 0 and sign != prev_sign:
            crosses += 1
        if sign != 0:
            prev_sign = sign
    return crosses


def _check_rejection_or_engulfing(
    bar: Bar, prev_bar: Bar, side: str, ema30: float
) -> Optional[str]:
    """Evalúa gatillo objetivo al cierre de H1 (vela de rechazo o envolvente)."""
    candle_range = bar.high - bar.low
    if candle_range <= 0:
        return None

    body = abs(bar.close - bar.open)
    if side == "buy":
        if bar.close <= bar.open or bar.close <= ema30:
            return None
        lower_wick = min(bar.open, bar.close) - bar.low
        close_pos = (bar.close - bar.low) / candle_range
        is_engulfing = (
            prev_bar.close < prev_bar.open
            and bar.close >= prev_bar.open
            and bar.open <= prev_bar.close
        )
        is_rejection = lower_wick >= max(body * 0.5, candle_range * 0.25) and close_pos >= 0.60
        if is_engulfing:
            return "bullish_engulfing"
        if is_rejection:
            return "bullish_rejection"
        return None

    # Venta
    if bar.close >= bar.open or bar.close >= ema30:
        return None
    upper_wick = bar.high - max(bar.open, bar.close)
    close_pos = (bar.high - bar.close) / candle_range
    is_engulfing = (
        prev_bar.close > prev_bar.open
        and bar.close <= prev_bar.open
        and bar.open >= prev_bar.close
    )
    is_rejection = upper_wick >= max(body * 0.5, candle_range * 0.25) and close_pos >= 0.60
    if is_engulfing:
        return "bearish_engulfing"
    if is_rejection:
        return "bearish_rejection"
    return None


def evaluate_entry_signal_at_index(
    pair: str,
    bars: Sequence[Bar],
    series: Dict[str, List[Optional[float]]],
    idx: int,
    config: Dict[str, Any],
    pair_cfg: Dict[str, Any],
) -> tuple[Optional[EntrySignal], str]:
    """Evalúa todas las reglas del checklist técnico exactamente en la vela cerrada `idx` (sin lookahead)."""
    min_bars = int(config["ema_slow"]) + int(config["ema_slow_slope_lookback"]) + 25
    if idx + 1 < min_bars:
        return None, f"Historial insuficiente ({idx + 1} < {min_bars} velas)"

    snap = get_snapshot_at_index(bars, series, idx)
    if snap is None:
        return None, "Indicadores incompletos en la última vela"

    slope_lookback = int(config["ema_slow_slope_lookback"])
    ema100_prev = series["ema100"][idx - slope_lookback]
    if ema100_prev is None:
        return None, "Sin histórico suficiente para pendiente EMA100"

    # 1. Abanico ordenado + pendiente de EMA 100
    is_long_fan = (
        snap.bar.close > snap.ema30 > snap.ema50 > snap.ema100
        and snap.ema100 > ema100_prev
    )
    is_short_fan = (
        snap.bar.close < snap.ema30 < snap.ema50 < snap.ema100
        and snap.ema100 < ema100_prev
    )
    if not is_long_fan and not is_short_fan:
        return None, "Sin abanico ordenado (30/50/100) o EMA100 plana"

    side = "buy" if is_long_fan else "sell"

    # 2. Filtro anti-rango: cruces máximos de EMA 100 en las últimas 20 velas
    crosses = _count_ema100_crosses(bars, series["ema100"], end_idx=idx, lookback=20)
    max_crosses = int(config["max_ema100_crosses_last_20"])
    if crosses > max_crosses:
        return None, f"Mercado lateral: {crosses} cruces sobre EMA100 (máx {max_crosses})"

    # 3. Fuerza mínima por ADX(14) según par (EUR/GBP >= 25, resto >= 20)
    min_adx = float(pair_cfg["min_adx"])
    if snap.adx14 < min_adx:
        return None, f"ADX insuficiente ({snap.adx14:.2f} < {min_adx:.2f})"

    # 4. Retroceso en la zona EMA30–EMA50 sin tocar la EMA100
    pb_lookback = int(config["pullback_lookback_bars"])
    entered_zone = False
    for k in range(idx - pb_lookback + 1, idx + 1):
        b = bars[k]
        e30_k = series["ema30"][k]
        e100_k = series["ema100"][k]
        if e30_k is None or e100_k is None:
            return None, "Indicadores nulos en ventana de retroceso"

        if side == "buy":
            if b.low <= e100_k:
                return None, "Retroceso invalidado: precio tocó o perforó EMA100"
            if b.low <= e30_k:
                entered_zone = True
        else:
            if b.high >= e100_k:
                return None, "Retroceso invalidado: precio tocó o perforó EMA100"
            if b.high >= e30_k:
                entered_zone = True

    if not entered_zone:
        return None, "Sin retroceso reciente hacia la zona EMA30–EMA50"

    # 5. Gatillo objetivo al cierre de H1
    trigger = _check_rejection_or_engulfing(
        bars[idx], bars[idx - 1], side, snap.ema30
    )
    if trigger is None:
        return None, "Sin vela de confirmación (rechazo o envolvente) saliendo de EMA30"

    # 6. Stop Loss con colchón ATR y filtro de distancia máxima (<= 3 x ATR)
    sl_mult = float(config["sl_atr_multiplier"])
    max_sl_atr = float(config["max_sl_atr_distance"])
    entry = snap.bar.close
    stop_loss = (
        snap.ema100 - sl_mult * snap.atr14
        if side == "buy"
        else snap.ema100 + sl_mult * snap.atr14
    )
    risk_dist = (entry - stop_loss) if side == "buy" else (stop_loss - entry)
    if risk_dist <= 0 or snap.atr14 <= 0:
        return None, "Stop Loss inválido respecto al precio de entrada"

    if risk_dist > max_sl_atr * snap.atr14:
        return (
            None,
            f"SL demasiado lejano ({risk_dist / snap.atr14:.2f} ATR > {max_sl_atr:.2f} ATR)",
        )

    signal = EntrySignal(
        pair=pair,
        side=side,
        entry_price=entry,
        stop_loss=stop_loss,
        risk_distance=risk_dist,
        snapshot=snap,
        trigger_reason=trigger,
    )
    return signal, f"OK ({side.upper()} por {trigger}, ADX={snap.adx14:.1f})"


def evaluate_entry_signal(
    pair: str,
    bars: Sequence[Bar],
    config: Dict[str, Any],
    pair_cfg: Dict[str, Any],
) -> tuple[Optional[EntrySignal], str]:
    """Evalúa todas las reglas del checklist técnico sobre la última vela H1 cerrada."""
    min_bars = int(config["ema_slow"]) + int(config["ema_slow_slope_lookback"]) + 25
    if len(bars) < min_bars:
        return None, f"Historial insuficiente ({len(bars)} < {min_bars} velas)"

    series = compute_indicators(bars, config)
    return evaluate_entry_signal_at_index(pair, bars, series, len(bars) - 1, config, pair_cfg)


def evaluate_position_management(
    trade: Dict[str, Any],
    snapshot: IndicatorSnapshot,
    config: Dict[str, Any],
    pair_cfg: Dict[str, Any],
) -> ManagementDecision:
    """Aplica la gestión activa en 3 fases sobre una operación abierta."""
    side = trade["side"]
    entry = float(trade["entry_price"])
    initial_sl = float(trade["initial_sl"])
    current_sl = float(trade["current_sl"])
    be_moved = bool(trade.get("breakeven_moved", False))
    partial_taken = bool(trade.get("partial_taken", False))

    risk_dist = abs(entry - initial_sl)
    if risk_dist <= 0:
        return ManagementDecision("HOLD", reason="Distancia de riesgo nula")

    bar = snapshot.bar
    if side == "buy":
        current_r = (bar.close - entry) / risk_dist
        touched_ema100 = bar.low <= snapshot.ema100
        hit_current_sl = bar.low <= current_sl
    else:
        current_r = (entry - bar.close) / risk_dist
        touched_ema100 = bar.high >= snapshot.ema100
        hit_current_sl = bar.high >= current_sl

    # 0. Si el SL ya fue tocado en la vela cerrada (útil en modo signal_only / simulación)
    if hit_current_sl:
        return ManagementDecision(
            action="CLOSE_ALL",
            reason="STOP_LOSS_HIT",
            current_r=current_r,
        )

    # 1. Invalidación de tendencia: toque a la EMA 100
    if touched_ema100:
        return ManagementDecision(
            action="CLOSE_ALL",
            reason="EMA100_INVALIDATION",
            current_r=current_r,
        )

    # 2. Take Profit completo fijo (ej. EUR/GBP en +2.0R)
    fixed_tp_r = pair_cfg.get("fixed_full_tp_r")
    if fixed_tp_r is not None and current_r >= float(fixed_tp_r):
        return ManagementDecision(
            action="CLOSE_ALL",
            reason=f"FIXED_TP_{fixed_tp_r}R",
            current_r=current_r,
        )

    # Calcular candidato de SL (Breakeven + Trailing EMA50) si ya superó +1R o ya estaba en BE
    be_trigger_r = float(config["breakeven_trigger_r"])
    be_buffer = float(config["breakeven_buffer_atr"]) * snapshot.atr14
    trail_offset = float(config["trailing_atr_multiplier"]) * snapshot.atr14
    improved_sl: Optional[float] = None

    if be_moved or current_r >= be_trigger_r:
        if side == "buy":
            be_sl = entry + be_buffer
            trail_sl = snapshot.ema50 - trail_offset
            candidate = max(current_sl, be_sl, trail_sl)
            safe_ceiling = bar.close - 0.10 * snapshot.atr14
            new_sl = min(candidate, safe_ceiling)
            if new_sl > current_sl + 1e-8:
                improved_sl = new_sl
        else:
            be_sl = entry - be_buffer
            trail_sl = snapshot.ema50 + trail_offset
            candidate = min(current_sl, be_sl, trail_sl)
            safe_floor = bar.close + 0.10 * snapshot.atr14
            new_sl = max(candidate, safe_floor)
            if new_sl < current_sl - 1e-8:
                improved_sl = new_sl

    # 3. Toma parcial (ej. +1.5R en EUR/USD, USD/CHF, EUR/GBP) + ajuste inmediato de SL
    partial_r = pair_cfg.get("partial_tp_r")
    partial_pct = float(pair_cfg.get("partial_tp_pct") or 0.0)
    if (
        partial_r is not None
        and partial_pct > 0.0
        and not partial_taken
        and current_r >= float(partial_r)
    ):
        return ManagementDecision(
            action="TAKE_PARTIAL",
            new_stop_loss=improved_sl,
            partial_pct=partial_pct,
            reason=f"PARTIAL_TP_{partial_r}R",
            current_r=current_r,
        )

    # 4. Fase 0R a +1R: no mover SL
    if not be_moved and current_r < be_trigger_r:
        return ManagementDecision(
            action="HOLD",
            reason=f"Fase inicial ({current_r:.2f}R < {be_trigger_r:.2f}R)",
            current_r=current_r,
        )

    # 5. Breakeven (+1R) y Trailing Stop con EMA50 +/- 0.5 * ATR
    if improved_sl is not None:
        reason = "BREAKEVEN_AND_TRAIL" if not be_moved else "TRAILING_STOP_EMA50"
        return ManagementDecision(
            action="MOVE_SL",
            new_stop_loss=improved_sl,
            reason=reason,
            current_r=current_r,
        )

    return ManagementDecision(
        action="HOLD",
        reason=f"SL vigente óptimo ({current_r:.2f}R)",
        current_r=current_r,
    )
