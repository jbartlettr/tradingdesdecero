"""Gestión de riesgo, horarios de Guatemala, noticias y reglas de correlación."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class RiskApproval:
    """Resultado de la evaluación de riesgo antes de abrir una operación."""

    approved: bool
    allowed_risk_pct: float
    reason: str


def _parse_hhmm(value: str) -> time:
    hh, mm = value.split(":")
    return time(int(hh), int(mm))


def _in_time_window(now_t: time, start_t: time, end_t: time) -> bool:
    if start_t <= end_t:
        return start_t <= now_t <= end_t
    # Ventana que cruza medianoche
    return now_t >= start_t or now_t <= end_t


def check_trading_window(
    pair: str,
    now_utc: datetime,
    config: Dict[str, Any],
    pair_cfg: Dict[str, Any],
) -> Tuple[bool, str]:
    """Verifica día hábil, blackout de rollover y ventanas horarias locales (Guatemala)."""
    tz = ZoneInfo(config["timezone"])
    local_dt = now_utc.astimezone(tz)
    local_t = local_dt.time()

    # Evitar fines de semana en Forex (sábado completo; domingo antes de apertura Asia)
    weekday = local_dt.weekday()  # 0=lun ... 6=dom
    if weekday == 5:
        return False, "Fin de semana (sábado)"
    if weekday == 6 and local_t < time(16, 0):
        return False, "Mercado Forex cerrado (domingo previo a apertura)"
    if weekday == 4 and local_t >= time(15, 30):
        return False, "Cierre semanal de viernes"

    # Blackout de rollover diario (spread elevado)
    rb = config["rollover_blackout_local"]
    if _in_time_window(local_t, _parse_hhmm(rb["start"]), _parse_hhmm(rb["end"])):
        return (
            False,
            f"Horario de rollover prohibido ({rb['start']}–{rb['end']} {config['timezone']})",
        )

    # Ventanas permitidas por par
    sessions: List[List[str]] = pair_cfg.get("sessions_local", [])
    if sessions:
        allowed = any(
            _in_time_window(local_t, _parse_hhmm(start), _parse_hhmm(end))
            for start, end in sessions
        )
        if not allowed:
            return (
                False,
                f"Fuera de sesión operativa para {pair} ({local_t.strftime('%H:%M')} {config['timezone']})",
            )

    # Ventanas de noticias de alto impacto configuradas por el usuario (UTC)
    for event in config.get("news_blackout_utc", []):
        event_currencies = set(event.get("currencies", []))
        pair_currencies = set(pair.split("/"))
        if event_currencies and not (event_currencies & pair_currencies):
            continue
        start_dt = datetime.fromisoformat(event["start_utc"].replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(event["end_utc"].replace("Z", "+00:00"))
        if start_dt <= now_utc.astimezone(timezone.utc) <= end_dt:
            return False, f"Blackout por noticia de alto impacto: {event.get('title', 'N/A')}"

    return True, f"Ventana válida ({local_t.strftime('%H:%M')} {config['timezone']})"


def evaluate_risk_and_correlation(
    pair: str,
    side: str,
    state: Dict[str, Any],
    config: Dict[str, Any],
) -> RiskApproval:
    """Aplica circuit breakers diarios y las reglas de correlación de los 4 pares."""
    risk_cfg = config["risk"]
    open_trades: Dict[str, Dict[str, Any]] = state.get("open_trades", {})

    # 1. Ya existe una operación abierta en este par
    if pair in open_trades:
        return RiskApproval(False, 0.0, f"Ya existe una posición abierta en {pair}")

    # 2. Circuit breaker diario: pérdida diaria >= 2 % o >= 3 pérdidas consecutivas
    daily = state.get("daily_stats", {})
    daily_loss_pct = float(daily.get("realized_loss_pct", 0.0))
    consecutive_losses = int(daily.get("consecutive_losses", 0))

    if daily_loss_pct >= float(risk_cfg["max_daily_loss_pct"]):
        return RiskApproval(
            False,
            0.0,
            f"Límite diario de pérdida alcanzado ({daily_loss_pct:.2f}% >= {risk_cfg['max_daily_loss_pct']}%)",
        )
    if consecutive_losses >= int(risk_cfg["max_consecutive_losses"]):
        return RiskApproval(
            False,
            0.0,
            f"Pausa por racha negativa ({consecutive_losses} pérdidas seguidas)",
        )

    desired_risk = float(risk_cfg["default_risk_pct"])
    reduced_risk = float(risk_cfg["reduced_risk_pct"])
    max_total_risk = float(risk_cfg["max_total_open_risk_pct"])
    max_mirror_risk = float(risk_cfg["max_usd_mirror_block_risk_pct"])

    # Riesgo abierto total actual (si una operación ya está en breakeven, cuenta como 0 %)
    current_total_risk = sum(
        0.0 if t.get("breakeven_moved", False) else float(t.get("risk_pct", 0.0))
        for t in open_trades.values()
    )

    # 3. Bloque 1: Espejo USD (EUR/USD vs USD/CHF)
    if pair in ("EUR/USD", "USD/CHF"):
        mirror_pair = "USD/CHF" if pair == "EUR/USD" else "EUR/USD"
        if mirror_pair in open_trades:
            mirror_trade = open_trades[mirror_pair]
            # Bloquear misma dirección (compra+compra o venta+venta se cancelan)
            if mirror_trade["side"] == side:
                return RiskApproval(
                    False,
                    0.0,
                    f"Bloqueado: {pair} ({side}) contradice correlación espejo con {mirror_pair} ({mirror_trade['side']})",
                )
            # Direcciones opuestas = misma apuesta USD -> respetar tope combinado <= 1 %
            mirror_active_risk = (
                0.0
                if mirror_trade.get("breakeven_moved", False)
                else float(mirror_trade.get("risk_pct", 0.0))
            )
            remaining_mirror_budget = max_mirror_risk - mirror_active_risk
            if remaining_mirror_budget < reduced_risk:
                return RiskApproval(
                    False,
                    0.0,
                    f"Bloque espejo USD completo ({mirror_pair} ya ocupa {mirror_active_risk:.2f}%)",
                )
            desired_risk = min(desired_risk, remaining_mirror_budget)

    # 4. Bloque 2: EUR/GBP comparte exposición al EUR con EUR/USD
    if pair == "EUR/GBP" and "EUR/USD" in open_trades:
        if not open_trades["EUR/USD"].get("breakeven_moved", False):
            desired_risk = min(desired_risk, reduced_risk)

    # 5. Tope global de riesgo simultáneo (<= 2 %)
    remaining_global_budget = max_total_risk - current_total_risk
    if remaining_global_budget < reduced_risk:
        return RiskApproval(
            False,
            0.0,
            f"Tope global de riesgo abierto alcanzado ({current_total_risk:.2f}% / {max_total_risk:.2f}%)",
        )

    final_risk = min(desired_risk, remaining_global_budget)
    return RiskApproval(True, round(final_risk, 4), f"Riesgo aprobado: {final_risk:.2f}%")


def calculate_share_quantity(
    equity: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    max_notional_pct: float = 25.0,
    allow_fractional: bool = False,
) -> float:
    """Calcula la cantidad de acciones/ETFs para arriesgar exactamente risk_pct del capital."""
    risk_dollars = equity * (risk_pct / 100.0)
    per_share_risk = abs(entry_price - stop_loss)
    if risk_dollars <= 0 or per_share_risk <= 0 or entry_price <= 0:
        return 0.0

    raw_qty = risk_dollars / per_share_risk
    max_qty_by_notional = (equity * (max_notional_pct / 100.0)) / entry_price
    qty = min(raw_qty, max_qty_by_notional)

    if allow_fractional:
        return round(qty, 4)
    return float(int(qty))
