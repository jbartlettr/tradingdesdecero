#!/usr/bin/env python3
"""Motor de backtesting histórico multi-par (H1) sin lookahead para la estrategia 3 EMAs.

Reutiliza exactamente el mismo motor de reglas que el bot en vivo:
- strategy.py (EMA 30/50/100, ATR 14, ADX 14, retroceso sin toque a EMA 100,
  gatillo al cierre H1 y gestión en 3 fases).
- risk_manager.py (horarios de Guatemala, blackout de rollover, noticias,
  bloques de correlación EUR/USD-USD/CHF-EUR/GBP-AUD/JPY y frenos diarios).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from data_feed import fetch_h1_bars_yfinance
from indicators import Bar
from risk_manager import check_trading_window, evaluate_risk_and_correlation
from strategy import (
    compute_indicators,
    evaluate_entry_signal_at_index,
    evaluate_position_management,
    get_snapshot_at_index,
)


BASE_DIR = Path(__file__).resolve().parent

DEFAULT_SPREAD_PIPS: Dict[str, float] = {
    "EUR/USD": 1.0,
    "USD/CHF": 1.4,
    "EUR/GBP": 1.5,
    "AUD/JPY": 1.8,
}


@dataclass(frozen=True)
class ClosedTrade:
    """Registro completo de una operación simulada cerrada."""

    pair: str
    side: str
    opened_at: datetime
    closed_at: datetime
    entry_price: float
    initial_sl: float
    exit_price: float
    risk_pct: float
    risk_usd: float
    partial_taken: bool
    breakeven_moved: bool
    total_r: float
    pnl_usd: float
    equity_after: float
    trigger_reason: str
    exit_reason: str


@dataclass(frozen=True)
class MetricsSummary:
    """Métricas estadísticas globales o por par."""

    label: str
    trades: int
    wins: int
    losses: int
    breakevens: int
    win_rate_pct: float
    avg_win_r: float
    avg_loss_r: float
    expectancy_r: float
    profit_factor: float
    total_r: float
    net_pnl_usd: float
    max_win_streak: int
    max_loss_streak: int


def pip_size_for_pair(pair: str) -> float:
    return 0.01 if "JPY" in pair.upper() else 0.0001


def load_bars_from_csv(csv_path: Path) -> List[Bar]:
    """Carga velas H1 desde un CSV con columnas timestamp/date, open, high, low, close[, volume]."""
    bars: List[Bar] = []
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return bars
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        ts_col = cols.get("timestamp") or cols.get("datetime") or cols.get("date") or cols.get("time")
        if not ts_col:
            raise ValueError(f"CSV {csv_path} debe incluir columna timestamp/datetime/date.")

        for row in reader:
            raw_ts = row[ts_col].strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(raw_ts)
            dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
            bars.append(
                Bar(
                    timestamp=dt,
                    open=float(row[cols["open"]]),
                    high=float(row[cols["high"]]),
                    low=float(row[cols["low"]]),
                    close=float(row[cols["close"]]),
                    volume=float(row[cols["volume"]]) if "volume" in cols and row[cols["volume"]] else 0.0,
                )
            )
    bars.sort(key=lambda b: b.timestamp)
    return bars


def generate_synthetic_dataset(
    pairs: Sequence[str], n_bars: int = 1200, seed: int = 42
) -> Dict[str, List[Bar]]:
    """Genera un dataset H1 determinista con fases de tendencia, retrocesos y rangos (solo demo offline)."""
    rng = random.Random(seed)
    start_dt = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    base_prices = {
        "EUR/USD": 1.0800,
        "USD/CHF": 0.8900,
        "EUR/GBP": 0.8550,
        "AUD/JPY": 98.50,
    }
    dataset: Dict[str, List[Bar]] = {}

    for p_idx, pair in enumerate(pairs):
        pip = pip_size_for_pair(pair)
        price = base_prices.get(pair, 1.0000)
        bars: List[Bar] = []
        ts = start_dt

        for i in range(n_bars):
            # Saltar fines de semana (sábado y domingo)
            while ts.weekday() >= 5:
                ts += timedelta(hours=1)

            # Alternar regímenes: tendencia alcista -> rango -> tendencia bajista -> tendencia alcista
            phase = ((i + p_idx * 90) // 220) % 4
            if phase == 0:
                drift = 2.6 * pip
            elif phase == 1:
                drift = 0.0  # mercado lateral
            elif phase == 2:
                drift = -2.6 * pip
            else:
                drift = 2.2 * pip

            # Inyectar retrocesos periódicos suaves hacia zona EMA30-50 en fases tendenciales
            cycle_pos = i % 38
            if phase in (0, 2, 3) and cycle_pos in (24, 25, 26):
                move = -drift * 3.8 + rng.uniform(-1.5, 1.5) * pip
            elif phase in (0, 2, 3) and cycle_pos == 27:
                # Vela de rechazo retomando tendencia
                o = price
                c = price + drift * 4.5
                if drift > 0:
                    l = o - abs(drift) * 4.2
                    h = c + abs(drift) * 0.8
                else:
                    h = o + abs(drift) * 4.2
                    l = c - abs(drift) * 0.8
                bars.append(Bar(ts, o, h, l, c, 1500.0))
                price = c
                ts += timedelta(hours=1)
                continue
            else:
                noise = rng.uniform(-5.0, 5.0) * pip
                move = drift + noise

            o = price
            c = max(pip * 10, price + move)
            wick_up = rng.uniform(1.0, 5.0) * pip
            wick_dn = rng.uniform(1.0, 5.0) * pip
            h = max(o, c) + wick_up
            l = max(pip * 5, min(o, c) - wick_dn)
            bars.append(Bar(ts, o, h, l, c, 1000.0))
            price = c
            ts += timedelta(hours=1)

        dataset[pair] = bars
    return dataset


def compute_metrics(label: str, trades: Sequence[ClosedTrade]) -> MetricsSummary:
    """Calcula estadísticas estándar de desempeño sobre una lista de trades cerrados."""
    n = len(trades)
    if n == 0:
        return MetricsSummary(label, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)

    wins = [t for t in trades if t.total_r > 0.05]
    losses = [t for t in trades if t.total_r < -0.05]
    breakevens = n - len(wins) - len(losses)

    win_rate = (len(wins) / n) * 100.0
    avg_win_r = (sum(t.total_r for t in wins) / len(wins)) if wins else 0.0
    avg_loss_r = (sum(abs(t.total_r) for t in losses) / len(losses)) if losses else 0.0

    total_r = sum(t.total_r for t in trades)
    expectancy_r = total_r / n

    gross_profit = sum(t.pnl_usd for t in trades if t.pnl_usd > 0)
    gross_loss = abs(sum(t.pnl_usd for t in trades if t.pnl_usd < 0))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else 0.0

    net_pnl = sum(t.pnl_usd for t in trades)

    max_win_streak = 0
    max_loss_streak = 0
    cur_win = 0
    cur_loss = 0
    for t in trades:
        if t.total_r > 0.05:
            cur_win += 1
            cur_loss = 0
            max_win_streak = max(max_win_streak, cur_win)
        elif t.total_r < -0.05:
            cur_loss += 1
            cur_win = 0
            max_loss_streak = max(max_loss_streak, cur_loss)
        else:
            cur_win = 0
            cur_loss = 0

    return MetricsSummary(
        label=label,
        trades=n,
        wins=len(wins),
        losses=len(losses),
        breakevens=breakevens,
        win_rate_pct=round(win_rate, 2),
        avg_win_r=round(avg_win_r, 3),
        avg_loss_r=round(avg_loss_r, 3),
        expectancy_r=round(expectancy_r, 3),
        profit_factor=round(profit_factor, 2) if math.isfinite(profit_factor) else 999.99,
        total_r=round(total_r, 2),
        net_pnl_usd=round(net_pnl, 2),
        max_win_streak=max_win_streak,
        max_loss_streak=max_loss_streak,
    )


def run_backtest(
    bars_by_pair: Dict[str, List[Bar]],
    config: Dict[str, Any],
    initial_capital: float = 50000.0,
    spread_pips_map: Optional[Dict[str, float]] = None,
    slippage_pips: float = 0.3,
) -> Dict[str, Any]:
    """Ejecuta el backtest sincronizado barra a barra H1 sobre la cartera multi-par."""
    tz = ZoneInfo(config["timezone"])
    spreads = {**DEFAULT_SPREAD_PIPS, **(spread_pips_map or {})}

    # Precalcular indicadores una sola vez por par (evaluados estrictamente en idx sin lookahead)
    series_by_pair: Dict[str, Dict[str, List[Optional[float]]]] = {}
    ts_index_by_pair: Dict[str, Dict[datetime, int]] = {}
    all_timestamps = set()

    active_pairs = [
        pair
        for pair, pcfg in config["pairs"].items()
        if pcfg.get("enabled", True) and pair in bars_by_pair and bars_by_pair[pair]
    ]

    for pair in active_pairs:
        bars = bars_by_pair[pair]
        series_by_pair[pair] = compute_indicators(bars, config)
        ts_map = {b.timestamp: i for i, b in enumerate(bars)}
        ts_index_by_pair[pair] = ts_map
        all_timestamps.update(ts_map.keys())

    timeline = sorted(all_timestamps)

    equity = float(initial_capital)
    peak_equity = equity
    max_drawdown_pct = 0.0

    state: Dict[str, Any] = {
        "open_trades": {},
        "daily_stats": {
            "date": "",
            "realized_loss_pct": 0.0,
            "realized_pnl_usd": 0.0,
            "consecutive_losses": 0,
            "trades_closed_today": 0,
        },
    }

    closed_trades: List[ClosedTrade] = []
    equity_curve: List[Tuple[datetime, float, float]] = []
    diagnostics = {
        "signals_detected": 0,
        "blocked_by_session": 0,
        "blocked_by_correlation": 0,
        "blocked_by_daily_limit": 0,
    }

    def _update_drawdown(ts_now: datetime) -> None:
        nonlocal peak_equity, max_drawdown_pct
        if equity > peak_equity:
            peak_equity = equity
        dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        if dd_pct > max_drawdown_pct:
            max_drawdown_pct = dd_pct
        equity_curve.append((ts_now, round(equity, 2), round(dd_pct, 3)))

    def _record_daily_close(r_mult: float, risk_pct: float, pnl_usd: float) -> None:
        daily = state["daily_stats"]
        daily["trades_closed_today"] += 1
        daily["realized_pnl_usd"] = round(daily["realized_pnl_usd"] + pnl_usd, 2)
        if r_mult < -0.05:
            daily["realized_loss_pct"] = round(
                daily["realized_loss_pct"] + abs(r_mult) * risk_pct, 4
            )
            daily["consecutive_losses"] += 1
        elif r_mult > 0.05:
            daily["consecutive_losses"] = 0

    for ts in timeline:
        # El cierre de la vela H1 ocurre 1 hora después de su timestamp de apertura
        close_ts = ts + timedelta(hours=1)
        today_local = close_ts.astimezone(tz).strftime("%Y-%m-%d")
        if state["daily_stats"]["date"] != today_local:
            state["daily_stats"] = {
                "date": today_local,
                "realized_loss_pct": 0.0,
                "realized_pnl_usd": 0.0,
                "consecutive_losses": 0,
                "trades_closed_today": 0,
            }

        # 1. Gestionar posiciones abiertas en esta vela cerrada
        for pair in list(state["open_trades"].keys()):
            idx = ts_index_by_pair[pair].get(ts)
            if idx is None:
                continue
            bars = bars_by_pair[pair]
            snap = get_snapshot_at_index(bars, series_by_pair[pair], idx)
            if snap is None:
                continue

            trade = state["open_trades"][pair]
            pair_cfg = config["pairs"][pair]
            decision = evaluate_position_management(trade, snap, config, pair_cfg)

            half_friction = 0.5 * (spreads.get(pair, 1.5) + slippage_pips) * pip_size_for_pair(pair)
            side = trade["side"]
            entry = float(trade["entry_price"])
            risk_dist = abs(entry - float(trade["initial_sl"]))

            def _r_at_exit(raw_exit: float) -> Tuple[float, float]:
                adj_exit = (raw_exit - half_friction) if side == "buy" else (raw_exit + half_friction)
                r_val = (
                    (adj_exit - entry) / risk_dist
                    if side == "buy"
                    else (entry - adj_exit) / risk_dist
                )
                return adj_exit, r_val

            if decision.action == "CLOSE_ALL":
                raw_exit = (
                    float(trade["current_sl"])
                    if decision.reason == "STOP_LOSS_HIT"
                    else snap.bar.close
                )
                adj_exit, rem_r = _r_at_exit(raw_exit)
                rem_frac = float(trade["remaining_fraction"])
                risk_usd = float(trade["risk_usd"])
                rem_pnl = risk_usd * rem_frac * rem_r
                equity += rem_pnl

                total_r = float(trade["realized_r"]) + rem_frac * rem_r
                total_pnl = float(trade["realized_pnl_usd"]) + rem_pnl
                _record_daily_close(total_r, float(trade["risk_pct"]), total_pnl)
                _update_drawdown(close_ts)

                closed_trades.append(
                    ClosedTrade(
                        pair=pair,
                        side=side,
                        opened_at=trade["opened_at"],
                        closed_at=close_ts,
                        entry_price=entry,
                        initial_sl=float(trade["initial_sl"]),
                        exit_price=adj_exit,
                        risk_pct=float(trade["risk_pct"]),
                        risk_usd=risk_usd,
                        partial_taken=bool(trade["partial_taken"]),
                        breakeven_moved=bool(trade["breakeven_moved"]),
                        total_r=round(total_r, 3),
                        pnl_usd=round(total_pnl, 2),
                        equity_after=round(equity, 2),
                        trigger_reason=trade["trigger_reason"],
                        exit_reason=decision.reason,
                    )
                )
                del state["open_trades"][pair]

            elif decision.action == "TAKE_PARTIAL":
                part_frac = float(trade["remaining_fraction"]) * decision.partial_pct
                _, part_r = _r_at_exit(snap.bar.close)
                part_pnl = float(trade["risk_usd"]) * part_frac * part_r
                equity += part_pnl
                trade["realized_r"] = float(trade["realized_r"]) + part_frac * part_r
                trade["realized_pnl_usd"] = float(trade["realized_pnl_usd"]) + part_pnl
                trade["remaining_fraction"] = float(trade["remaining_fraction"]) - part_frac
                trade["partial_taken"] = True
                if decision.new_stop_loss is not None:
                    trade["current_sl"] = decision.new_stop_loss
                    trade["breakeven_moved"] = True
                _update_drawdown(close_ts)

            elif decision.action == "MOVE_SL" and decision.new_stop_loss is not None:
                trade["current_sl"] = decision.new_stop_loss
                trade["breakeven_moved"] = True

        # 2. Evaluar nuevas señales de entrada en los 4 pares
        for pair in active_pairs:
            if pair in state["open_trades"]:
                continue
            idx = ts_index_by_pair[pair].get(ts)
            if idx is None:
                continue

            pair_cfg = config["pairs"][pair]
            signal, _ = evaluate_entry_signal_at_index(
                pair, bars_by_pair[pair], series_by_pair[pair], idx, config, pair_cfg
            )
            if signal is None:
                continue

            diagnostics["signals_detected"] += 1

            ok_window, _ = check_trading_window(pair, close_ts, config, pair_cfg)
            if not ok_window:
                diagnostics["blocked_by_session"] += 1
                continue

            risk_eval = evaluate_risk_and_correlation(pair, signal.side, state, config)
            if not risk_eval.approved:
                if "Límite diario" in risk_eval.reason or "racha negativa" in risk_eval.reason:
                    diagnostics["blocked_by_daily_limit"] += 1
                else:
                    diagnostics["blocked_by_correlation"] += 1
                continue

            half_friction = 0.5 * (spreads.get(pair, 1.5) + slippage_pips) * pip_size_for_pair(pair)
            adj_entry = (
                signal.entry_price + half_friction
                if signal.side == "buy"
                else signal.entry_price - half_friction
            )
            # Verificar que tras el spread el SL siga del lado correcto
            if (signal.side == "buy" and signal.stop_loss >= adj_entry) or (
                signal.side == "sell" and signal.stop_loss <= adj_entry
            ):
                continue

            risk_usd = equity * (risk_eval.allowed_risk_pct / 100.0)
            state["open_trades"][pair] = {
                "pair": pair,
                "side": signal.side,
                "entry_price": adj_entry,
                "initial_sl": signal.stop_loss,
                "current_sl": signal.stop_loss,
                "risk_pct": risk_eval.allowed_risk_pct,
                "risk_usd": risk_usd,
                "remaining_fraction": 1.0,
                "realized_r": 0.0,
                "realized_pnl_usd": 0.0,
                "breakeven_moved": False,
                "partial_taken": False,
                "opened_at": close_ts,
                "trigger_reason": signal.trigger_reason,
            }

    # 3. Cerrar posiciones aún abiertas al final del historial (mark-to-market)
    for pair in list(state["open_trades"].keys()):
        trade = state["open_trades"][pair]
        last_bar = bars_by_pair[pair][-1]
        close_ts = last_bar.timestamp + timedelta(hours=1)
        side = trade["side"]
        entry = float(trade["entry_price"])
        risk_dist = abs(entry - float(trade["initial_sl"]))
        rem_r = (
            (last_bar.close - entry) / risk_dist
            if side == "buy"
            else (entry - last_bar.close) / risk_dist
        )
        rem_frac = float(trade["remaining_fraction"])
        rem_pnl = float(trade["risk_usd"]) * rem_frac * rem_r
        equity += rem_pnl
        total_r = float(trade["realized_r"]) + rem_frac * rem_r
        total_pnl = float(trade["realized_pnl_usd"]) + rem_pnl
        _update_drawdown(close_ts)

        closed_trades.append(
            ClosedTrade(
                pair=pair,
                side=side,
                opened_at=trade["opened_at"],
                closed_at=close_ts,
                entry_price=entry,
                initial_sl=float(trade["initial_sl"]),
                exit_price=last_bar.close,
                risk_pct=float(trade["risk_pct"]),
                risk_usd=float(trade["risk_usd"]),
                partial_taken=bool(trade["partial_taken"]),
                breakeven_moved=bool(trade["breakeven_moved"]),
                total_r=round(total_r, 3),
                pnl_usd=round(total_pnl, 2),
                equity_after=round(equity, 2),
                trigger_reason=trade["trigger_reason"],
                exit_reason="END_OF_DATA",
            )
        )
        del state["open_trades"][pair]

    global_metrics = compute_metrics("CARTERA GLOBAL", closed_trades)
    per_pair_metrics = {
        pair: compute_metrics(pair, [t for t in closed_trades if t.pair == pair])
        for pair in active_pairs
    }
    total_return_pct = ((equity - initial_capital) / initial_capital) * 100.0

    return {
        "initial_capital": round(initial_capital, 2),
        "final_equity": round(equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "global_metrics": global_metrics,
        "per_pair_metrics": per_pair_metrics,
        "diagnostics": diagnostics,
        "trades": closed_trades,
        "equity_curve": equity_curve,
    }


def export_results(results: Dict[str, Any], output_dir: Path) -> Tuple[Path, Path]:
    """Guarda backtest_trades.csv y backtest_equity.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = output_dir / "backtest_trades.csv"
    equity_path = output_dir / "backtest_equity.csv"

    with trades_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "pair",
                "side",
                "opened_at_utc",
                "closed_at_utc",
                "entry_price",
                "initial_sl",
                "exit_price",
                "risk_pct",
                "risk_usd",
                "partial_taken",
                "breakeven_moved",
                "total_r",
                "pnl_usd",
                "equity_after",
                "trigger_reason",
                "exit_reason",
            ]
        )
        for t in results["trades"]:
            writer.writerow(
                [
                    t.pair,
                    t.side,
                    t.opened_at.isoformat(),
                    t.closed_at.isoformat(),
                    round(t.entry_price, 5),
                    round(t.initial_sl, 5),
                    round(t.exit_price, 5),
                    t.risk_pct,
                    round(t.risk_usd, 2),
                    t.partial_taken,
                    t.breakeven_moved,
                    t.total_r,
                    t.pnl_usd,
                    t.equity_after,
                    t.trigger_reason,
                    t.exit_reason,
                ]
            )

    with equity_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp_utc", "equity_usd", "drawdown_pct"])
        for ts, eq, dd in results["equity_curve"]:
            writer.writerow([ts.isoformat(), eq, dd])

    return trades_path, equity_path


def format_report(results: Dict[str, Any], source_label: str) -> str:
    """Formatea un reporte claro y legible para consola."""
    gm: MetricsSummary = results["global_metrics"]
    diag = results["diagnostics"]

    lines = [
        "=" * 78,
        f"BACKTEST H1 — ESTRATEGIA 3 EMAs (30/50/100) + ATR + ADX | Fuente: {source_label}",
        "=" * 78,
        f"Capital inicial : {results['initial_capital']:,.2f} USD",
        f"Capital final   : {results['final_equity']:,.2f} USD ({results['total_return_pct']:+.2f}%)",
        f"Max Drawdown    : {results['max_drawdown_pct']:.2f}%",
        f"Operaciones     : {gm.trades} (Ganadas: {gm.wins} | Perdidas: {gm.losses} | BE: {gm.breakevens})",
        f"Tasa de acierto : {gm.win_rate_pct:.2f}%",
        f"Media ganadora  : +{gm.avg_win_r:.3f} R | Media perdedora: -{gm.avg_loss_r:.3f} R",
        f"Esperanza (R)   : {gm.expectancy_r:+.3f} R/trade | Total: {gm.total_r:+.2f} R",
        f"Profit Factor   : {gm.profit_factor:.2f}",
        f"Rachas máx.     : +{gm.max_win_streak} ganadoras / -{gm.max_loss_streak} perdedoras",
        "-" * 78,
        "IMPACTO DE FILTROS DEL CHECKLIST:",
        f"  Señales técnicas detectadas   : {diag['signals_detected']}",
        f"  Omitidas por horario/rollover : {diag['blocked_by_session']}",
        f"  Bloqueadas por correlación    : {diag['blocked_by_correlation']}",
        f"  Bloqueadas por freno diario   : {diag['blocked_by_daily_limit']}",
        "-" * 78,
        f"{'PAR':<10} {'TRADES':>6} {'WIN%':>7} {'PF':>6} {'ESP(R)':>8} {'TOTAL R':>8} {'PNL USD':>12}",
        "-" * 78,
    ]

    for pair, pm in results["per_pair_metrics"].items():
        lines.append(
            f"{pair:<10} {pm.trades:>6} {pm.win_rate_pct:>6.1f}% {pm.profit_factor:>6.2f} "
            f"{pm.expectancy_r:>+8.3f} {pm.total_r:>+8.2f} {pm.net_pnl_usd:>+12.2f}"
        )

    # Veredicto según criterios mínimos antes de pasar a demo/real
    passed_sample = gm.trades >= 50
    passed_exp = gm.expectancy_r > 0
    passed_pf = gm.profit_factor >= 1.2
    passed_dd = results["max_drawdown_pct"] <= 15.0
    all_ok = passed_sample and passed_exp and passed_pf and passed_dd

    lines.extend(
        [
            "-" * 78,
            "CRITERIO DE APROBACIÓN PREVIO A DEMO/REAL:",
            f"  [{'OK' if passed_sample else 'NO'}] Muestra suficiente (>= 50 trades): {gm.trades}",
            f"  [{'OK' if passed_exp else 'NO'}] Esperanza matemática > 0 R: {gm.expectancy_r:+.3f} R",
            f"  [{'OK' if passed_pf else 'NO'}] Profit Factor >= 1.20: {gm.profit_factor:.2f}",
            f"  [{'OK' if passed_dd else 'NO'}] Max Drawdown <= 15.0%: {results['max_drawdown_pct']:.2f}%",
            f"  VEREDICTO: {'APROBADO PARA PRUEBA EN DEMO' if all_ok else 'NO APROBADO AÚN (revisar pares/parámetros antes de operar)'}",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtesting histórico H1 para AUD/JPY, EUR/USD, EUR/GBP y USD/CHF."
    )
    parser.add_argument("--config", default=str(BASE_DIR / "config.json"))
    parser.add_argument(
        "--period",
        default="730d",
        help="Periodo histórico para yfinance (máx. 730d en velas 1h).",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=50000.0,
        help="Capital inicial simulado en USD (default: 50000).",
    )
    parser.add_argument(
        "--slippage-pips",
        type=float,
        default=0.3,
        help="Deslizamiento promedio en pips por operación (default: 0.3).",
    )
    parser.add_argument(
        "--csv-dir",
        default="",
        help="Carpeta opcional con CSV históricos (EURUSD.csv, USDCHF.csv, EURGBP.csv, AUDJPY.csv).",
    )
    parser.add_argument(
        "--pairs",
        default="",
        help="Subconjunto opcional separado por coma (ej: 'EUR/USD,AUD/JPY').",
    )
    parser.add_argument(
        "--output-dir",
        default=str(BASE_DIR / "logs"),
        help="Carpeta donde guardar backtest_trades.csv y backtest_equity.csv.",
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Ejecuta una demostración offline con datos H1 sintéticos para verificar el motor.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as fh:
        config = json.load(fh)

    if args.pairs:
        selected = {p.strip().upper() for p in args.pairs.split(",") if p.strip()}
        for pair in list(config["pairs"].keys()):
            if pair.upper() not in selected:
                config["pairs"][pair]["enabled"] = False

    enabled_pairs = [p for p, cfg in config["pairs"].items() if cfg.get("enabled", True)]
    bars_by_pair: Dict[str, List[Bar]] = {}

    if args.synthetic_demo:
        source_label = "Datos sintéticos H1 (DEMO OFFLINE)"
        bars_by_pair = generate_synthetic_dataset(enabled_pairs)
    elif args.csv_dir:
        csv_dir = Path(args.csv_dir)
        source_label = f"CSV local ({csv_dir})"
        for pair in enabled_pairs:
            fname = pair.replace("/", "") + ".csv"
            fpath = csv_dir / fname
            if not fpath.exists():
                print(f"[AVISO] No se encontró {fpath}; omitiendo {pair}.")
                continue
            bars_by_pair[pair] = load_bars_from_csv(fpath)
    else:
        source_label = f"Yahoo Finance ({args.period}, H1)"
        for pair in enabled_pairs:
            symbol = config["pairs"][pair]["signal_symbol"]
            print(f"Descargando velas H1 de {pair} ({symbol}, {args.period})...")
            bars_by_pair[pair] = fetch_h1_bars_yfinance(symbol, period=args.period, interval="1h")

    results = run_backtest(
        bars_by_pair=bars_by_pair,
        config=config,
        initial_capital=args.initial_capital,
        slippage_pips=args.slippage_pips,
    )
    print(format_report(results, source_label))

    trades_path, equity_path = export_results(results, Path(args.output_dir))
    print(f"Archivos exportados:\n  - {trades_path}\n  - {equity_path}")


if __name__ == "__main__":
    main()
