#!/usr/bin/env python3
"""Bot automatizado de la estrategia 3 EMAs (30/50/100) en H1 para Alpaca.

Pares configurados: AUD/JPY, EUR/USD, EUR/GBP y USD/CHF.
- Calcula indicadores y señales sobre velas H1 cerradas (EMA 30/50/100, ATR 14, ADX 14).
- Aplica horarios de Guatemala (UTC-6), blackout de rollover, noticias y reglas de correlación.
- Ejecuta en Alpaca Paper Trading los pares con proxy ETF directo (FXE para EUR/USD,
  FXF invertido para USD/CHF) y registra señales completas en modo signal_only para los
  cruces que Alpaca no soporta directamente (EUR/GBP, AUD/JPY).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from broker_alpaca import AlpacaBroker, map_fx_signal_to_alpaca, map_fx_stop_to_alpaca
from data_feed import fetch_h1_bars_yfinance, fetch_latest_price_yfinance
from indicators import Bar
from risk_manager import (
    calculate_share_quantity,
    check_trading_window,
    evaluate_risk_and_correlation,
)
from state_store import StateStore
from strategy import (
    compute_indicators,
    evaluate_entry_signal,
    evaluate_position_management,
    get_latest_snapshot,
)


BASE_DIR = Path(__file__).resolve().parent


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("alpaca_ema_bot")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger


def load_dotenv_if_available(env_path: Path) -> None:
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path)
    except ImportError:
        # Cargador mínimo sin dependencias externas
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def run_cycle(
    config: Dict[str, Any],
    broker: AlpacaBroker,
    store: StateStore,
    logger: logging.Logger,
    now_utc: Optional[datetime] = None,
    bar_fetcher: Callable[[str, str, str, Optional[datetime]], List[Bar]] = fetch_h1_bars_yfinance,
    price_fetcher: Callable[[str], Optional[float]] = fetch_latest_price_yfinance,
) -> Dict[str, Any]:
    """Ejecuta un ciclo completo al cierre de vela H1: gestión de abiertas + búsqueda de entradas."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    tz = ZoneInfo(config["timezone"])
    today_local = now.astimezone(tz).strftime("%Y-%m-%d")
    state = store.load(today_local)
    equity = broker.get_equity()
    summary: Dict[str, Any] = {"timestamp_utc": now.isoformat(), "equity": equity, "actions": []}

    logger.info(
        "=== Inicio de ciclo H1 (%s | %s) | Equity=%.2f USD ===",
        now.strftime("%Y-%m-%d %H:%M UTC"),
        now.astimezone(tz).strftime("%H:%M %Z"),
        equity,
    )

    # 1. Gestionar primero todas las operaciones abiertas
    for pair in list(state["open_trades"].keys()):
        pair_cfg = config["pairs"].get(pair)
        if not pair_cfg:
            continue
        trade = state["open_trades"][pair]
        bars = bar_fetcher(
            pair_cfg["signal_symbol"], config["history_period"], config["timeframe"], now
        )
        if not bars:
            logger.warning("[%s] Sin velas H1 para gestión activa.", pair)
            continue
        series = compute_indicators(bars, config)
        snap = get_latest_snapshot(bars, series)
        if snap is None:
            continue

        exec_mode = trade["execution_mode"]
        alpaca_symbol = trade.get("alpaca_symbol") or ""

        # Si era una orden en Alpaca y ya fue cerrada por el Stop Loss en el bróker
        if exec_mode == "alpaca_etf" and alpaca_symbol and not broker.has_open_position(alpaca_symbol):
            logger.info("[%s] Posición %s ya cerrada en Alpaca (SL ejecutado).", pair, alpaca_symbol)
            store.record_trade_closure(
                state,
                r_multiple=-1.0 if not trade.get("breakeven_moved") else 0.0,
                risk_pct=float(trade["risk_pct"]),
                pnl_usd=0.0,
            )
            store.append_journal(
                now,
                pair,
                exec_mode,
                alpaca_symbol,
                "BROKER_CLOSED",
                trade["side"],
                float(trade["remaining_qty"]),
                snap.bar.close,
                float(trade["current_sl"]),
                float(trade["risk_pct"]),
                0.0,
                "Detectada cerrada en Alpaca",
            )
            del state["open_trades"][pair]
            summary["actions"].append(f"{pair}:BROKER_CLOSED")
            continue

        decision = evaluate_position_management(trade, snap, config, pair_cfg)
        logger.info(
            "[%s] Gestión -> %s (%s | R=%.2f)",
            pair,
            decision.action,
            decision.reason,
            decision.current_r,
        )

        if decision.action == "CLOSE_ALL":
            if exec_mode == "alpaca_etf" and alpaca_symbol:
                broker.close_full_position(alpaca_symbol)
            pnl_est = (
                equity * (float(trade["risk_pct"]) / 100.0) * decision.current_r
            )
            store.record_trade_closure(
                state, decision.current_r, float(trade["risk_pct"]), pnl_est
            )
            store.append_journal(
                now,
                pair,
                exec_mode,
                alpaca_symbol,
                "CLOSE_ALL",
                trade["side"],
                float(trade["remaining_qty"]),
                snap.bar.close,
                float(trade["current_sl"]),
                float(trade["risk_pct"]),
                decision.current_r,
                decision.reason,
            )
            del state["open_trades"][pair]
            summary["actions"].append(f"{pair}:CLOSE_ALL:{decision.reason}")

        elif decision.action == "TAKE_PARTIAL":
            rem_qty = float(trade["remaining_qty"])
            qty_close = int(rem_qty * decision.partial_pct) if exec_mode == "alpaca_etf" else round(rem_qty * decision.partial_pct, 4)
            new_rem = rem_qty - qty_close
            if decision.new_stop_loss is not None:
                trade["current_sl"] = decision.new_stop_loss
                trade["breakeven_moved"] = True
                if exec_mode == "alpaca_etf" and alpaca_symbol:
                    trade["alpaca_sl"] = map_fx_stop_to_alpaca(
                        float(trade["entry_price"]),
                        decision.new_stop_loss,
                        float(trade["alpaca_entry"]),
                        trade["alpaca_side"],
                        bool(trade.get("invert_side", False)),
                    )
            if exec_mode == "alpaca_etf" and alpaca_symbol and qty_close > 0:
                broker.close_partial_position(
                    alpaca_symbol,
                    trade["alpaca_side"],
                    qty_close,
                    new_rem,
                    float(trade["alpaca_sl"]),
                )
            trade["partial_taken"] = True
            trade["remaining_qty"] = new_rem
            store.append_journal(
                now,
                pair,
                exec_mode,
                alpaca_symbol,
                "TAKE_PARTIAL",
                trade["side"],
                qty_close,
                snap.bar.close,
                float(trade["current_sl"]),
                float(trade["risk_pct"]),
                decision.current_r,
                decision.reason,
            )
            summary["actions"].append(f"{pair}:TAKE_PARTIAL:{qty_close}")

        elif decision.action == "MOVE_SL" and decision.new_stop_loss is not None:
            trade["current_sl"] = decision.new_stop_loss
            trade["breakeven_moved"] = True
            if exec_mode == "alpaca_etf" and alpaca_symbol:
                new_alpaca_sl = map_fx_stop_to_alpaca(
                    float(trade["entry_price"]),
                    decision.new_stop_loss,
                    float(trade["alpaca_entry"]),
                    trade["alpaca_side"],
                    bool(trade.get("invert_side", False)),
                )
                trade["alpaca_sl"] = new_alpaca_sl
                broker.replace_stop_loss(
                    alpaca_symbol,
                    trade["alpaca_side"],
                    float(trade["remaining_qty"]),
                    new_alpaca_sl,
                )
            store.append_journal(
                now,
                pair,
                exec_mode,
                alpaca_symbol,
                "MOVE_SL",
                trade["side"],
                float(trade["remaining_qty"]),
                snap.bar.close,
                decision.new_stop_loss,
                float(trade["risk_pct"]),
                decision.current_r,
                decision.reason,
            )
            summary["actions"].append(f"{pair}:MOVE_SL:{decision.new_stop_loss:.5f}")

    # 2. Evaluar nuevas señales en los 4 pares configurados
    us_market_open = broker.is_us_market_open()
    require_open = bool(config["alpaca_execution"]["require_us_market_open"])
    allow_shorting = bool(config["alpaca_execution"]["allow_shorting"])
    allow_fractional = bool(config["alpaca_execution"]["use_fractional_shares"])
    max_notional_pct = float(config["risk"]["max_notional_pct_per_trade"])

    for pair, pair_cfg in config["pairs"].items():
        if not pair_cfg.get("enabled", True):
            continue
        if pair in state["open_trades"]:
            continue

        ok_window, window_msg = check_trading_window(pair, now, config, pair_cfg)
        if not ok_window:
            logger.info("[%s] Omitido -> %s", pair, window_msg)
            continue

        bars = bar_fetcher(
            pair_cfg["signal_symbol"], config["history_period"], config["timeframe"], now
        )
        signal, diag = evaluate_entry_signal(pair, bars, config, pair_cfg)
        if signal is None:
            logger.info("[%s] Sin entrada -> %s", pair, diag)
            continue

        risk_eval = evaluate_risk_and_correlation(pair, signal.side, state, config)
        if not risk_eval.approved:
            logger.info("[%s] Señal bloqueada por riesgo/correlación -> %s", pair, risk_eval.reason)
            continue

        exec_cfg = pair_cfg["execution"]
        exec_mode = exec_cfg["mode"]

        if exec_mode == "alpaca_etf":
            alpaca_symbol = exec_cfg["alpaca_symbol"]
            invert_side = bool(exec_cfg.get("invert_side", False))

            if require_open and not us_market_open:
                logger.info(
                    "[%s] Señal %s válida, pero el mercado de EE. UU. en Alpaca está cerrado.",
                    pair,
                    signal.side.upper(),
                )
                continue

            etf_price = price_fetcher(alpaca_symbol)
            if etf_price is None:
                logger.warning("[%s] No se pudo obtener precio actual de %s.", pair, alpaca_symbol)
                continue

            mapped = map_fx_signal_to_alpaca(
                signal.side,
                signal.entry_price,
                signal.stop_loss,
                alpaca_symbol,
                etf_price,
                invert_side=invert_side,
            )

            can_trade, trade_reason = broker.can_trade_symbol(
                mapped.alpaca_symbol, mapped.alpaca_side, allow_shorting=allow_shorting
            )
            if not can_trade:
                logger.warning("[%s] No ejecutable en Alpaca -> %s", pair, trade_reason)
                continue

            qty = calculate_share_quantity(
                equity=equity,
                risk_pct=risk_eval.allowed_risk_pct,
                entry_price=mapped.entry_price,
                stop_loss=mapped.stop_loss,
                max_notional_pct=max_notional_pct,
                allow_fractional=allow_fractional,
            )
            if qty <= 0:
                logger.warning("[%s] Cantidad calculada = 0 para %s.", pair, alpaca_symbol)
                continue

            order_id = broker.submit_entry_with_stop(
                mapped.alpaca_symbol, mapped.alpaca_side, qty, mapped.stop_loss
            )
            state["open_trades"][pair] = {
                "pair": pair,
                "side": signal.side,
                "entry_price": signal.entry_price,
                "initial_sl": signal.stop_loss,
                "current_sl": signal.stop_loss,
                "risk_pct": risk_eval.allowed_risk_pct,
                "execution_mode": exec_mode,
                "alpaca_symbol": mapped.alpaca_symbol,
                "alpaca_side": mapped.alpaca_side,
                "alpaca_entry": mapped.entry_price,
                "alpaca_sl": mapped.stop_loss,
                "invert_side": invert_side,
                "initial_qty": qty,
                "remaining_qty": qty,
                "order_id": order_id,
                "breakeven_moved": False,
                "partial_taken": False,
                "opened_at_utc": now.isoformat(),
            }
            store.append_journal(
                now,
                pair,
                exec_mode,
                mapped.alpaca_symbol,
                "ENTRY",
                mapped.alpaca_side,
                qty,
                mapped.entry_price,
                mapped.stop_loss,
                risk_eval.allowed_risk_pct,
                0.0,
                f"{diag} | invert={invert_side}",
            )
            summary["actions"].append(
                f"{pair}:ENTRY:{mapped.alpaca_symbol}:{mapped.alpaca_side}:{qty}"
            )
        else:
            # Modo signal_only (cruces Forex sin ETF 1:1 en Alpaca, p. ej. AUD/JPY y EUR/GBP)
            risk_usd = round(equity * (risk_eval.allowed_risk_pct / 100.0), 2)
            state["open_trades"][pair] = {
                "pair": pair,
                "side": signal.side,
                "entry_price": signal.entry_price,
                "initial_sl": signal.stop_loss,
                "current_sl": signal.stop_loss,
                "risk_pct": risk_eval.allowed_risk_pct,
                "execution_mode": "signal_only",
                "alpaca_symbol": "",
                "initial_qty": 1.0,
                "remaining_qty": 1.0,
                "breakeven_moved": False,
                "partial_taken": False,
                "opened_at_utc": now.isoformat(),
            }
            logger.info(
                "[%s] SEÑAL FOREX (signal_only) -> %s @ %.5f | SL=%.5f | Riesgo=%.2f%% (%.2f USD) | %s",
                pair,
                signal.side.upper(),
                signal.entry_price,
                signal.stop_loss,
                risk_eval.allowed_risk_pct,
                risk_usd,
                diag,
            )
            store.append_journal(
                now,
                pair,
                "signal_only",
                "",
                "SIGNAL_ENTRY",
                signal.side,
                1.0,
                signal.entry_price,
                signal.stop_loss,
                risk_eval.allowed_risk_pct,
                0.0,
                f"{diag} | riesgo={risk_usd} USD",
            )
            summary["actions"].append(f"{pair}:SIGNAL_ONLY:{signal.side}")

    store.save(state)
    logger.info("=== Fin de ciclo H1 | Acciones: %s ===", summary["actions"] or "ninguna")
    return summary


def seconds_until_next_h1_close(now_utc: Optional[datetime] = None, buffer_sec: int = 15) -> float:
    """Calcula segundos hasta el próximo cierre de vela H1 (+ buffer para datos consolidados)."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    target = next_hour + timedelta(seconds=buffer_sec)
    return max(5.0, (target - now).total_seconds())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bot H1 de 3 EMAs (30/50/100) + ATR + ADX para Alpaca."
    )
    parser.add_argument(
        "--config",
        default=str(BASE_DIR / "config.json"),
        help="Ruta al archivo config.json",
    )
    parser.add_argument(
        "--check-connection",
        action="store_true",
        help="Prueba la conexión con Alpaca y muestra el saldo/posiciones.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula toda la lógica y decisiones sin enviar órdenes reales/paper a Alpaca.",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Mantiene el bot corriendo y ejecuta automáticamente al cierre de cada vela H1.",
    )
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="Seguro explícito requerido si ALPACA_PAPER=false (dinero real).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv_if_available(BASE_DIR / ".env")
    logger = setup_logging(BASE_DIR / "logs" / "bot.log")

    with Path(args.config).open("r", encoding="utf-8") as fh:
        config = json.load(fh)

    paper_env = os.getenv("ALPACA_PAPER", "true").strip().lower() != "false"
    if not paper_env and not args.allow_live and not args.dry_run:
        raise SystemExit(
            "SEGURIDAD: ALPACA_PAPER=false detectado. Para operar en real debes pasar --allow-live."
        )

    broker = AlpacaBroker(paper=paper_env, dry_run=args.dry_run)
    store = StateStore(
        state_path=BASE_DIR / "data" / "state.json",
        journal_path=BASE_DIR / "logs" / "trade_journal.csv",
    )

    if args.check_connection:
        info = broker.check_connection()
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    if not args.loop:
        run_cycle(config, broker, store, logger)
        return

    logger.info("Modo --loop iniciado (esperando cada cierre de vela H1).")
    while True:
        try:
            run_cycle(config, broker, store, logger)
        except Exception as exc:
            logger.exception("Error inesperado en el ciclo H1: %s", exc)
        wait_s = seconds_until_next_h1_close()
        logger.info("Próxima evaluación H1 en %.0f segundos...", wait_s)
        time.sleep(wait_s)


if __name__ == "__main__":
    main()
