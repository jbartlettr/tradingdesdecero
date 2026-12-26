"""Suite de pruebas automatizadas para el bot 3-EMAs H1 de Alpaca."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

from bot import run_cycle
from broker_alpaca import AlpacaBroker, map_fx_signal_to_alpaca, map_fx_stop_to_alpaca
from indicators import Bar, adx, atr, ema
from risk_manager import (
    calculate_share_quantity,
    check_trading_window,
    evaluate_risk_and_correlation,
)
from state_store import StateStore
from strategy import (
    IndicatorSnapshot,
    compute_indicators,
    evaluate_entry_signal,
    evaluate_position_management,
)


CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _make_uptrend_pullback_bars(
    base_price: float = 1.0500,
    step: float = 0.0004,
    n_bars: int = 160,
    touch_ema100: bool = False,
) -> List[Bar]:
    """Genera velas H1 en tendencia alcista limpia con retroceso final a EMA30-50."""
    t0 = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    bars: List[Bar] = []
    price = base_price

    for i in range(n_bars - 3):
        o = price
        c = price + step
        h = c + step * 0.6
        l = o - step * 0.4
        bars.append(Bar(t0 + timedelta(hours=i), o, h, l, c, 1000.0))
        price = c

    # Calcular EMAs actuales para fabricar un retroceso exacto a la zona 30-50
    closes = [b.close for b in bars]
    e30 = ema(closes, 30)[-1]
    e50 = ema(closes, 50)[-1]
    e100 = ema(closes, 100)[-1]
    assert e30 is not None and e50 is not None and e100 is not None

    zone_mid = (e30 + e50) / 2.0
    t_idx = len(bars)

    # Vela 1 de retroceso (bajista suave hacia la zona)
    bars.append(
        Bar(
            t0 + timedelta(hours=t_idx),
            price,
            price + step * 0.3,
            zone_mid + (e30 - zone_mid) * 0.3,
            e30 + step * 0.2,
            1200.0,
        )
    )
    # Vela 2 entra a zona 30-50 (o toca EMA100 si touch_ema100=True)
    low_pb = (e100 - step * 0.2) if touch_ema100 else zone_mid
    bars.append(
        Bar(
            t0 + timedelta(hours=t_idx + 1),
            e30 + step * 0.2,
            e30 + step * 0.4,
            low_pb,
            zone_mid + (e30 - zone_mid) * 0.5,
            1300.0,
        )
    )
    # Vela 3 gatillo alcista de rechazo cerrando sobre EMA30
    bars.append(
        Bar(
            t0 + timedelta(hours=t_idx + 2),
            zone_mid + (e30 - zone_mid) * 0.5,
            e30 + step * 2.5,
            zone_mid,
            e30 + step * 2.2,
            1500.0,
        )
    )
    return bars


class TestAlpacaEmaBot(unittest.TestCase):
    def setUp(self) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as fh:
            self.config = json.load(fh)

    def test_indicators_uptrend(self) -> None:
        bars = _make_uptrend_pullback_bars()
        series = compute_indicators(bars, self.config)
        self.assertGreater(series["ema30"][-1], series["ema50"][-1])
        self.assertGreater(series["ema50"][-1], series["ema100"][-1])
        self.assertGreater(series["atr"][-1], 0.0)
        self.assertGreater(series["adx"][-1], 25.0)

    def test_valid_long_entry_signal_and_ema100_invalidation(self) -> None:
        pair_cfg = self.config["pairs"]["EUR/USD"]
        # Usar distancia SL generosa para el test sintético si hace falta
        cfg = json.loads(json.dumps(self.config))
        cfg["max_sl_atr_distance"] = 50.0

        valid_bars = _make_uptrend_pullback_bars(touch_ema100=False)
        sig, diag = evaluate_entry_signal("EUR/USD", valid_bars, cfg, pair_cfg)
        self.assertIsNotNone(sig, f"Se esperaba señal válida, pero dio: {diag}")
        assert sig is not None
        self.assertEqual(sig.side, "buy")
        self.assertLess(sig.stop_loss, sig.snapshot.ema100)

        invalid_bars = _make_uptrend_pullback_bars(touch_ema100=True)
        sig2, diag2 = evaluate_entry_signal("EUR/USD", invalid_bars, cfg, pair_cfg)
        self.assertIsNone(sig2)
        self.assertIn("EMA100", diag2)

    def test_sl_distance_max_atr_filter(self) -> None:
        # Con tendencia muy estirada y max_sl_atr_distance=3.0 debe rechazar SL lejano
        pair_cfg = self.config["pairs"]["EUR/USD"]
        bars = _make_uptrend_pullback_bars()
        sig, diag = evaluate_entry_signal("EUR/USD", bars, self.config, pair_cfg)
        self.assertIsNone(sig)
        self.assertIn("SL demasiado lejano", diag)

    def test_trading_windows_guatemala(self) -> None:
        # Miércoles 2026-05-06 15:00 UTC = 09:00 Guatemala (UTC-6)
        wed_0900_gt = datetime(2026, 5, 6, 15, 0, tzinfo=timezone.utc)
        ok_eur, _ = check_trading_window(
            "EUR/USD", wed_0900_gt, self.config, self.config["pairs"]["EUR/USD"]
        )
        ok_eg, _ = check_trading_window(
            "EUR/GBP", wed_0900_gt, self.config, self.config["pairs"]["EUR/GBP"]
        )
        self.assertTrue(ok_eur)
        self.assertTrue(ok_eg)

        # 09:30 Guatemala: EUR/USD permitido, EUR/GBP cerrado (>09:00)
        wed_0930_gt = datetime(2026, 5, 6, 15, 30, tzinfo=timezone.utc)
        ok_eur2, _ = check_trading_window(
            "EUR/USD", wed_0930_gt, self.config, self.config["pairs"]["EUR/USD"]
        )
        ok_eg2, _ = check_trading_window(
            "EUR/GBP", wed_0930_gt, self.config, self.config["pairs"]["EUR/GBP"]
        )
        self.assertTrue(ok_eur2)
        self.assertFalse(ok_eg2)

        # 16:00 Guatemala (22:00 UTC): Rollover prohibido para todos
        wed_1600_gt = datetime(2026, 5, 6, 22, 0, tzinfo=timezone.utc)
        ok_aj, msg = check_trading_window(
            "AUD/JPY", wed_1600_gt, self.config, self.config["pairs"]["AUD/JPY"]
        )
        self.assertFalse(ok_aj)
        self.assertIn("rollover", msg.lower())

        # 19:30 Guatemala (01:30 UTC del jueves): AUD/JPY permitido (Asia), EUR/USD no
        wed_1930_gt = datetime(2026, 5, 7, 1, 30, tzinfo=timezone.utc)
        ok_aj_asia, _ = check_trading_window(
            "AUD/JPY", wed_1930_gt, self.config, self.config["pairs"]["AUD/JPY"]
        )
        ok_eur_asia, _ = check_trading_window(
            "EUR/USD", wed_1930_gt, self.config, self.config["pairs"]["EUR/USD"]
        )
        self.assertTrue(ok_aj_asia)
        self.assertFalse(ok_eur_asia)

    def test_correlation_and_risk_blocks(self) -> None:
        base_state = {
            "open_trades": {
                "EUR/USD": {"side": "buy", "risk_pct": 1.0, "breakeven_moved": False}
            },
            "daily_stats": {"realized_loss_pct": 0.0, "consecutive_losses": 0},
        }

        # USD/CHF misma dirección que EUR/USD -> bloqueado
        r1 = evaluate_risk_and_correlation("USD/CHF", "buy", base_state, self.config)
        self.assertFalse(r1.approved)

        # USD/CHF dirección opuesta pero EUR/USD ya ocupa el 1.0% del bloque espejo -> bloqueado
        r2 = evaluate_risk_and_correlation("USD/CHF", "sell", base_state, self.config)
        self.assertFalse(r2.approved)

        # Si EUR/USD está en 0.5%, USD/CHF opuesto recibe 0.5%
        split_state = json.loads(json.dumps(base_state))
        split_state["open_trades"]["EUR/USD"]["risk_pct"] = 0.5
        r3 = evaluate_risk_and_correlation("USD/CHF", "sell", split_state, self.config)
        self.assertTrue(r3.approved)
        self.assertAlmostEqual(r3.allowed_risk_pct, 0.5)

        # EUR/GBP con EUR/USD abierto -> reducido a 0.5%
        r4 = evaluate_risk_and_correlation("EUR/GBP", "buy", base_state, self.config)
        self.assertTrue(r4.approved)
        self.assertAlmostEqual(r4.allowed_risk_pct, 0.5)

        # AUD/JPY independiente -> 1.0% completo
        r5 = evaluate_risk_and_correlation("AUD/JPY", "buy", base_state, self.config)
        self.assertTrue(r5.approved)
        self.assertAlmostEqual(r5.allowed_risk_pct, 1.0)

        # Circuit breaker: 3 pérdidas seguidas bloquea nuevas entradas
        cb_state = {
            "open_trades": {},
            "daily_stats": {"realized_loss_pct": 1.5, "consecutive_losses": 3},
        }
        r6 = evaluate_risk_and_correlation("AUD/JPY", "buy", cb_state, self.config)
        self.assertFalse(r6.approved)

    def test_fx_to_alpaca_mapping_normal_and_inverted(self) -> None:
        # EUR/USD compra -> FXE compra con 0.5% de distancia SL
        m_eur = map_fx_signal_to_alpaca(
            signal_side="buy",
            signal_entry=1.1000,
            signal_sl=1.0945,  # -0.5%
            alpaca_symbol="FXE",
            alpaca_price=100.00,
            invert_side=False,
        )
        self.assertEqual(m_eur.alpaca_side, "buy")
        self.assertAlmostEqual(m_eur.stop_loss, 99.50, places=2)

        # USD/CHF compra -> FXF VENTA (invertido) con SL +0.5% arriba
        m_chf = map_fx_signal_to_alpaca(
            signal_side="buy",
            signal_entry=0.9000,
            signal_sl=0.8955,  # -0.5%
            alpaca_symbol="FXF",
            alpaca_price=100.00,
            invert_side=True,
        )
        self.assertEqual(m_chf.alpaca_side, "sell")
        self.assertAlmostEqual(m_chf.stop_loss, 100.50, places=2)

        # Mover SL de USD/CHF a +0.1% (breakeven positivo) -> en FXF corto baja a -0.1%
        new_fxf_sl = map_fx_stop_to_alpaca(
            signal_entry=0.9000,
            new_signal_sl=0.9009,
            alpaca_entry=100.00,
            alpaca_side="sell",
            invert_side=True,
        )
        self.assertAlmostEqual(new_fxf_sl, 99.90, places=2)

        # Tamaño de posición: 50,000 USD * 1% = 500 USD / 0.50 USD riesgo por acción = 1000 acciones,
        # limitado al 25% nocional (12,500 / 100 = 125 acciones)
        qty = calculate_share_quantity(50000.0, 1.0, 100.0, 99.50, max_notional_pct=25.0)
        self.assertEqual(qty, 125.0)

    def test_three_phase_trade_management(self) -> None:
        t = datetime(2026, 5, 6, 15, 0, tzinfo=timezone.utc)
        trade = {
            "side": "buy",
            "entry_price": 1.1000,
            "initial_sl": 1.0900,  # 1R = 0.0100
            "current_sl": 1.0900,
            "breakeven_moved": False,
            "partial_taken": False,
        }
        eur_cfg = self.config["pairs"]["EUR/USD"]
        eg_cfg = self.config["pairs"]["EUR/GBP"]

        # Fase 1 (+0.5R): HOLD
        snap_hold = IndicatorSnapshot(
            Bar(t, 1.1040, 1.1060, 1.1020, 1.1050), 1.1010, 1.0980, 1.0920, 0.0020, 28.0
        )
        d1 = evaluate_position_management(trade, snap_hold, self.config, eur_cfg)
        self.assertEqual(d1.action, "HOLD")

        # Fase 2 (+1.1R): MOVE_SL a breakeven
        snap_be = IndicatorSnapshot(
            Bar(t, 1.1090, 1.1120, 1.1080, 1.1110), 1.1040, 1.1000, 1.0930, 0.0020, 30.0
        )
        d2 = evaluate_position_management(trade, snap_be, self.config, eur_cfg)
        self.assertEqual(d2.action, "MOVE_SL")
        self.assertGreater(d2.new_stop_loss, 1.1000)

        # Fase 3 (+1.6R en EUR/USD): TAKE_PARTIAL 50% + actualiza SL a BE/trail
        snap_part = IndicatorSnapshot(
            Bar(t, 1.1140, 1.1170, 1.1130, 1.1160), 1.1080, 1.1040, 1.0950, 0.0020, 32.0
        )
        d3 = evaluate_position_management(trade, snap_part, self.config, eur_cfg)
        self.assertEqual(d3.action, "TAKE_PARTIAL")
        self.assertAlmostEqual(d3.partial_pct, 0.5)
        self.assertIsNotNone(d3.new_stop_loss)

        # TP completo fijo en EUR/GBP (+2.1R): CLOSE_ALL
        snap_tp = IndicatorSnapshot(
            Bar(t, 1.1190, 1.1220, 1.1180, 1.1210), 1.1120, 1.1080, 1.0960, 0.0020, 33.0
        )
        d4 = evaluate_position_management(trade, snap_tp, self.config, eg_cfg)
        self.assertEqual(d4.action, "CLOSE_ALL")
        self.assertIn("FIXED_TP", d4.reason)

        # Toque a EMA 100 -> CLOSE_ALL por invalidación
        snap_inv = IndicatorSnapshot(
            Bar(t, 1.0990, 1.1000, 1.0915, 1.0950), 1.0980, 1.0960, 1.0920, 0.0020, 24.0
        )
        d5 = evaluate_position_management(trade, snap_inv, self.config, eur_cfg)
        self.assertEqual(d5.action, "CLOSE_ALL")
        self.assertEqual(d5.reason, "EMA100_INVALIDATION")

    def test_end_to_end_dry_run_cycle(self) -> None:
        cfg = json.loads(json.dumps(self.config))
        cfg["max_sl_atr_distance"] = 50.0
        bars = _make_uptrend_pullback_bars()

        def fake_bars(symbol: str, period: str, interval: str, now_utc=None) -> List[Bar]:
            return bars

        def fake_price(symbol: str) -> float:
            return 100.0

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            store = StateStore(tmp / "state.json", tmp / "journal.csv")
            broker = AlpacaBroker(paper=True, dry_run=True, simulated_equity=50000.0)
            logger = logging.getLogger("test_bot_e2e")
            logger.addHandler(logging.NullHandler())

            # Miércoles 08:00 Guatemala (14:00 UTC): EUR/USD, USD/CHF, EUR/GBP y AUD/JPY activos
            wed_0800_gt = datetime(2026, 5, 6, 14, 0, tzinfo=timezone.utc)
            res = run_cycle(
                cfg,
                broker,
                store,
                logger,
                now_utc=wed_0800_gt,
                bar_fetcher=fake_bars,
                price_fetcher=fake_price,
            )

            # Debe abrir EUR/USD (1.0%), bloquear USD/CHF (espejo), abrir EUR/GBP (0.5%)
            # y abrir AUD/JPY (0.5% restante por tope global 2.0%)!
            state = store.load("2026-05-06")
            self.assertIn("EUR/USD", state["open_trades"])
            self.assertNotIn("USD/CHF", state["open_trades"])
            self.assertIn("EUR/GBP", state["open_trades"])
            self.assertIn("AUD/JPY", state["open_trades"])
            self.assertAlmostEqual(state["open_trades"]["EUR/USD"]["risk_pct"], 1.0)
            self.assertAlmostEqual(state["open_trades"]["EUR/GBP"]["risk_pct"], 0.5)
            self.assertAlmostEqual(state["open_trades"]["AUD/JPY"]["risk_pct"], 0.5)
            self.assertTrue((tmp / "journal.csv").exists())
            self.assertGreaterEqual(len(res["actions"]), 3)

    def test_backtest_engine_csv_and_metrics(self) -> None:
        from backtest import (
            export_results,
            format_report,
            generate_synthetic_dataset,
            load_bars_from_csv,
            run_backtest,
        )

        pairs = ["EUR/USD", "USD/CHF", "EUR/GBP", "AUD/JPY"]
        dataset = generate_synthetic_dataset(pairs, n_bars=900, seed=7)

        # Probar carga desde CSV con una muestra de EUR/USD
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_file = tmp / "EURUSD.csv"
            with csv_file.open("w", encoding="utf-8") as fh:
                fh.write("timestamp,open,high,low,close,volume\n")
                for b in dataset["EUR/USD"][:10]:
                    fh.write(
                        f"{b.timestamp.isoformat()},{b.open},{b.high},{b.low},{b.close},{b.volume}\n"
                    )
            loaded = load_bars_from_csv(csv_file)
            self.assertEqual(len(loaded), 10)
            self.assertAlmostEqual(loaded[0].close, dataset["EUR/USD"][0].close, places=6)

            results = run_backtest(dataset, self.config, initial_capital=50000.0)
            self.assertEqual(results["initial_capital"], 50000.0)
            self.assertGreaterEqual(results["max_drawdown_pct"], 0.0)
            self.assertEqual(set(results["per_pair_metrics"].keys()), set(pairs))

            report = format_report(results, "test-synthetic")
            self.assertIn("BACKTEST H1", report)
            self.assertIn("AUD/JPY", report)
            self.assertIn("CRITERIO DE APROBACIÓN", report)
            self.assertGreater(results["diagnostics"]["signals_detected"], 0)

            trades_csv, equity_csv = export_results(results, tmp / "out")
            self.assertTrue(trades_csv.exists())
            self.assertTrue(equity_csv.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
