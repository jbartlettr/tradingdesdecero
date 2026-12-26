"""Adaptador seguro para Alpaca Trading API (alpaca-py) con soporte Paper y Dry-Run."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


logger = logging.getLogger("alpaca_ema_bot")


@dataclass(frozen=True)
class MappedOrderSpec:
    """Especificación de orden traducida del par Forex de señal al activo en Alpaca."""

    alpaca_symbol: str
    alpaca_side: str  # "buy" o "sell"
    entry_price: float
    stop_loss: float
    inverted: bool


def map_fx_signal_to_alpaca(
    signal_side: str,
    signal_entry: float,
    signal_sl: float,
    alpaca_symbol: str,
    alpaca_price: float,
    invert_side: bool = False,
) -> MappedOrderSpec:
    """Convierte la dirección y distancia porcentual del SL del par Forex al ETF en Alpaca."""
    if signal_entry <= 0 or alpaca_price <= 0:
        raise ValueError("Los precios de entrada deben ser mayores a cero.")

    rel_risk = abs(signal_entry - signal_sl) / signal_entry
    alpaca_side = ("sell" if signal_side == "buy" else "buy") if invert_side else signal_side

    if alpaca_side == "buy":
        mapped_sl = round(alpaca_price * (1.0 - rel_risk), 2)
    else:
        mapped_sl = round(alpaca_price * (1.0 + rel_risk), 2)

    return MappedOrderSpec(
        alpaca_symbol=alpaca_symbol,
        alpaca_side=alpaca_side,
        entry_price=round(alpaca_price, 2),
        stop_loss=mapped_sl,
        inverted=invert_side,
    )


def map_fx_stop_to_alpaca(
    signal_entry: float,
    new_signal_sl: float,
    alpaca_entry: float,
    alpaca_side: str,
    invert_side: bool = False,
) -> float:
    """Traduce un nuevo Stop Loss (breakeven o trailing) del par de señal al ETF en Alpaca."""
    rel_offset = (new_signal_sl - signal_entry) / signal_entry
    if invert_side:
        rel_offset = -rel_offset
    mapped = alpaca_entry * (1.0 + rel_offset)
    # Garantizar precisión de centavos en acciones/ETFs de EE. UU.
    return round(mapped, 2)


class AlpacaBroker:
    """Cliente de ejecución en Alpaca con Paper Trading por defecto y modo dry-run."""

    def __init__(
        self,
        paper: bool = True,
        dry_run: bool = False,
        simulated_equity: float = 50000.0,
    ) -> None:
        self.paper = paper
        self.dry_run = dry_run
        self.simulated_equity = simulated_equity
        self._client: Any = None

        api_key = os.getenv("ALPACA_API_KEY", "").strip()
        secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()

        if api_key and secret_key:
            try:
                from alpaca.trading.client import TradingClient  # type: ignore
            except ImportError as exc:
                if not dry_run:
                    raise RuntimeError(
                        "Falta 'alpaca-py'. Ejecuta: pip install -r requirements.txt"
                    ) from exc
                logger.warning("alpaca-py no instalado; usando modo simulado en dry-run.")
                return

            self._client = TradingClient(api_key, secret_key, paper=paper)
        elif not dry_run:
            raise RuntimeError(
                "Faltan ALPACA_API_KEY y ALPACA_SECRET_KEY en el archivo .env."
            )
        else:
            logger.info(
                "Dry-run sin credenciales de Alpaca: usando capital simulado de %.2f USD.",
                simulated_equity,
            )

    def check_connection(self) -> Dict[str, Any]:
        if self._client is None:
            return {
                "connected": False,
                "mode": "dry_run_offline",
                "equity": self.simulated_equity,
                "buying_power": self.simulated_equity,
                "positions": [],
            }
        account = self._client.get_account()
        positions = self._client.get_all_positions()
        return {
            "connected": True,
            "mode": "paper" if self.paper else "LIVE",
            "status": str(account.status),
            "equity": float(account.equity),
            "buying_power": float(account.buying_power),
            "positions": [
                {
                    "symbol": p.symbol,
                    "qty": float(p.qty),
                    "side": str(p.side),
                    "avg_entry_price": float(p.avg_entry_price),
                    "unrealized_pl": float(p.unrealized_pl),
                }
                for p in positions
            ],
        }

    def get_equity(self) -> float:
        if self._client is None:
            return self.simulated_equity
        return float(self._client.get_account().equity)

    def is_us_market_open(self) -> bool:
        if self._client is None:
            return True
        clock = self._client.get_clock()
        return bool(clock.is_open)

    def can_trade_symbol(
        self, symbol: str, side: str, allow_shorting: bool = True
    ) -> Tuple[bool, str]:
        if self._client is None:
            return True, "OK (simulado)"
        asset = self._client.get_asset(symbol)
        if not asset.tradable:
            return False, f"{symbol} no es operable en Alpaca"
        if side == "sell":
            if not allow_shorting:
                return False, f"Ventas en corto deshabilitadas en config para {symbol}"
            if not getattr(asset, "shortable", False):
                return False, f"{symbol} no permite venta en corto (shortable=False) en Alpaca"
        return True, "OK"

    def submit_entry_with_stop(
        self, symbol: str, side: str, qty: float, stop_price: float
    ) -> Optional[str]:
        """Envía orden de mercado OTO (entrada + Stop Loss protector automático)."""
        if self.dry_run or self._client is None:
            logger.info(
                "[DRY-RUN] OTO Market %s %s qty=%s con SL=%.2f",
                side.upper(),
                symbol,
                qty,
                stop_price,
            )
            return f"dryrun-{symbol}-{side}"

        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce  # type: ignore
        from alpaca.trading.requests import MarketOrderRequest, StopLossRequest  # type: ignore

        order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
        req = MarketOrderRequest(
            symbol=symbol,
            qty=int(qty),
            side=order_side,
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=round(stop_price, 2)),
        )
        order = self._client.submit_order(order_data=req)
        logger.info(
            "Orden OTO enviada a Alpaca (%s): id=%s %s %s qty=%d SL=%.2f",
            "PAPER" if self.paper else "LIVE",
            order.id,
            side.upper(),
            symbol,
            int(qty),
            stop_price,
        )
        return str(order.id)

    def _cancel_open_orders_for_symbol(self, symbol: str) -> None:
        if self._client is None:
            return
        from alpaca.trading.enums import QueryOrderStatus  # type: ignore
        from alpaca.trading.requests import GetOrdersRequest  # type: ignore

        orders = self._client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
        )
        for o in orders:
            self._client.cancel_order_by_id(o.id)

    def replace_stop_loss(
        self, symbol: str, position_side: str, remaining_qty: float, new_stop_price: float
    ) -> None:
        """Actualiza el Stop Loss protector en Alpaca para la cantidad restante."""
        if self.dry_run or self._client is None:
            logger.info(
                "[DRY-RUN] Mover SL de %s (qty=%s) a %.2f",
                symbol,
                remaining_qty,
                new_stop_price,
            )
            return

        from alpaca.trading.enums import OrderSide, TimeInForce  # type: ignore
        from alpaca.trading.requests import StopOrderRequest  # type: ignore

        self._cancel_open_orders_for_symbol(symbol)
        exit_side = OrderSide.SELL if position_side == "buy" else OrderSide.BUY
        req = StopOrderRequest(
            symbol=symbol,
            qty=int(remaining_qty),
            side=exit_side,
            time_in_force=TimeInForce.GTC,
            stop_price=round(new_stop_price, 2),
        )
        order = self._client.submit_order(order_data=req)
        logger.info(
            "Stop Loss actualizado en Alpaca: %s id=%s nuevo SL=%.2f qty=%d",
            symbol,
            order.id,
            new_stop_price,
            int(remaining_qty),
        )

    def close_partial_position(
        self,
        symbol: str,
        position_side: str,
        qty_to_close: float,
        remaining_qty: float,
        stop_price: float,
    ) -> None:
        """Cierra un porcentaje de la posición y reajusta el Stop Loss al remanente."""
        if self.dry_run or self._client is None:
            logger.info(
                "[DRY-RUN] Toma parcial %s cerrar=%s remanente=%s SL=%.2f",
                symbol,
                qty_to_close,
                remaining_qty,
                stop_price,
            )
            return

        from alpaca.trading.enums import OrderSide, TimeInForce  # type: ignore
        from alpaca.trading.requests import MarketOrderRequest, StopOrderRequest  # type: ignore

        self._cancel_open_orders_for_symbol(symbol)
        exit_side = OrderSide.SELL if position_side == "buy" else OrderSide.BUY

        if int(qty_to_close) > 0:
            close_req = MarketOrderRequest(
                symbol=symbol,
                qty=int(qty_to_close),
                side=exit_side,
                time_in_force=TimeInForce.DAY,
            )
            self._client.submit_order(order_data=close_req)

        if int(remaining_qty) > 0:
            stop_req = StopOrderRequest(
                symbol=symbol,
                qty=int(remaining_qty),
                side=exit_side,
                time_in_force=TimeInForce.GTC,
                stop_price=round(stop_price, 2),
            )
            self._client.submit_order(order_data=stop_req)

    def close_full_position(self, symbol: str) -> None:
        """Cancela órdenes abiertas del símbolo y cierra la posición completa en Alpaca."""
        if self.dry_run or self._client is None:
            logger.info("[DRY-RUN] Cierre completo de posición en %s", symbol)
            return
        self._cancel_open_orders_for_symbol(symbol)
        self._client.close_position(symbol)
        logger.info("Posición cerrada completamente en Alpaca: %s", symbol)

    def has_open_position(self, symbol: str) -> bool:
        if self.dry_run or self._client is None:
            return True
        try:
            pos = self._client.get_open_position(symbol)
            return float(pos.qty) != 0
        except Exception:
            return False
