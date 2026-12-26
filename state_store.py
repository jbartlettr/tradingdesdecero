"""Persistencia de estado del bot (JSON) y diario de operaciones (CSV)."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


DEFAULT_STATE: Dict[str, Any] = {
    "open_trades": {},
    "daily_stats": {
        "date": "",
        "realized_loss_pct": 0.0,
        "realized_pnl_usd": 0.0,
        "consecutive_losses": 0,
        "trades_closed_today": 0,
    },
}

JOURNAL_HEADERS = [
    "timestamp_utc",
    "pair",
    "execution_mode",
    "alpaca_symbol",
    "event",
    "side",
    "qty",
    "price",
    "stop_loss",
    "risk_pct",
    "r_multiple",
    "notes",
]


class StateStore:
    """Gestiona state.json y logs/trade_journal.csv."""

    def __init__(self, state_path: Path, journal_path: Path) -> None:
        self.state_path = state_path
        self.journal_path = journal_path
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self, today_local_str: str) -> Dict[str, Any]:
        if self.state_path.exists():
            with self.state_path.open("r", encoding="utf-8") as fh:
                state = json.load(fh)
        else:
            state = json.loads(json.dumps(DEFAULT_STATE))

        daily = state.setdefault("daily_stats", {})
        if daily.get("date") != today_local_str:
            state["daily_stats"] = {
                "date": today_local_str,
                "realized_loss_pct": 0.0,
                "realized_pnl_usd": 0.0,
                "consecutive_losses": 0,
                "trades_closed_today": 0,
            }
        state.setdefault("open_trades", {})
        return state

    def save(self, state: Dict[str, Any]) -> None:
        tmp_path = self.state_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, ensure_ascii=False)
        tmp_path.replace(self.state_path)

    def record_trade_closure(
        self, state: Dict[str, Any], r_multiple: float, risk_pct: float, pnl_usd: float
    ) -> None:
        daily = state["daily_stats"]
        daily["trades_closed_today"] = int(daily.get("trades_closed_today", 0)) + 1
        daily["realized_pnl_usd"] = round(float(daily.get("realized_pnl_usd", 0.0)) + pnl_usd, 2)
        if r_multiple < 0:
            loss_pct = abs(r_multiple) * risk_pct
            daily["realized_loss_pct"] = round(
                float(daily.get("realized_loss_pct", 0.0)) + loss_pct, 4
            )
            daily["consecutive_losses"] = int(daily.get("consecutive_losses", 0)) + 1
        elif r_multiple > 0.05:
            daily["consecutive_losses"] = 0

    def append_journal(
        self,
        timestamp_utc: datetime,
        pair: str,
        execution_mode: str,
        alpaca_symbol: str,
        event: str,
        side: str,
        qty: float,
        price: float,
        stop_loss: float,
        risk_pct: float,
        r_multiple: float = 0.0,
        notes: str = "",
    ) -> None:
        file_exists = self.journal_path.exists()
        with self.journal_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=JOURNAL_HEADERS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp_utc": timestamp_utc.isoformat(),
                    "pair": pair,
                    "execution_mode": execution_mode,
                    "alpaca_symbol": alpaca_symbol,
                    "event": event,
                    "side": side,
                    "qty": round(qty, 4),
                    "price": round(price, 5),
                    "stop_loss": round(stop_loss, 5),
                    "risk_pct": round(risk_pct, 4),
                    "r_multiple": round(r_multiple, 2),
                    "notes": notes,
                }
            )
