"""Obtención de velas H1 cerradas desde Yahoo Finance (yfinance)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Optional

from indicators import Bar


def fetch_h1_bars_yfinance(
    symbol: str,
    period: str = "60d",
    interval: str = "1h",
    now_utc: Optional[datetime] = None,
) -> List[Bar]:
    """Descarga velas H1 vía yfinance y descarta la vela en formación."""
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Falta la librería 'yfinance'. Ejecuta: pip install -r requirements.txt"
        ) from exc

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, auto_adjust=False)
    if df is None or df.empty:
        return []

    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    bars: List[Bar] = []

    for idx, row in df.iterrows():
        ts = idx.to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)

        # Descartar vela H1 aún abierta (si su cierre ts + 1h > ahora)
        if interval == "1h" and (ts + timedelta(hours=1)) > now:
            continue

        o = float(row["Open"])
        h = float(row["High"])
        l = float(row["Low"])
        c = float(row["Close"])
        v = float(row.get("Volume", 0.0) or 0.0)
        if any(x != x for x in (o, h, l, c)):  # NaN guard
            continue

        bars.append(Bar(timestamp=ts, open=o, high=h, low=l, close=c, volume=v))

    return bars


def fetch_latest_price_yfinance(symbol: str) -> Optional[float]:
    """Obtiene el último precio de cierre disponible para un ticker (ej. ETF FXE/FXF)."""
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Falta la librería 'yfinance'. Ejecuta: pip install -r requirements.txt"
        ) from exc

    ticker = yf.Ticker(symbol)
    df = ticker.history(period="5d", interval="1h", auto_adjust=False)
    if df is None or df.empty:
        return None
    val = float(df["Close"].iloc[-1])
    return None if val != val else val
