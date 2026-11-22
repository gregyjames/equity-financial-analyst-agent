"""Data fetching, OHLCV normalization, and numeric sanitization helpers."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


def round_opt(val: float | None, digits: int = 2) -> float | None:
    """Round finite float values; return None for None, NaN, or Inf."""
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def last_finite(arr: np.ndarray) -> float | None:
    """Return the last element of a NumPy array if finite, else None."""
    if arr is None or len(arr) == 0:
        return None
    val = float(arr[-1])
    if not math.isfinite(val):
        return None
    return val


def bars_to_dataframe(bars: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert raw OHLCV bar dicts (lowercase or capitalized keys) into a sorted DataFrame."""
    rows: list[dict[str, Any]] = []
    for b in bars:
        date = b.get("date") or b.get("Date") or ""
        o = float(b.get("open") if b.get("open") is not None else b.get("Open", 0.0))
        h = float(b.get("high") if b.get("high") is not None else b.get("High", 0.0))
        l = float(b.get("low") if b.get("low") is not None else b.get("Low", 0.0))
        c = float(b.get("close") if b.get("close") is not None else b.get("Close", 0.0))
        v = float(b.get("volume") if b.get("volume") is not None else b.get("Volume", 0.0))
        rows.append({"Date": str(date), "Open": o, "High": h, "Low": l, "Close": c, "Volume": v})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)
    return df


def fetch_yf_ohlcv(ticker: str, lookback_days: int) -> pd.DataFrame:
    """Fetch adjusted daily OHLCV bars for ticker from yfinance."""
    end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=max(lookback_days, 30))
    hist = yf.Ticker(ticker).history(
        start=start_dt.isoformat(),
        end=end_dt.isoformat(),
        interval="1d",
        auto_adjust=True,
    )
    if hist is None or hist.empty:
        return pd.DataFrame()
    hist = hist.reset_index()
    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
    hist["Date"] = pd.to_datetime(hist[date_col]).dt.strftime("%Y-%m-%d")
    return (
        hist[["Date", "Open", "High", "Low", "Close", "Volume"]]
        .dropna(subset=["Close"])
        .reset_index(drop=True)
    )
