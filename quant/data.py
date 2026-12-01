"""Data fetching, OHLCV normalization, and numeric sanitization helpers."""

from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_CACHE_TTL_SEC = 300.0
_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}


def ttl_cache_get(key: tuple[Any, ...]) -> tuple[bool, Any]:
    """Return (True, value) if key exists in the in-process TTL cache and has not expired."""
    entry = _CACHE.get(key)
    if entry is None:
        return False, None
    expires_at, val = entry
    if time.monotonic() >= expires_at:
        _CACHE.pop(key, None)
        return False, None
    return True, val


def ttl_cache_set(key: tuple[Any, ...], value: Any, ttl: float = DEFAULT_CACHE_TTL_SEC) -> None:
    """Store value in the in-process TTL cache for ttl seconds."""
    if ttl <= 0:
        return
    _CACHE[key] = (time.monotonic() + ttl, value)


def _is_valid_ticker_info(raw: Any) -> bool:
    """Return True if raw info dict has at least marketCap or a market price."""
    return isinstance(raw, dict) and (
        raw.get("marketCap") is not None
        or raw.get("regularMarketPrice") is not None
        or raw.get("currentPrice") is not None
    )


def get_ticker_info(ticker: str) -> dict[str, Any]:
    """Fetch yfinance Ticker.info with 2 retries (0.5s, 1.5s) on empty/degraded responses; never caches empty dicts."""
    norm = ticker.strip().upper()
    cache_key = ("yf_info", norm)
    hit, cached = ttl_cache_get(cache_key)
    if hit and isinstance(cached, dict):
        return dict(cached)

    last_dict: dict[str, Any] = {}
    for delay in (0.0, 0.5, 1.5):
        if delay > 0.0:
            time.sleep(delay)
        try:
            raw = yf.Ticker(norm).info
            if _is_valid_ticker_info(raw):
                info = dict(raw)
                ttl_cache_set(cache_key, info)
                return info
            if isinstance(raw, dict):
                last_dict = dict(raw)
        except Exception:
            continue
    return last_dict


class _ResilientTicker:
    """Proxy around yf.Ticker that routes .info through get_ticker_info with retry/backoff."""

    def __init__(self, norm: str, inner: yf.Ticker) -> None:
        self._norm = norm
        self._inner = inner

    @property
    def info(self) -> dict[str, Any]:
        return get_ticker_info(self._norm)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def get_yf_ticker(ticker: str) -> Any:
    """Return a cached resilient yfinance.Ticker proxy for ticker."""
    norm = ticker.strip().upper()
    key = ("yf_ticker", norm)
    hit, cached = ttl_cache_get(key)
    if hit:
        return cached
    t = _ResilientTicker(norm, yf.Ticker(norm))
    ttl_cache_set(key, t)
    return t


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


def sanitize_returns_for_fhs(
    close: np.ndarray,
    volume: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute clean simple daily returns for FHS, removing stale zero-vol flat bars and bad-tick/split spikes."""
    close_arr = np.asarray(close, dtype=np.float64)
    if len(close_arr) < 2:
        return np.array([], dtype=np.float64), {
            "fhs_bad_ticks_removed": 0,
            "fhs_stale_bars_removed": 0,
        }

    valid_mask = (
        np.isfinite(close_arr[:-1])
        & np.isfinite(close_arr[1:])
        & (close_arr[:-1] > 0.0)
        & (close_arr[1:] > 0.0)
    )
    c0 = close_arr[:-1][valid_mask]
    c1 = close_arr[1:][valid_mask]
    if len(c0) == 0:
        return np.array([], dtype=np.float64), {
            "fhs_bad_ticks_removed": 0,
            "fhs_stale_bars_removed": 0,
        }

    rets = (c1 - c0) / c0

    stale_bars_removed = 0
    if volume is not None and len(volume) == len(close_arr):
        vol_arr = np.asarray(volume, dtype=np.float64)
        has_pos_vol = bool(np.any(np.isfinite(vol_arr) & (vol_arr > 0.0)))
        if has_pos_vol:
            vol1 = vol_arr[1:][valid_mask]
            stale_mask = np.isfinite(vol1) & (vol1 == 0.0) & (np.abs(rets) < 1e-12)
            stale_bars_removed = int(np.sum(stale_mask))
            if stale_bars_removed > 0:
                rets = rets[~stale_mask]

    bad_mask = (rets > 1.50) | (rets < -0.75)
    for i in range(len(rets) - 1):
        r0 = float(rets[i])
        r1 = float(rets[i + 1])
        if (
            abs(r0) > 0.50
            and abs(r1) > 0.35
            and (r0 * r1 < 0.0)
            and abs((1.0 + r0) * (1.0 + r1) - 1.0) < 0.15
        ):
            bad_mask[i] = True
            bad_mask[i + 1] = True

    bad_ticks_removed = int(np.sum(bad_mask))
    clean_rets = rets[~bad_mask] if bad_ticks_removed > 0 else rets
    return clean_rets, {
        "fhs_bad_ticks_removed": bad_ticks_removed,
        "fhs_stale_bars_removed": stale_bars_removed,
    }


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
        df = (
            df.sort_values("Date", kind="mergesort")
            .drop_duplicates(subset=["Date"], keep="last")
            .reset_index(drop=True)
        )
    return df


def fetch_yf_ohlcv(ticker: str, lookback_days: int) -> pd.DataFrame:
    """Fetch adjusted daily OHLCV bars for ticker from yfinance (with 300s TTL cache)."""
    norm = ticker.strip().upper()
    cache_key = ("ohlcv", norm, int(lookback_days))
    hit, cached = ttl_cache_get(cache_key)
    if hit:
        return cached.copy()

    end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=max(lookback_days, 30) + 20)
    hist = get_yf_ticker(norm).history(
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
    df = (
        hist[["Date", "Open", "High", "Low", "Close", "Volume"]]
        .dropna(subset=["High", "Low", "Close"])
        .reset_index(drop=True)
    )
    df["Volume"] = df["Volume"].fillna(0.0)
    ttl_cache_set(cache_key, df)
    return df.copy()


def fetch_yf_risk_free_rate_pct() -> float:
    """Fetch latest 13-week US T-bill yield (^IRX) in % from yfinance (300s TTL cache)."""
    cache_key = ("rf_rate_pct",)
    hit, cached = ttl_cache_get(cache_key)
    if hit:
        return float(cached)
    try:
        df = fetch_yf_ohlcv("^IRX", 14)
        if df.empty:
            return 0.0
        val = float(df["Close"].iloc[-1])
        if not math.isfinite(val) or val < 0.0:
            return 0.0
        ttl_cache_set(cache_key, val)
        return val
    except Exception:
        return 0.0


def fetch_yf_10y_treasury_yield_pct() -> tuple[float, str]:
    """Fetch latest 10-Year U.S. Treasury yield (^TNX) in %, falling back to ^IRX or 4.25%."""
    cache_key = ("tnx_10y_yield_pct_src",)
    hit, cached = ttl_cache_get(cache_key)
    if hit:
        return float(cached[0]), str(cached[1])
    try:
        df = fetch_yf_ohlcv("^TNX", 14)
        if not df.empty:
            closes = pd.to_numeric(df["Close"], errors="coerce").dropna()
            if not closes.empty:
                val = float(closes.iloc[-1])
                if math.isfinite(val) and 0.1 <= val <= 20.0:
                    ttl_cache_set(cache_key, (val, "^TNX"))
                    return val, "^TNX"
    except Exception:
        pass
    irx = fetch_yf_risk_free_rate_pct()
    if math.isfinite(irx) and 0.1 <= irx <= 20.0:
        ttl_cache_set(cache_key, (irx, "^IRX_fallback"))
        return irx, "^IRX_fallback"
    return 4.25, "fallback_4.25"
