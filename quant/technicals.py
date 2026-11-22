"""TA-Lib technical indicators and trend classification."""

from __future__ import annotations

from typing import Any

import numpy as np
import talib

from data import last_finite, round_opt


def classify_trend(latest: float, sma50: float | None, sma200: float | None) -> str:
    """Classify price trend relative to 50-day and 200-day simple moving averages."""
    if sma50 is None or sma200 is None:
        return "insufficient_history"
    if latest > sma50 and sma50 > sma200:
        return "bullish_above_50_200"
    if latest < sma50 and sma50 > sma200 and latest > sma200:
        return "golden_cross_pullback"
    if latest < sma50 and sma50 < sma200:
        return "bearish_below_50_200"
    return "mixed"


def compute_technicals(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    latest_close: float,
) -> dict[str, Any]:
    """Compute Wilder ATR-14, SMA 50/200, RSI-14, MACD, ADX-14, and Bollinger Bands."""
    n = len(close)
    atr_14 = last_finite(talib.ATR(high, low, close, timeperiod=14)) if n >= 15 else None
    atr_14_pct = (atr_14 / latest_close * 100.0) if atr_14 is not None else None
    sma_50 = last_finite(talib.SMA(close, timeperiod=50)) if n >= 50 else None
    sma_200 = last_finite(talib.SMA(close, timeperiod=200)) if n >= 200 else None
    price_vs_sma50 = ((latest_close - sma_50) / sma_50 * 100.0) if sma_50 and sma_50 > 0 else None
    price_vs_sma200 = ((latest_close - sma_200) / sma_200 * 100.0) if sma_200 and sma_200 > 0 else None
    rsi_14 = last_finite(talib.RSI(close, timeperiod=14)) if n >= 15 else None
    adx_14 = last_finite(talib.ADX(high, low, close, timeperiod=14)) if n >= 28 else None

    macd_val: float | None = None
    macd_sig: float | None = None
    if n >= 35:
        m_line, m_sig, _ = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
        macd_val = last_finite(m_line)
        macd_sig = last_finite(m_sig)

    bb_upper: float | None = None
    bb_middle: float | None = None
    bb_lower: float | None = None
    if n >= 20:
        u_band, m_band, l_band = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
        bb_upper = last_finite(u_band)
        bb_middle = last_finite(m_band)
        bb_lower = last_finite(l_band)

    return {
        "atr_14": round_opt(atr_14, 2),
        "atr_14_pct": round_opt(atr_14_pct, 2),
        "sma_50": round_opt(sma_50, 2),
        "sma_200": round_opt(sma_200, 2),
        "price_vs_sma50_pct": round_opt(price_vs_sma50, 2),
        "price_vs_sma200_pct": round_opt(price_vs_sma200, 2),
        "trend_signal": classify_trend(latest_close, sma_50, sma_200),
        "rsi_14": round_opt(rsi_14, 2),
        "macd": round_opt(macd_val, 3),
        "macd_signal": round_opt(macd_sig, 3),
        "adx_14": round_opt(adx_14, 2),
        "bb_upper": round_opt(bb_upper, 2),
        "bb_middle": round_opt(bb_middle, 2),
        "bb_lower": round_opt(bb_lower, 2),
    }
