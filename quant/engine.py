#!/usr/bin/env python3
"""Local Python quantitative analysis & fundamentals engine (stdin JSON -> stdout JSON)."""

from __future__ import annotations

import json
import math
import sys
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import talib
import yfinance as yf
from arch import arch_model
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")


def _round_opt(val: float | None, digits: int = 2) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _last_finite(arr: np.ndarray) -> float | None:
    if arr is None or len(arr) == 0:
        return None
    val = float(arr[-1])
    if not math.isfinite(val):
        return None
    return val


def _classify_vol_regime(ann_vol_pct: float) -> str:
    if ann_vol_pct < 18.0:
        return "low"
    if ann_vol_pct < 32.0:
        return "moderate"
    if ann_vol_pct < 50.0:
        return "high"
    return "extreme"


def _classify_trend(latest: float, sma50: float | None, sma200: float | None) -> str:
    if sma50 is None or sma200 is None:
        return "insufficient_history"
    if latest > sma50 and sma50 > sma200:
        return "bullish_above_50_200"
    if latest < sma50 and sma50 > sma200 and latest > sma200:
        return "golden_cross_pullback"
    if latest < sma50 and sma50 < sma200:
        return "bearish_below_50_200"
    return "mixed"


def _bars_to_dataframe(bars: list[dict[str, Any]]) -> pd.DataFrame:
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


def _fetch_yf_ohlcv(ticker: str, lookback_days: int) -> pd.DataFrame:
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
    return hist[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).reset_index(drop=True)


def _fit_garch(simple_rets: np.ndarray) -> tuple[float | None, float | None]:
    if len(simple_rets) < 30 or float(np.std(simple_rets)) < 1e-8:
        return None, None
    try:
        rets_pct = simple_rets * 100.0
        am = arch_model(rets_pct, vol="Garch", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        cond_vol_daily_pct = float(res.conditional_volatility[-1])
        garch_ann_pct = cond_vol_daily_pct * math.sqrt(252.0)

        fcast = res.forecast(horizon=5, reindex=False)
        var_mean_pct = float(np.mean(fcast.variance.values[-1]))
        garch_5d_ann_pct = math.sqrt(max(var_mean_pct, 0.0)) * math.sqrt(252.0)
        return _round_opt(garch_ann_pct, 2), _round_opt(garch_5d_ann_pct, 2)
    except Exception:
        return None, None


def _fit_hmm_regime(simple_rets: np.ndarray) -> tuple[str | None, dict[str, float] | None]:
    if len(simple_rets) < 40 or float(np.std(simple_rets)) < 1e-8:
        return None, None
    try:
        rets_pct = simple_rets * 100.0
        roll5 = pd.Series(rets_pct).rolling(5, min_periods=1).std().fillna(float(np.std(rets_pct))).to_numpy()
        features = np.column_stack([rets_pct, roll5])
        hmm = GaussianHMM(n_components=3, covariance_type="diag", n_iter=100, random_state=42)
        hmm.fit(features)
        if not hmm.monitor_.converged:
            return None, None

        # Order states by volatility (variance of return + squared mean rolling vol) ascending.
        state_vol = hmm.covars_[:, 0, 0] + np.square(np.maximum(hmm.means_[:, 1], 0.0))
        order = np.argsort(state_vol)
        labels = ["low", "moderate", "high"]
        state_to_label = {int(state_idx): labels[rank] for rank, state_idx in enumerate(order)}

        probs = hmm.predict_proba(features)[-1]
        regime_probs = {
            state_to_label[i]: round(float(probs[i]), 4)
            for i in range(3)
        }
        latest_state = int(hmm.predict(features)[-1])
        return state_to_label[latest_state], regime_probs
    except Exception:
        return None, None


def compute_volatility_quant(req: dict[str, Any]) -> dict[str, Any]:
    ticker = str(req.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError("ticker is required")
    lookback_days = int(req.get("lookback_days") or 365)

    raw_bars = req.get("bars")
    if isinstance(raw_bars, list) and len(raw_bars) > 0:
        df = _bars_to_dataframe(raw_bars)
        spy_df = _bars_to_dataframe(req["spy_bars"]) if isinstance(req.get("spy_bars"), list) else pd.DataFrame()
    else:
        df = _fetch_yf_ohlcv(ticker, lookback_days)
        spy_df = _fetch_yf_ohlcv("SPY", lookback_days) if ticker != "SPY" else df

    if len(df) < 2:
        raise ValueError(f"insufficient price bars for {ticker}: got {len(df)}, need at least 2")

    close = df["Close"].to_numpy(dtype=np.float64)
    high = df["High"].to_numpy(dtype=np.float64)
    low = df["Low"].to_numpy(dtype=np.float64)
    volume = df["Volume"].to_numpy(dtype=np.float64)
    dates = df["Date"].tolist()

    n = len(close)
    latest_close = float(close[-1])
    if latest_close <= 0 or not math.isfinite(latest_close):
        raise ValueError(f"invalid latest close price for {ticker}: {latest_close}")

    valid_mask = (close[:-1] > 0) & (close[1:] > 0)
    simple_rets = ((close[1:] - close[:-1]) / close[:-1])[valid_mask]
    log_rets = np.log(close[1:] / close[:-1])[valid_mask]
    if len(simple_rets) == 0:
        raise ValueError(f"no valid daily returns for {ticker}")

    # Period highs, lows, and drawdowns.
    period_high = float(np.max(high))
    pos_lows = low[low > 0]
    period_low = float(np.min(pos_lows)) if len(pos_lows) > 0 else 0.0
    pct_from_high = (latest_close - period_high) / period_high * 100.0 if period_high > 0 else 0.0
    pct_from_low = (latest_close - period_low) / period_low * 100.0 if period_low > 0 else 0.0

    running_peak = np.maximum.accumulate(close)
    drawdowns = np.where(running_peak > 0, (close - running_peak) / running_peak * 100.0, 0.0)
    trough_idx = int(np.argmin(drawdowns))
    max_dd_pct = float(drawdowns[trough_idx])
    peak_idx = int(np.argmax(close[: trough_idx + 1])) if trough_idx >= 0 else 0
    current_dd_pct = float(drawdowns[-1])

    # Returns by horizon.
    def ret_over(days: int) -> float | None:
        if n <= days:
            return None
        base = float(close[n - 1 - days])
        if base <= 0:
            return None
        return _round_opt((latest_close - base) / base * 100.0, 2)

    returns_pct = {
        "one_week_pct": ret_over(5),
        "one_month_pct": ret_over(21),
        "three_month_pct": ret_over(63),
        "six_month_pct": ret_over(126),
        "one_year_pct": ret_over(252),
    }

    # Annualized volatility windows.
    def ann_vol(arr: np.ndarray) -> float | None:
        if len(arr) < 2:
            return None
        return float(np.std(arr, ddof=1) * math.sqrt(252.0) * 100.0)

    vol_20 = ann_vol(log_rets[-20:]) if len(log_rets) >= 20 else None
    vol_60 = ann_vol(log_rets[-60:]) if len(log_rets) >= 60 else None
    vol_full = ann_vol(log_rets)

    # TA-Lib technical & volatility indicators.
    atr_14 = _last_finite(talib.ATR(high, low, close, timeperiod=14)) if n >= 15 else None
    atr_14_pct = (atr_14 / latest_close * 100.0) if atr_14 is not None else None
    sma_50 = _last_finite(talib.SMA(close, timeperiod=50)) if n >= 50 else None
    sma_200 = _last_finite(talib.SMA(close, timeperiod=200)) if n >= 200 else None
    price_vs_sma50 = ((latest_close - sma_50) / sma_50 * 100.0) if sma_50 and sma_50 > 0 else None
    price_vs_sma200 = ((latest_close - sma_200) / sma_200 * 100.0) if sma_200 and sma_200 > 0 else None
    rsi_14 = _last_finite(talib.RSI(close, timeperiod=14)) if n >= 15 else None
    adx_14 = _last_finite(talib.ADX(high, low, close, timeperiod=14)) if n >= 28 else None

    macd_val: float | None = None
    macd_sig: float | None = None
    if n >= 35:
        m_line, m_sig, _ = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
        macd_val = _last_finite(m_line)
        macd_sig = _last_finite(m_sig)

    # Volume averages.
    avg_vol_20 = float(np.mean(volume[-20:])) if n >= 20 else None
    avg_vol_60 = float(np.mean(volume[-60:])) if n >= 60 else None
    vol_ratio = (avg_vol_20 / avg_vol_60) if (avg_vol_20 is not None and avg_vol_60 and avg_vol_60 > 0) else None

    # Tail risk & risk-adjusted ratios.
    var_95_daily = float(np.percentile(simple_rets, 5.0) * 100.0)
    tail = simple_rets[simple_rets * 100.0 <= var_95_daily]
    cvar_95_daily = float(np.mean(tail) * 100.0) if len(tail) > 0 else var_95_daily

    mean_ret = float(np.mean(simple_rets))
    std_ret = float(np.std(simple_rets, ddof=1)) if len(simple_rets) >= 2 else 0.0
    sharpe = (mean_ret / std_ret * math.sqrt(252.0)) if std_ret > 1e-12 else None

    downside = np.minimum(simple_rets, 0.0)
    downside_dev = float(math.sqrt(float(np.mean(np.square(downside)))))
    sortino = (mean_ret / downside_dev * math.sqrt(252.0)) if downside_dev > 1e-12 else None

    ann_return_pct = mean_ret * 252.0 * 100.0
    calmar = (ann_return_pct / abs(max_dd_pct)) if max_dd_pct < -1e-6 else None

    # Beta vs SPY.
    beta_spy: float | None = None
    if not spy_df.empty and len(spy_df) >= 20:
        merged = pd.merge(
            df[["Date", "Close"]],
            spy_df[["Date", "Close"]].rename(columns={"Close": "SPY_Close"}),
            on="Date",
            how="inner",
        )
        if len(merged) >= 21:
            s_ret = merged["Close"].pct_change().dropna().to_numpy(dtype=np.float64)
            m_ret = merged["SPY_Close"].pct_change().dropna().to_numpy(dtype=np.float64)
            m_var = float(np.var(m_ret, ddof=1))
            if m_var > 1e-12:
                beta_spy = float(np.cov(s_ret, m_ret, ddof=1)[0, 1] / m_var)

    # GARCH(1,1) & 3-state GaussianHMM.
    garch_vol, garch_5d = _fit_garch(simple_rets)
    hmm_regime, hmm_probs = _fit_hmm_regime(simple_rets)

    regime_vol = vol_20 if vol_20 is not None else (vol_full or 0.0)
    volatility_regime = hmm_regime if hmm_regime is not None else _classify_vol_regime(regime_vol)

    out: dict[str, Any] = {
        "ticker": ticker,
        "engine": "python-quant",
        "bars_analyzed": n,
        "start_date": dates[0],
        "end_date": dates[-1],
        "latest_close": _round_opt(latest_close, 2),
        "returns_pct": {k: v for k, v in returns_pct.items() if v is not None},
        "annualized_vol_20d_pct": _round_opt(vol_20, 2),
        "annualized_vol_60d_pct": _round_opt(vol_60, 2),
        "annualized_vol_full_pct": _round_opt(vol_full, 2),
        "garch_vol_annualized_pct": garch_vol,
        "garch_forecast_5d_pct": garch_5d,
        "volatility_regime": volatility_regime,
        "hmm_regime": hmm_regime,
        "hmm_regime_probs": hmm_probs,
        "period_high": _round_opt(period_high, 2),
        "period_low": _round_opt(period_low, 2),
        "pct_from_high": _round_opt(pct_from_high, 2),
        "pct_from_low": _round_opt(pct_from_low, 2),
        "max_drawdown_pct": _round_opt(max_dd_pct, 2),
        "max_drawdown_peak_date": dates[peak_idx],
        "max_drawdown_trough_date": dates[trough_idx],
        "current_drawdown_pct": _round_opt(current_dd_pct, 2),
        "atr_14": _round_opt(atr_14, 2),
        "atr_14_pct": _round_opt(atr_14_pct, 2),
        "sma_50": _round_opt(sma_50, 2),
        "sma_200": _round_opt(sma_200, 2),
        "price_vs_sma50_pct": _round_opt(price_vs_sma50, 2),
        "price_vs_sma200_pct": _round_opt(price_vs_sma200, 2),
        "trend_signal": _classify_trend(latest_close, sma_50, sma_200),
        "rsi_14": _round_opt(rsi_14, 2),
        "macd": _round_opt(macd_val, 3),
        "macd_signal": _round_opt(macd_sig, 3),
        "adx_14": _round_opt(adx_14, 2),
        "avg_volume_20d": _round_opt(avg_vol_20, 0),
        "avg_volume_60d": _round_opt(avg_vol_60, 0),
        "volume_ratio_20_to_60": _round_opt(vol_ratio, 2),
        "best_day_pct": _round_opt(float(np.max(simple_rets)) * 100.0, 2),
        "worst_day_pct": _round_opt(float(np.min(simple_rets)) * 100.0, 2),
        "var_95_daily_pct": _round_opt(var_95_daily, 2),
        "cvar_95_daily_pct": _round_opt(cvar_95_daily, 2),
        "sharpe_ratio": _round_opt(sharpe, 2),
        "sortino_ratio": _round_opt(sortino, 2),
        "calmar_ratio": _round_opt(calmar, 2),
        "beta_spy": _round_opt(beta_spy, 2),
        "positive_days_pct": _round_opt(float(np.mean(simple_rets > 0.0)) * 100.0, 2),
    }
    return {k: v for k, v in out.items() if v is not None}


def fetch_financials(req: dict[str, Any]) -> dict[str, Any]:
    ticker = str(req.get("ticker", "")).strip().upper()
    statement = str(req.get("statement", "income_statement")).strip().lower()
    timeframe = str(req.get("timeframe", "quarterly")).strip().lower()
    limit = max(1, min(20, int(req.get("limit") or 4)))
    if not ticker:
        raise ValueError("ticker is required")

    t = yf.Ticker(ticker)
    quarterly = timeframe == "quarterly"
    if statement == "income_statement":
        df = t.quarterly_income_stmt if quarterly else t.income_stmt
    elif statement == "balance_sheet":
        df = t.quarterly_balance_sheet if quarterly else t.balance_sheet
    elif statement == "cash_flow":
        df = t.quarterly_cashflow if quarterly else t.cashflow
    else:
        raise ValueError(f"unsupported statement type: {statement}")

    if df is None or df.empty:
        return {"ticker": ticker, "statement": statement, "timeframe": timeframe, "source": "yfinance", "periods": []}

    periods: list[dict[str, Any]] = []
    for col in list(df.columns)[:limit]:
        period_str = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)
        metrics: dict[str, float] = {}
        for idx_name, val in df[col].items():
            if val is not None and pd.notna(val):
                fval = float(val)
                if math.isfinite(fval):
                    metrics[str(idx_name)] = fval
        periods.append({"period_end": period_str, "metrics": metrics})

    return {
        "ticker": ticker,
        "statement": statement,
        "timeframe": timeframe,
        "source": "yfinance",
        "periods": periods,
    }


def fetch_ratios(req: dict[str, Any]) -> dict[str, Any]:
    ticker = str(req.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError("ticker is required")

    info = yf.Ticker(ticker).info or {}
    keys = [
        "currentPrice", "marketCap", "enterpriseValue",
        "trailingPE", "forwardPE", "pegRatio", "priceToBook", "priceToSalesTrailing12Months",
        "enterpriseToRevenue", "enterpriseToEbitda",
        "grossMargins", "operatingMargins", "profitMargins", "ebitdaMargins",
        "returnOnEquity", "returnOnAssets",
        "currentRatio", "quickRatio", "debtToEquity",
        "totalDebt", "totalCash", "freeCashflow", "operatingCashflow",
        "revenueGrowth", "earningsGrowth", "dividendYield", "beta",
    ]
    ratios: dict[str, Any] = {}
    for k in keys:
        val = info.get(k)
        if val is not None:
            if isinstance(val, (int, float)) and not math.isfinite(float(val)):
                continue
            ratios[k] = val

    return {
        "ticker": ticker,
        "source": "yfinance",
        "ratios": ratios,
    }


def main() -> int:
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        action = str(req.get("action", "")).strip().lower()
        if action == "volatility_quant":
            res = compute_volatility_quant(req)
        elif action == "financials":
            res = fetch_financials(req)
        elif action == "ratios":
            res = fetch_ratios(req)
        else:
            raise ValueError(f"unknown action: {action!r}")
        sys.stdout.write(json.dumps(res) + "\n")
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"error": str(exc)}) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
