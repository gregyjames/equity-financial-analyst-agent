"""Quantitative volatility, tail-risk, drawdown, and risk-adjusted return metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as _kurtosis, skew as _skew

from data import (
    bars_to_dataframe,
    fetch_yf_ohlcv,
    fetch_yf_risk_free_rate_pct,
    round_opt,
    sanitize_returns_for_fhs,
)
from models import classify_vol_regime, fit_garch_fhs, fit_hmm_regime
from technicals import compute_technicals
from volume_profile import compute_volume_profile


def _annualized_vol(arr: np.ndarray) -> float | None:
    if len(arr) < 2:
        return None
    return float(np.std(arr, ddof=1) * math.sqrt(252.0) * 100.0)


def _compute_beta_spy(df: pd.DataFrame, spy_df: pd.DataFrame) -> tuple[float | None, float | None]:
    if df.empty or spy_df.empty or len(df) < 61 or len(spy_df) < 61:
        return None, None
    s_df = df[["Date", "Close"]].copy()
    m_df = spy_df[["Date", "Close"]].copy()
    s_df["s_prev"] = s_df["Date"].shift(1)
    m_df["m_prev"] = m_df["Date"].shift(1)
    s_df["s_ret"] = pd.to_numeric(s_df["Close"], errors="coerce").pct_change()
    m_df["m_ret"] = pd.to_numeric(m_df["Close"], errors="coerce").pct_change()
    merged = pd.merge(
        s_df[["Date", "s_prev", "s_ret"]].dropna(),
        m_df[["Date", "m_prev", "m_ret"]].dropna(),
        on="Date",
        how="inner",
    )
    merged = merged[merged["s_prev"] == merged["m_prev"]]
    if len(merged) < 60:
        return None, None
    s_ret = merged["s_ret"].to_numpy(dtype=np.float64)
    m_ret = merged["m_ret"].to_numpy(dtype=np.float64)
    m_var = float(np.var(m_ret, ddof=1))
    s_var = float(np.var(s_ret, ddof=1))
    if m_var <= 1e-12:
        return None, None
    cov = float(np.cov(s_ret, m_ret, ddof=1)[0, 1])
    beta = cov / m_var
    r_sq = (cov * cov) / (s_var * m_var) if s_var > 1e-12 else None
    return beta, r_sq


def compute_volatility_quant(req: dict[str, Any]) -> dict[str, Any]:
    """Compute full volatility, drawdown, TA-Lib, GARCH(1,1), HMM, and tail-risk report."""
    ticker = str(req.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError("ticker is required")
    lookback_days = int(req.get("lookback_days") or 365)

    raw_bars = req.get("bars")
    if isinstance(raw_bars, list) and len(raw_bars) > 0:
        df = bars_to_dataframe(raw_bars)
        spy_df = bars_to_dataframe(req["spy_bars"]) if isinstance(req.get("spy_bars"), list) else pd.DataFrame()
    else:
        df = fetch_yf_ohlcv(ticker, lookback_days)
        spy_df = fetch_yf_ohlcv("SPY", lookback_days) if ticker != "SPY" else df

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
    c0 = close[:-1][valid_mask]
    c1 = close[1:][valid_mask]
    simple_rets = (c1 - c0) / c0
    log_rets = np.log(c1 / c0)
    if len(simple_rets) == 0:
        raise ValueError(f"no valid daily returns for {ticker}")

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

    def ret_over(days: int) -> float | None:
        if n <= days:
            return None
        base = float(close[n - 1 - days])
        if base <= 0:
            return None
        return round_opt((latest_close - base) / base * 100.0, 2)

    returns_pct = {
        k: v
        for k, v in {
            "one_week_pct": ret_over(5),
            "one_month_pct": ret_over(21),
            "three_month_pct": ret_over(63),
            "six_month_pct": ret_over(126),
            "one_year_pct": ret_over(252),
        }.items()
        if v is not None
    }

    vol_20 = _annualized_vol(log_rets[-20:]) if len(log_rets) >= 20 else None
    vol_60 = _annualized_vol(log_rets[-60:]) if len(log_rets) >= 60 else None
    vol_full = _annualized_vol(log_rets)

    techs = compute_technicals(high, low, close, latest_close)

    avg_vol_20 = float(np.mean(volume[-20:])) if n >= 20 else None
    avg_vol_60 = float(np.mean(volume[-60:])) if n >= 60 else None
    vol_ratio = (avg_vol_20 / avg_vol_60) if (avg_vol_20 is not None and avg_vol_60 and avg_vol_60 > 0) else None

    var_95_hs = float(np.percentile(simple_rets, 5.0) * 100.0)
    tail_95_hs = simple_rets[simple_rets * 100.0 <= var_95_hs]
    cvar_95_hs = float(np.mean(tail_95_hs) * 100.0) if len(tail_95_hs) > 0 else var_95_hs

    var_99_hs = float(np.percentile(simple_rets, 1.0) * 100.0)
    tail_99_hs = simple_rets[simple_rets * 100.0 <= var_99_hs]
    cvar_99_hs = float(np.mean(tail_99_hs) * 100.0) if len(tail_99_hs) > 0 else var_99_hs

    ret_skew: float | None = None
    ret_kurt: float | None = None
    if len(simple_rets) >= 20 and float(np.std(simple_rets)) > 1e-12:
        sk = float(_skew(simple_rets, bias=False))
        ku = float(_kurtosis(simple_rets, fisher=True, bias=False))
        if math.isfinite(sk):
            ret_skew = sk
        if math.isfinite(ku):
            ret_kurt = ku

    raw_rf = req.get("risk_free_rate_pct")
    if raw_rf is not None:
        rf_pct = float(raw_rf)
    elif isinstance(raw_bars, list) and len(raw_bars) > 0:
        rf_pct = 0.0
    else:
        rf_pct = fetch_yf_risk_free_rate_pct()
    rf_daily = (1.0 + rf_pct / 100.0) ** (1.0 / 252.0) - 1.0

    sharpe: float | None = None
    sortino: float | None = None
    calmar: float | None = None
    if len(simple_rets) >= 60:
        excess_rets = simple_rets - rf_daily
        mean_excess = float(np.mean(excess_rets))
        std_ret = float(np.std(excess_rets, ddof=1))
        if std_ret > 1e-12:
            sharpe = mean_excess / std_ret * math.sqrt(252.0)

        downside = np.minimum(excess_rets, 0.0)
        downside_dev = float(math.sqrt(float(np.mean(np.square(downside)))))
        if downside_dev > 1e-12:
            sortino = mean_excess / downside_dev * math.sqrt(252.0)

        if close[0] > 0 and max_dd_pct < -1e-6:
            cagr_pct = ((latest_close / float(close[0])) ** (252.0 / float(len(simple_rets))) - 1.0) * 100.0
            calmar = cagr_pct / abs(max_dd_pct)

    beta_spy, r_sq_spy = _compute_beta_spy(df, spy_df)
    bench_close: float | None = None
    bench_ticker: str | None = None
    if not spy_df.empty:
        bc = float(spy_df["Close"].iloc[-1])
        if math.isfinite(bc) and bc > 0.0:
            bench_close = bc
            bench_ticker = "SPY"
    clean_rets_fhs, hygiene = sanitize_returns_for_fhs(close, volume)
    garch_res = fit_garch_fhs(clean_rets_fhs)
    garch_vol = garch_res.get("garch_vol")
    garch_5d = garch_res.get("garch_5d")
    garch_nu = garch_res.get("garch_nu")
    hmm_regime, hmm_probs = fit_hmm_regime(simple_rets)

    if garch_res.get("var_95_fhs_pct") is not None and garch_res.get("cvar_95_fhs_pct") is not None:
        if garch_res.get("garch_model_type") == "ewma_vt_fallback":
            tail_risk_method = "ewma_fhs_fallback"
        else:
            tail_risk_method = "garch_t_fhs"
        var_95_primary = garch_res["var_95_fhs_pct"]
        cvar_95_primary = garch_res["cvar_95_fhs_pct"]
        var_99_primary = garch_res.get("var_99_fhs_pct", round_opt(var_99_hs, 2))
        cvar_99_primary = garch_res.get("cvar_99_fhs_pct", round_opt(cvar_99_hs, 2))
    else:
        tail_risk_method = "historical_simulation_fallback"
        var_95_primary = round_opt(var_95_hs, 2)
        cvar_95_primary = round_opt(cvar_95_hs, 2)
        var_99_primary = round_opt(var_99_hs, 2)
        cvar_99_primary = round_opt(cvar_99_hs, 2)

    regime_vol = garch_vol if garch_vol is not None else (vol_20 if vol_20 is not None else (vol_full or 0.0))
    volatility_regime = classify_vol_regime(regime_vol)

    out: dict[str, Any] = {
        "ticker": ticker,
        "engine": "python-quant",
        "bars_analyzed": n,
        "start_date": dates[0],
        "end_date": dates[-1],
        "latest_close": round_opt(latest_close, 2),
        "returns_pct": returns_pct,
        "annualized_vol_20d_pct": round_opt(vol_20, 2),
        "annualized_vol_60d_pct": round_opt(vol_60, 2),
        "annualized_vol_full_pct": round_opt(vol_full, 2),
        "garch_model_type": garch_res.get("garch_model_type"),
        "garch_gamma": garch_res.get("garch_gamma"),
        "garch_vol_annualized_pct": garch_vol,
        "garch_forecast_5d_pct": garch_5d,
        "garch_nu": garch_nu,
        "volatility_regime": volatility_regime,
        "hmm_regime": hmm_regime,
        "hmm_relative_regime": hmm_regime,
        "hmm_regime_probs": hmm_probs,
        "period_high": round_opt(period_high, 2),
        "period_low": round_opt(period_low, 2),
        "pct_from_high": round_opt(pct_from_high, 2),
        "pct_from_low": round_opt(pct_from_low, 2),
        "max_drawdown_pct": round_opt(max_dd_pct, 2),
        "max_drawdown_peak_date": dates[peak_idx],
        "max_drawdown_trough_date": dates[trough_idx],
        "current_drawdown_pct": round_opt(current_dd_pct, 2),
        **techs,
        "avg_volume_20d": round_opt(avg_vol_20, 0),
        "avg_volume_60d": round_opt(avg_vol_60, 0),
        "volume_ratio_20_to_60": round_opt(vol_ratio, 2),
        "best_day_pct": round_opt(float(np.max(simple_rets)) * 100.0, 2),
        "worst_day_pct": round_opt(float(np.min(simple_rets)) * 100.0, 2),
        "tail_risk_method": tail_risk_method,
        "var_95_daily_pct": var_95_primary,
        "cvar_95_daily_pct": cvar_95_primary,
        "var_99_daily_pct": var_99_primary,
        "cvar_99_daily_pct": cvar_99_primary,
        "var_95_5d_fhs_pct": garch_res.get("var_95_5d_fhs_pct"),
        "cvar_95_5d_fhs_pct": garch_res.get("cvar_95_5d_fhs_pct"),
        "var_99_evt_pct": garch_res.get("var_99_evt_pct"),
        "cvar_99_evt_pct": garch_res.get("cvar_99_evt_pct"),
        "fhs_lb_z_pvalue": garch_res.get("fhs_lb_z_pvalue"),
        "fhs_lb_z2_pvalue": garch_res.get("fhs_lb_z2_pvalue"),
        "fhs_diagnostics_ok": garch_res.get("fhs_diagnostics_ok"),
        "fhs_resid_count": garch_res.get("fhs_resid_count"),
        "fhs_99_tail_obs": garch_res.get("fhs_99_tail_obs"),
        "fhs_thin_99_tail": garch_res.get("fhs_thin_99_tail"),
        "fhs_bad_ticks_removed": hygiene["fhs_bad_ticks_removed"],
        "fhs_stale_bars_removed": hygiene["fhs_stale_bars_removed"],
        "var_95_hs_pct": round_opt(var_95_hs, 2),
        "cvar_95_hs_pct": round_opt(cvar_95_hs, 2),
        "var_95_student_t_pct": garch_res.get("var_95_student_t_pct"),
        "cvar_95_student_t_pct": garch_res.get("cvar_95_student_t_pct"),
        "var_95_normal_pct": garch_res.get("var_95_normal_pct"),
        "cvar_95_normal_pct": garch_res.get("cvar_95_normal_pct"),
        "return_skewness": round_opt(ret_skew, 2),
        "return_excess_kurtosis": round_opt(ret_kurt, 2),
        "sharpe_ratio": round_opt(sharpe, 2),
        "sortino_ratio": round_opt(sortino, 2),
        "calmar_ratio": round_opt(calmar, 2),
        "risk_free_rate_pct": round_opt(rf_pct, 2),
        "beta_spy": round_opt(beta_spy, 2),
        "r_squared_spy": round_opt(r_sq_spy, 3),
        "benchmark_ticker": bench_ticker,
        "benchmark_close": round_opt(bench_close, 2),
        "positive_days_pct": round_opt(float(np.mean(simple_rets > 0.0)) * 100.0, 2),
        "volume_profile": compute_volume_profile(df, latest_close),
    }
    return {k: v for k, v in out.items() if v is not None}
