"""Unit tests for the modular quant/ package (offline synthetic bars + CLI contract)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from data import bars_to_dataframe, round_opt, ttl_cache_get, ttl_cache_set
from engine import handle_request
from fundamentals import fetch_financials, fetch_ratios
from models import classify_vol_regime, fit_garch, fit_hmm_regime
from technicals import classify_trend, compute_technicals
from volatility import compute_volatility_quant
from volume_profile import compute_volume_profile

ENGINE_PATH = Path(__file__).resolve().parent / "engine.py"


def _make_synthetic_bars(n: int = 120) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(42)
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    bars = []
    spy_bars = []
    price = 100.0
    spy = 500.0
    for i in range(n):
        if i < n // 3:
            ret = float(rng.normal(0.001, 0.008))
        elif i < (2 * n) // 3:
            # Higher-volatility drawdown & oscillation regime.
            ret = float(rng.normal(-0.002, 0.025))
        else:
            ret = float(rng.normal(0.0015, 0.010))
        price *= 1.0 + ret
        spy *= 1.0 + (ret * 0.6 + float(rng.normal(0.0003, 0.004)))
        d = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        bars.append({
            "date": d,
            "open": price * 0.996,
            "high": price * 1.012,
            "low": price * 0.988,
            "close": price,
            "volume": 1_000_000 + i * 5000,
        })
        spy_bars.append({
            "date": d,
            "open": spy * 0.998,
            "high": spy * 1.006,
            "low": spy * 0.994,
            "close": spy,
            "volume": 50_000_000,
        })
    return bars, spy_bars


def test_data_helpers():
    assert round_opt(3.14159, 2) == 3.14
    assert round_opt(float("nan")) is None
    assert round_opt(None) is None
    df = bars_to_dataframe([
        {"Date": "2026-01-03", "Close": 102, "High": 103, "Low": 101, "Open": 101, "Volume": 100},
        {"date": "2026-01-02", "close": 100, "high": 101, "low": 99, "open": 100, "volume": 90},
    ])
    assert list(df["Date"]) == ["2026-01-02", "2026-01-03"]

    df_dup = bars_to_dataframe([
        {"date": "2026-01-02", "close": 100, "high": 101, "low": 99, "open": 100, "volume": 90},
        {"date": "2026-01-02", "close": 105, "high": 106, "low": 104, "open": 105, "volume": 120},
    ])
    assert len(df_dup) == 1 and float(df_dup["Close"].iloc[0]) == 105.0

    # Zero/negative close bars in the middle must not cause division/log warnings or NaN returns.
    bars, _ = _make_synthetic_bars(20)
    bars[5]["close"] = 0.0
    bars[6]["close"] = -1.0
    res = compute_volatility_quant({"action": "volatility_quant", "ticker": "TEST", "bars": bars})
    assert res["bars_analyzed"] == 20 and res["latest_close"] > 0

    ttl_cache_set(("test", "k1"), {"v": 42}, ttl=60.0)
    hit, val = ttl_cache_get(("test", "k1"))
    assert hit is True and val == {"v": 42}
    ttl_cache_set(("test", "expired"), {"v": 1}, ttl=-1.0)
    hit_exp, _ = ttl_cache_get(("test", "expired"))
    assert hit_exp is False


def test_technicals_and_trend():
    assert classify_trend(100, None, 90) == "insufficient_history"
    assert classify_trend(120, 110, 100) == "bullish_above_50_200"
    assert classify_trend(105, 110, 100) == "golden_cross_pullback"
    assert classify_trend(85, 90, 100) == "bearish_below_50_200"
    assert classify_trend(105, 95, 100) == "mixed"

    bars, _ = _make_synthetic_bars(60)
    df = bars_to_dataframe(bars)
    techs = compute_technicals(
        df["High"].to_numpy(dtype=np.float64),
        df["Low"].to_numpy(dtype=np.float64),
        df["Close"].to_numpy(dtype=np.float64),
        float(df["Close"].iloc[-1]),
    )
    assert techs["atr_14"] > 0
    assert techs["bb_upper"] > techs["bb_middle"] > techs["bb_lower"]
    assert 0 <= techs["rsi_14"] <= 100


def test_models_garch_hmm_and_regime():
    assert classify_vol_regime(12.0) == "low"
    assert classify_vol_regime(25.0) == "moderate"
    assert classify_vol_regime(40.0) == "high"
    assert classify_vol_regime(60.0) == "extreme"

    bars, _ = _make_synthetic_bars(150)
    close = bars_to_dataframe(bars)["Close"].to_numpy(dtype=np.float64)
    rets = (close[1:] - close[:-1]) / close[:-1]

    # < 60 observations must be gated for GARCH, < 120 for HMM.
    assert fit_garch(rets[:40]) == (None, None, None)
    assert fit_hmm_regime(rets[:100]) == (None, None)

    garch_vol, garch_5d, garch_nu = fit_garch(rets)
    assert garch_vol > 0 and garch_5d > 0 and garch_nu is not None and garch_nu > 2.0

    regime, probs = fit_hmm_regime(rets)
    assert regime in {"calm", "normal", "stressed"}
    assert abs(sum(probs.values()) - 1.0) < 0.01
    assert regime == max(probs, key=probs.get)


def test_volatility_quant_synthetic_bars():
    bars, spy_bars = _make_synthetic_bars(150)
    res = compute_volatility_quant({
        "action": "volatility_quant",
        "ticker": "nvda",
        "lookback_days": 180,
        "bars": bars,
        "spy_bars": spy_bars,
    })

    assert res["ticker"] == "NVDA"
    assert res["engine"] == "python-quant"
    assert res["bars_analyzed"] == 150
    assert res["latest_close"] > 0
    assert res["max_drawdown_pct"] < 0
    assert res["atr_14"] > 0 and res["atr_14_pct"] > 0
    assert res["sma_50"] > 0
    assert 0 <= res["rsi_14"] <= 100
    assert "macd" in res and "macd_signal" in res
    assert res["adx_14"] > 0
    assert res["bb_upper"] > res["bb_lower"]
    assert res["var_95_daily_pct"] < 0
    assert res["cvar_95_daily_pct"] <= res["var_95_daily_pct"]
    assert res["garch_vol_annualized_pct"] > 0
    assert res["garch_forecast_5d_pct"] > 0
    assert res["hmm_regime"] in {"calm", "normal", "stressed"}
    assert res["hmm_relative_regime"] == res["hmm_regime"]
    assert res["volatility_regime"] in {"low", "moderate", "high", "extreme"}
    assert res["hmm_regime"] == max(res["hmm_regime_probs"], key=res["hmm_regime_probs"].get)
    assert abs(sum(res["hmm_regime_probs"].values()) - 1.0) < 0.01
    assert "sharpe_ratio" in res and "sortino_ratio" in res and "calmar_ratio" in res
    assert res["beta_spy"] > 0
    assert res["benchmark_ticker"] == "SPY" and res["benchmark_close"] > 0

    # High-vol stock (~60%+ annualized vol) must never be labeled volatility_regime == "low" by HMM.
    rng = np.random.default_rng(7)
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    hv_bars = []
    px = 100.0
    for i in range(150):
        sd = 0.06 if i < 100 else 0.032  # 95% -> 51% annualized vol: relatively calmer at end, still high/extreme absolute!
        px *= 1.0 + float(rng.normal(0.0, sd))
        d = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        hv_bars.append({"date": d, "open": px, "high": px * 1.02, "low": px * 0.98, "close": px, "volume": 1000})
    hv_res = compute_volatility_quant({"action": "volatility_quant", "ticker": "HV", "bars": hv_bars})
    assert hv_res["volatility_regime"] in {"high", "extreme"}


def test_fundamentals_validation_and_dispatcher(monkeypatch):
    import pandas as pd
    import fundamentals

    with pytest.raises(ValueError, match="ticker is required"):
        fetch_financials({"ticker": ""})
    with pytest.raises(ValueError, match="unsupported statement type"):
        fetch_financials({"ticker": "AAPL", "statement": "invalid"})
    with pytest.raises(ValueError, match="ticker is required"):
        fetch_ratios({})
    with pytest.raises(ValueError, match="unknown action"):
        handle_request({"action": "nope"})

    class _FakeTicker:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [100.0, 45.0, 999.0], "2026-06-30": [95.0, 42.0, 888.0]},
            index=["Total Revenue", "Gross Profit", "Obscure Non Core Line Item"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [50.0, 10.0], "2026-06-30": [48.0, 12.0]},
            index=["Total Assets", "Total Debt"],
        )
        quarterly_cashflow = pd.DataFrame(
            {"2026-09-30": [30.0, -5.0, 25.0], "2026-06-30": [28.0, -4.0, 24.0]},
            index=["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow"],
        )

    monkeypatch.setattr(fundamentals, "get_yf_ticker", lambda _t: _FakeTicker())
    all_res = fetch_financials({"ticker": "TESTALL", "statement": "all", "timeframe": "quarterly", "limit": 2})
    assert all_res["statement"] == "all"
    assert len(all_res["income_statement"]) == 2
    assert "Total Revenue" in all_res["income_statement"][0]["metrics"]
    assert "Obscure Non Core Line Item" not in all_res["income_statement"][0]["metrics"]
    assert "Total Debt" in all_res["balance_sheet"][0]["metrics"]
    assert "Free Cash Flow" in all_res["cash_flow"][0]["metrics"]


def test_beta_spy_gap_and_minimum_sample_size():
    from volatility import _compute_beta_spy

    # < 60 aligned return observations must return (None, None).
    short_bars, short_spy = _make_synthetic_bars(50)
    b_short, r_short = _compute_beta_spy(bars_to_dataframe(short_bars), bars_to_dataframe(short_spy))
    assert b_short is None and r_short is None

    # Build 100 bars with r_stock = 1.5 * r_spy, then drop 5 days from stock to simulate a halt gap.
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    stock_bars, spy_bars = [], []
    s_px, m_px = 100.0, 500.0
    for i in range(100):
        m_ret = 0.012 if i % 2 == 0 else -0.008
        s_ret = 1.5 * m_ret
        s_px *= 1.0 + s_ret
        m_px *= 1.0 + m_ret
        d = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        stock_bars.append({"date": d, "open": s_px, "high": s_px, "low": s_px, "close": s_px, "volume": 1000})
        spy_bars.append({"date": d, "open": m_px, "high": m_px, "low": m_px, "close": m_px, "volume": 1000})

    # Drop days 40..44 from stock_bars.
    gapped_stock = stock_bars[:40] + stock_bars[45:]
    beta, r_sq = _compute_beta_spy(bars_to_dataframe(gapped_stock), bars_to_dataframe(spy_bars))
    assert beta is not None and abs(beta - 1.5) < 0.05
    assert r_sq is not None and r_sq > 0.99


    # < 60 returns must gate Sharpe, Sortino, and Calmar.
    short_bars, _ = _make_synthetic_bars(45)
    short_res = compute_volatility_quant({"action": "volatility_quant", "ticker": "TEST", "bars": short_bars})
    assert "sharpe_ratio" not in short_res
    assert "sortino_ratio" not in short_res
    assert "calmar_ratio" not in short_res


def test_sharpe_sortino_calmar_cagr_rf_and_gating():
    # Flat high-vol series: +10% then -9.090909% repeatedly -> close[-1] == close[0], geometric CAGR == 0%.
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    flat_bars = []
    px = 100.0
    for i in range(65):
        if i > 0:
            px = px * 1.10 if i % 2 == 1 else px / 1.10
        d = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        flat_bars.append({"date": d, "open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1000})

    flat_res = compute_volatility_quant({"action": "volatility_quant", "ticker": "FLAT", "bars": flat_bars})
    assert abs(flat_res["calmar_ratio"]) < 1e-6
    assert flat_res["risk_free_rate_pct"] == 0.0

    bars, _ = _make_synthetic_bars(120)
    res0 = compute_volatility_quant({"action": "volatility_quant", "ticker": "NVDA", "bars": bars, "risk_free_rate_pct": 0.0})
    res5 = compute_volatility_quant({"action": "volatility_quant", "ticker": "NVDA", "bars": bars, "risk_free_rate_pct": 5.0})
    assert res0["risk_free_rate_pct"] == 0.0
    assert res5["risk_free_rate_pct"] == 5.0
    assert res5["sharpe_ratio"] < res0["sharpe_ratio"]
    assert res5["sortino_ratio"] < res0["sortino_ratio"]


def test_cli_stdin_stdout_and_error_handling():
    bars, _ = _make_synthetic_bars(60)
    proc = subprocess.run(
        [sys.executable, str(ENGINE_PATH)],
        input=json.dumps({"action": "volatility_quant", "ticker": "AAPL", "bars": bars}),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["ticker"] == "AAPL"
    assert out["engine"] == "python-quant"

    err_proc = subprocess.run(
        [sys.executable, str(ENGINE_PATH)],
        input=json.dumps({"action": "unknown_action"}),
        text=True,
        capture_output=True,
        check=False,
    )
    assert err_proc.returncode == 1
    err_out = json.loads(err_proc.stdout)
    assert "unknown action" in err_out["error"]


def test_volume_profile_bimodal_and_edge_cases():
    import pandas as pd

    # Edge cases: < 10 bars, zero volume, flat range -> None.
    assert compute_volume_profile(pd.DataFrame([{"High": 10, "Low": 9, "Close": 9.5, "Volume": 100}] * 5), 9.5) is None
    zero_vol = pd.DataFrame([{"High": 10, "Low": 9, "Close": 9.5, "Volume": 0}] * 15)
    assert compute_volume_profile(zero_vol, 9.5) is None
    flat_rng = pd.DataFrame([{"High": 10, "Low": 10, "Close": 10, "Volume": 100}] * 15)
    assert compute_volume_profile(flat_rng, 10.0) is None

    # Bimodal synthetic volume: heavy cluster around 100-105 (POC) and 120-125 (secondary HVN),
    # with an air pocket (LVN) around 112-115.
    rows = []
    for i in range(15):
        rows.append({"High": 104.0, "Low": 100.0, "Close": 102.0, "Volume": 1_000_000})
    for i in range(5):
        rows.append({"High": 115.0, "Low": 110.0, "Close": 112.5, "Volume": 50_000})
    for i in range(10):
        rows.append({"High": 124.0, "Low": 120.0, "Close": 122.0, "Volume": 400_000})
    for i in range(5):
        rows.append({"High": 122.5, "Low": 121.5, "Close": 122.0, "Volume": 600_000})
    df = pd.DataFrame(rows)

    vp = compute_volume_profile(df, latest_close=114.0, num_bins=24)
    assert vp is not None
    assert vp["val"] <= vp["poc"] <= vp["vah"]
    assert 99.0 <= vp["poc"] <= 105.0
    assert vp["price_position"] in {"inside_value_area", "above_value_area", "below_value_area"}
    assert len(vp["hvn_levels"]) >= 1
    assert len(vp["lvn_levels"]) >= 1
    assert any(107.0 <= lvl <= 118.0 for lvl in vp["lvn_levels"])
    assert vp["nearest_support"] is not None and vp["nearest_support"] < 114.0
    assert vp["nearest_resistance"] is not None and vp["nearest_resistance"] > 114.0


def test_full_quant_bundle_offline(monkeypatch):
    import pandas as pd
    import engine
    import fundamentals

    bars, spy_bars = _make_synthetic_bars(80)

    class _FakeBundleTicker:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [200.0, 90.0]},
            index=["Total Revenue", "Gross Profit"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [150.0, 20.0]},
            index=["Total Assets", "Total Debt"],
        )
        quarterly_cashflow = pd.DataFrame(
            {"2026-09-30": [60.0, 45.0]},
            index=["Operating Cash Flow", "Free Cash Flow"],
        )
        info = {"trailingPE": 25.4, "marketCap": 1_000_000_000}

    monkeypatch.setattr(fundamentals, "get_yf_ticker", lambda _t: _FakeBundleTicker())

    res = handle_request({
        "action": "full_quant_bundle",
        "ticker": "BUNDLETEST",
        "bars": bars,
        "spy_bars": spy_bars,
        "timeframe": "quarterly",
        "limit": 2,
        "risk_free_rate_pct": 4.10,
        "wacc_risk_free_rate_pct": 5.04,
    })
    assert res["ticker"] == "BUNDLETEST"
    assert res["volatility"]["engine"] == "python-quant"
    assert res["volatility"]["risk_free_rate_pct"] == 4.10
    assert res["valuation"]["wacc"]["risk_free_pct"] == 5.04
    assert res["valuation"]["wacc"]["rf_source"] == "explicit"
    assert res["financials"]["statement"] == "all"
    assert res["financials"]["income_statement"][0]["metrics"]["Total Revenue"] == 200.0
    assert res["ratios"]["ratios"]["trailingPE"] == 25.4

    # Verify per-section error isolation when one sub-call fails.
    def _boom(_req):
        raise RuntimeError("ratios unavailable")

    monkeypatch.setattr(engine, "fetch_ratios", _boom)
    partial = handle_request({
        "action": "full_quant_bundle",
        "ticker": "BUNDLETEST",
        "bars": bars,
    })
    assert partial["volatility"]["engine"] == "python-quant"
    assert partial["ratios"] == {"error": "ratios unavailable"}


def test_valuation_wacc_dcf_and_reverse_dcf():
    from valuation import compute_dcf_matrix, compute_reverse_dcf, compute_wacc

    wacc = compute_wacc(risk_free_pct=4.0, beta=1.2, market_cap=900.0, total_debt=100.0, interest_expense=5.0)
    # Ke = 4 + 1.2*5 = 10.0%; Kd_after = 5% * 0.79 = 3.95%; WACC = 0.9*10 + 0.1*3.95 = 9.395 -> 9.40
    assert wacc["cost_of_equity_pct"] == 10.0
    assert wacc["cost_of_debt_after_tax_pct"] == 3.95
    assert abs(wacc["wacc_pct"] - 9.4) <= 0.01

    # Negative FCF graceful handling
    neg = compute_dcf_matrix(base_fcf=-50.0, shares=100.0, net_debt=10.0, wacc_pct=9.4, fcf_growth_pct=10.0)
    assert neg["dcf_applicable"] is False
    assert neg["reason"] == "negative_or_missing_fcf"

    # DCF matrix + Reverse-DCF exact round-trip recovery
    dcf = compute_dcf_matrix(
        base_fcf=100.0,
        shares=100.0,
        net_debt=50.0,
        wacc_pct=9.4,
        fcf_growth_pct=12.0,
        terminal_growth_pct=2.5,
        years=5,
        current_price=20.0,
    )
    assert dcf["dcf_applicable"] is True
    assert dcf["dcf_bear_value"] < dcf["dcf_base_value"] < dcf["dcf_bull_value"]

    implied_cagr = compute_reverse_dcf(
        target_price=dcf["dcf_base_value"],
        base_fcf=100.0,
        shares=100.0,
        net_debt=50.0,
        wacc_pct=9.4,
        terminal_growth_pct=2.5,
        years=5,
    )
    assert implied_cagr is not None and abs(implied_cagr - 12.0) < 0.05


def test_options_chain_iv_skew_and_implied_move():
    import pandas as pd
    from options import analyze_option_chain_df

    calls = pd.DataFrame([
        {"strike": 95.0, "impliedVolatility": 0.34, "bid": 7.0, "ask": 7.4, "lastPrice": 7.2, "openInterest": 200},
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.8, "ask": 4.2, "lastPrice": 4.0, "openInterest": 1000},
        {"strike": 107.0, "impliedVolatility": 0.27, "bid": 1.1, "ask": 1.3, "lastPrice": 1.2, "openInterest": 300},
    ])
    puts = pd.DataFrame([
        {"strike": 92.5, "impliedVolatility": 0.36, "bid": 1.4, "ask": 1.6, "lastPrice": 1.5, "openInterest": 900},
        {"strike": 100.0, "impliedVolatility": 0.32, "bid": 3.4, "ask": 3.8, "lastPrice": 3.6, "openInterest": 1200},
        {"strike": 105.0, "impliedVolatility": 0.29, "bid": 6.5, "ask": 6.9, "lastPrice": 6.7, "openInterest": 150},
    ])

    res = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28, garch_vol_pct=25.0)
    assert res["available"] is True
    assert res["atm_call_iv_pct"] == 30.0
    assert res["atm_put_iv_pct"] == 32.0
    assert res["atm_iv_pct"] == 31.0
    assert res["iv_to_garch_ratio"] == 1.24
    assert res["iv_regime"] == "rich_options"
    # Skew = OTM put IV (36.0) - OTM call IV (27.0) = 9.0
    assert res["put_call_skew_pct"] == 9.0
    # Implied move = (4.0 + 3.6) / 100.0 * 100 = 7.6%
    assert res["implied_move_pct"] == 7.6
    # Put/Call OI = (900+1200+150) / (200+1000+300) = 2250 / 1500 = 1.5
    assert res["put_call_oi_ratio"] == 1.5

    collar = res["suggested_collar"]
    assert collar["expiry"] == "2026-12-18" and collar["dte"] == 28
    assert collar["put_strike"] == 92.5 and collar["put_mid"] == 1.5
    assert collar["call_strike"] == 107.0 and collar["call_mid"] == 1.2
    assert collar["net_cost"] == 0.3
    assert collar["downside_floor_pct"] == -7.5
    assert collar["upside_cap_pct"] == 7.0


def test_gaap_ttm_fcf_and_sbc_adjustment(monkeypatch):
    import pandas as pd
    import valuation

    cf_df = pd.DataFrame(
        {
            "2026-09-30": [30_000.0, -3_000.0, 3_000.0],
            "2026-06-30": [28_000.0, -2_500.0, 3_100.0],
            "2026-03-31": [26_000.0, -2_500.0, 2_900.0],
            "2025-12-31": [36_000.0, -3_000.0, 3_000.0],
        },
        index=["Operating Cash Flow", "Capital Expenditure", "Stock Based Compensation"],
    )
    ttm = valuation.compute_ttm_fcf_from_cashflow(cf_df)
    # OCF = 120,000; CapEx = 11,000 -> GAAP TTM FCF = 109,000; SBC = 12,000 -> SBC-adj = 97,000
    assert ttm["gaap_ttm_fcf"] == 109_000.0
    assert ttm["ttm_sbc"] == 12_000.0
    assert ttm["sbc_adjusted_fcf"] == 97_000.0

    class _FakeValTicker:
        quarterly_cashflow = cf_df
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [1_000.0],
                "2026-06-30": [1_000.0],
                "2026-03-31": [1_000.0],
                "2025-12-31": [1_000.0],
            },
            index=["Interest Expense"],
        )
        info = {
            "currentPrice": 200.0,
            "marketCap": 3_000_000.0,
            "totalDebt": 100_000.0,
            "totalCash": 50_000.0,
            "sharesOutstanding": 15_000.0,
            "freeCashflow": 99_999.0,  # Should be superseded by GAAP TTM FCF 109,000
            "beta": 1.1,
            "revenueGrowth": 0.08,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _t: _FakeValTicker())
    res = valuation.compute_valuation("AAPL_TEST", risk_free_rate_pct=4.2)
    assert res["fcf_source"] == "quarterly_cashflow_4q"
    assert res["gaap_ttm_fcf"] == 109_000.0
    assert res["ttm_interest_expense"] == 4_000.0
    # FCFF = 109,000 + 4,000 * (1 - 0.21) = 112,160
    assert res["fcff_ttm"] == 112_160.0
    assert res["sbc_adjusted_fcf"] == 97_000.0
    assert res["yf_info_fcf"] == 99_999.0
    assert res["dcf"]["base_fcf"] == 112_160.0
    assert abs(res["p_fcf_gaap"] - (3_000_000.0 / 109_000.0)) < 0.05
    assert abs(res["p_fcf_sbc_adj"] - (3_000_000.0 / 97_000.0)) < 0.05

    # Partial 5th trailing NaN column must not corrupt 4-quarter sum.
    cf_partial = pd.DataFrame(
        {
            "2026-09-30": [float("nan"), -3_000.0, 3_000.0],
            "2026-06-30": [30_000.0, -2_500.0, 3_100.0],
            "2026-03-31": [28_000.0, -2_500.0, 2_900.0],
            "2025-12-31": [26_000.0, -3_000.0, 3_000.0],
            "2025-09-30": [36_000.0, -1_000.0, 1_000.0],
        },
        index=["Operating Cash Flow", "Capital Expenditure", "Stock Based Compensation"],
    )
    ttm_partial = valuation.compute_ttm_fcf_from_cashflow(cf_partial)
    # OCF takes 4 non-NaN cols (30k+28k+26k+36k=120k); CapEx takes 4 newest cols (3k+2.5k+2.5k+3k=11k) -> 109k!
    assert ttm_partial["gaap_ttm_fcf"] == 109_000.0

    # Fallback to info["freeCashflow"] when quarterly_cashflow is empty.
    class _FakeEmptyCFTicker(_FakeValTicker):
        quarterly_cashflow = pd.DataFrame()
        quarterly_income_stmt = pd.DataFrame()

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _t: _FakeEmptyCFTicker())
    res_fb = valuation.compute_valuation("AAPL_FB_TEST", risk_free_rate_pct=4.2)
    assert res_fb["fcf_source"] == "info_fallback"
    assert res_fb["dcf"]["base_fcf"] == 99_999.0


def test_blume_beta_low_r2_guard_and_tnx_wacc(monkeypatch):
    import pandas as pd
    import data
    import valuation

    # Blume adjustment: (2/3)*raw + 1/3, clamped to [0.35, 2.50]
    assert abs(valuation.blume_adjust_beta(1.0) - 1.0) < 1e-6
    assert abs(valuation.blume_adjust_beta(1.3) - 1.2) < 1e-6
    assert valuation.blume_adjust_beta(-0.5) == 0.35
    assert valuation.blume_adjust_beta(4.0) == 2.50

    # 5Y monthly info_beta preferred over daily_beta
    b1, raw1, src1 = valuation.select_wacc_beta(1.15, daily_beta=0.60, daily_r2=0.50)
    assert src1 == "5y_monthly_info" and raw1 == 1.15 and abs(b1 - 1.10) < 1e-6

    # Low R^2 (0 < r2 < 0.20) on daily_beta when info_beta missing -> R^2-weighted shrinkage
    b2, raw2, src2 = valuation.select_wacc_beta(None, daily_beta=0.45, daily_r2=0.116)
    assert src2 == "1y_daily_r2_shrunk" and raw2 == 0.45
    assert abs(b2 - (0.116 * 0.45 + 0.884 * 1.0)) < 1e-6

    # Missing/zero R^2 with no usable daily_beta -> prior_1.0
    b_prior, raw_prior, src_prior = valuation.select_wacc_beta(None, daily_beta=None, daily_r2=None)
    assert src_prior == "prior_1.0" and b_prior == 1.0 and raw_prior == 1.0

    # High R^2 (>= 0.20) on daily_beta when info_beta missing -> 1y_daily_fallback
    b3, raw3, src3 = valuation.select_wacc_beta(None, daily_beta=1.30, daily_r2=0.45)
    assert src3 == "1y_daily_fallback" and raw3 == 1.30 and abs(b3 - 1.20) < 1e-6

    # ^TNX hard fallback to 4.25% when both ^TNX and ^IRX fail
    data._CACHE.clear()
    monkeypatch.setattr(data, "fetch_yf_ohlcv", lambda *_a, **_kw: pd.DataFrame())
    monkeypatch.setattr(data, "fetch_yf_risk_free_rate_pct", lambda: 0.0)
    rf_val, rf_src = data.fetch_yf_10y_treasury_yield_pct()
    assert rf_val == 4.25 and rf_src == "fallback_4.25"

    # Default risk-free rate uses ^TNX 10Y yield
    monkeypatch.setattr(valuation, "fetch_yf_10y_treasury_yield_pct", lambda: (4.35, "^TNX"))

    class _FakeTnxTicker:
        quarterly_cashflow = pd.DataFrame()
        info = {
            "currentPrice": 150.0,
            "marketCap": 1_000_000.0,
            "totalDebt": 0.0,
            "totalCash": 0.0,
            "sharesOutstanding": 10_000.0,
            "freeCashflow": 50_000.0,
            "beta": None,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _t: _FakeTnxTicker())
    res = valuation.compute_valuation("TNX_TEST", beta=0.45, beta_r2=0.116)
    assert res["wacc"]["risk_free_pct"] == 4.35
    assert res["wacc"]["rf_source"] == "^TNX"
    assert res["wacc"]["beta_blume"] == round(0.116 * 0.45 + 0.884 * 1.0, 2)
    assert res["wacc"]["beta_source"] == "1y_daily_r2_shrunk"


def test_uber_audit_margins_net_debt_pro_forma_peers_tg_and_options_strategy(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    # 1. GAAP TTM margins, balance-sheet vs lease-adjusted net debt, pro-forma M&A debt,
    #    terminal growth matrix, and margin-aligned peer medians.
    class _FakeUberTicker:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [12_000.0, 4_800.0, 1_200.0, 100.0],
                "2026-06-30": [11_500.0, 4_600.0, 1_100.0, 100.0],
                "2026-03-31": [11_000.0, 4_400.0, 1_000.0, 100.0],
                "2025-12-31": [10_500.0, 4_200.0, 900.0, 100.0],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Interest Expense"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [2_000.0, -100.0, 400.0],
                "2026-06-30": [1_900.0, -100.0, 400.0],
                "2026-03-31": [1_800.0, -100.0, 400.0],
                "2025-12-31": [1_700.0, -100.0, 400.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure", "Stock Based Compensation"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [10_000.0, 7_000.0]},
            index=["Total Debt", "Cash Cash Equivalents And Short Term Investments"],
        )
        info = {
            "currentPrice": 60.0,
            "marketCap": 120_000.0,
            "totalDebt": 12_000.0,  # Includes 2,000 operating lease delta vs BS 10,000
            "totalCash": 7_000.0,
            "sharesOutstanding": 2_000.0,
            "beta": 1.2,
            "revenueGrowth": 0.15,
            "grossMargins": 0.40,
            "trailingPE": 22.0,
        }

    class _FakePeerAligned:
        info = {"trailingPE": 25.0, "grossMargins": 0.35}  # 35% vs 40% -> aligned

    class _FakePeerOutlier:
        info = {"trailingPE": 40.0, "grossMargins": 0.80}  # 80% vs 40% -> outlier (>20pp)

    def _fake_ticker(sym: str):
        if sym == "UBER_TEST":
            return _FakeUberTicker()
        if sym == "LYFT_P":
            return _FakePeerAligned()
        return _FakePeerOutlier()

    monkeypatch.setattr(valuation, "get_yf_ticker", _fake_ticker)

    base_res = valuation.compute_valuation("UBER_TEST", peers=["LYFT_P", "DASH_OUTLIER"], risk_free_rate_pct=4.5)
    assert base_res["gaap_ttm_revenue"] == 45_000.0
    assert base_res["gaap_gross_margin_pct"] == 40.0
    assert base_res["balance_sheet_net_debt"] == 3_000.0
    assert base_res["info_net_debt"] == 5_000.0
    assert base_res["net_debt_lease_delta"] == 2_000.0
    assert base_res["dcf"]["dcf_zero_terminal_value"] < base_res["dcf"]["dcf_base_value"]
    assert "tg_0.0" in base_res["dcf"]["terminal_growth_matrix"]["base_wacc"]
    pm = base_res["peer_multiples"]
    assert pm["excluded_outlier_peers"] == ["DASH_OUTLIER"]
    assert pm["peer_medians"]["pe"] == 32.5
    assert pm["aligned_peer_medians"]["pe"] == 25.0

    # Pro-forma M&A debt reduces DCF equity value per share by extra_net_debt / shares = 4,000 / 2,000 = $2.00
    pf_res = valuation.compute_valuation(
        "UBER_TEST", peers=["LYFT_P", "DASH_OUTLIER"], risk_free_rate_pct=4.5, extra_net_debt=4_000.0
    )
    assert pf_res["pro_forma_extra_net_debt"] == 4_000.0
    assert pf_res["net_debt_used"] == 9_000.0
    assert abs((base_res["dcf"]["dcf_base_value"] - pf_res["dcf"]["dcf_base_value"]) - 2.0) <= 0.02

    # 2. Options suggested_strategy across regimes + wide_call_strike on inverted skew + rich_options
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.40, "bid": 4.0, "ask": 4.4, "openInterest": 500},
        {"strike": 107.0, "impliedVolatility": 0.45, "bid": 2.0, "ask": 2.2, "openInterest": 400},
        {"strike": 116.0, "impliedVolatility": 0.42, "bid": 0.8, "ask": 1.0, "openInterest": 300},
    ])
    puts = pd.DataFrame([
        {"strike": 92.5, "impliedVolatility": 0.36, "bid": 1.5, "ask": 1.7, "openInterest": 400},
        {"strike": 100.0, "impliedVolatility": 0.42, "bid": 3.8, "ask": 4.2, "openInterest": 500},
    ])
    rich_inv = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28, garch_vol_pct=25.0)
    assert rich_inv["suggested_strategy"] == "cash_secured_put_or_wide_collar"
    assert rich_inv["put_call_skew_pct"] < 0
    assert rich_inv["suggested_collar"]["wide_call_strike"] == 116.0

    cheap = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28, garch_vol_pct=60.0)
    assert cheap["suggested_strategy"] == "outright_protective_put"

    fair = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28, garch_vol_pct=41.0)
    assert fair["suggested_strategy"] == "zero_cost_collar"


def test_tsla_fixes_gaap_pe_10y_reverse_dcf_and_bundle_peers(monkeypatch):
    import pandas as pd
    import engine
    import fundamentals
    import valuation

    class _FakeTSLATicker:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [25_000.0, 4_500.0, 2_000.0, 1_500.0],
                "2026-06-30": [24_000.0, 4_200.0, 1_800.0, 1_200.0],
                "2026-03-31": [23_000.0, 4_000.0, 1_500.0, 1_100.0],
                "2025-12-31": [25_000.0, 4_300.0, 1_700.0, 1_200.0],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [4_000.0, -2_500.0],
                "2026-06-30": [3_500.0, -2_000.0],
                "2026-03-31": [3_000.0, -2_000.0],
                "2025-12-31": [4_500.0, -2_500.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [8_000.0, 30_000.0]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "currentPrice": 350.0,
            "marketCap": 1_100_000.0,  # TTM NI = 5,000 -> gaap_ttm_pe = 220.0 (vs stale info 180.0)
            "trailingPE": 180.0,
            "totalDebt": 8_000.0,
            "totalCash": 30_000.0,
            "sharesOutstanding": 3_142.85,
            "beta": 1.5,
            "revenueGrowth": 0.15,
            "grossMargins": 0.18,
        }

    class _FakePeer:
        info = {"trailingPE": 15.0, "grossMargins": 0.16}

    def _get_ticker(sym: str):
        return _FakeTSLATicker() if sym == "TSLA_TEST" else _FakePeer()

    monkeypatch.setattr(valuation, "get_yf_ticker", _get_ticker)
    monkeypatch.setattr(fundamentals, "get_yf_ticker", _get_ticker)

    val_res = valuation.compute_valuation("TSLA_TEST", peers=["GM_P"], risk_free_rate_pct=4.5)
    assert val_res["gaap_ttm_net_income"] == 5_000.0
    assert val_res["gaap_ttm_pe"] == 220.0
    assert val_res["yf_info_pe"] == 180.0
    assert val_res["peer_multiples"]["target"]["pe"] == 220.0
    # Hyper-growth implied CAGR > 80% -> 5Y returns None, 10Y fallback populates!
    assert "reverse_dcf_implied_cagr_pct" not in val_res
    assert val_res["reverse_dcf_10y_implied_cagr_pct"] is not None
    assert val_res["reverse_dcf_10y_implied_cagr_pct"] > 20.0

    # Verify full_quant_bundle passes peers into compute_valuation.
    bars, spy_bars = _make_synthetic_bars(80)
    bundle = engine.handle_full_quant_bundle({
        "action": "full_quant_bundle",
        "ticker": "TSLA_TEST",
        "bars": bars,
        "spy_bars": spy_bars,
        "peers": ["GM_P"],
        "wacc_risk_free_rate_pct": 4.5,
    })
    assert bundle["valuation"]["peer_multiples"]["aligned_peer_medians"]["pe"] == 15.0


def test_spcx_fixes_negative_pe_net_cash_ebitda_and_skew(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    # 1. Negative TTM GAAP net income -> gaap_ttm_pe=None & peer_multiples["target"]["pe"]=None (even if info.trailingPE=555.61);
    #    negative net_debt -> positive net_cash; GAAP TTM EV/EBITDA reconciliation & aligned_peers list.
    class _FakeSPCX:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [10_000.0, 4_000.0, -500.0, -200.0, 1_500.0],
                "2026-06-30": [9_500.0, 3_800.0, -400.0, -100.0, 1_400.0],
                "2026-03-31": [9_000.0, 3_600.0, -300.0, -100.0, 1_300.0],
                "2025-12-31": [11_500.0, 4_600.0, 200.0, -100.0, 1_800.0],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [1_000.0, -200.0],
                "2026-06-30": [1_000.0, -200.0],
                "2026-03-31": [1_000.0, -200.0],
                "2025-12-31": [1_000.0, -200.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [5_000_000_000.0, 55_640_000_000.0]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "currentPrice": 100.0,
            "marketCap": 200_000.0,
            "enterpriseValue": 150_000.0,
            "trailingPE": 555.61,
            "enterpriseToEbitda": 999.0,
            "totalDebt": 5_000_000_000.0,
            "totalCash": 55_640_000_000.0,
            "sharesOutstanding": 2_000.0,
            "beta": 1.1,
            "grossMargins": 0.40,
        }

    class _FakePeerA:
        info = {"trailingPE": 20.0, "enterpriseToEbitda": 12.0, "enterpriseToRevenue": 3.0, "grossMargins": 0.42}

    class _FakePeerB:
        info = {"trailingPE": 50.0, "enterpriseToEbitda": 30.0, "enterpriseToRevenue": 8.0, "grossMargins": 0.85}  # >20pp outlier

    def _get(sym: str):
        if sym == "SPCX_TEST":
            return _FakeSPCX()
        if sym == "PEER_A":
            return _FakePeerA()
        return _FakePeerB()

    monkeypatch.setattr(valuation, "get_yf_ticker", _get)
    res = valuation.compute_valuation("SPCX_TEST", peers=["PEER_A", "PEER_B"], risk_free_rate_pct=4.5)
    assert res["gaap_ttm_net_income"] == -500.0
    assert "gaap_ttm_pe" not in res
    assert res["yf_info_pe"] == 555.61
    assert "pe" not in res["peer_multiples"]["target"]
    assert res["info_net_debt"] == -50_640_000_000.0
    assert res["net_cash"] == 50_640_000_000.0
    assert res["gaap_ttm_ebitda"] == 6_000.0
    assert res["gaap_ttm_ev_ebitda"] == 25.0
    assert res["peer_multiples"]["target"]["ev_to_ebitda"] == 25.0
    assert res["peer_multiples"]["aligned_peers"] == ["PEER_A"]
    assert res["peer_multiples"]["aligned_peer_medians"]["ev_to_ebitda"] == 12.0
    assert res["peer_multiples"]["peer_medians"]["ev_to_ebitda"] == 21.0

    # 2. Put/Call skew sign convention: Put IV - Call IV
    calls_call_skew = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.8, "ask": 4.2},
        {"strike": 107.0, "impliedVolatility": 0.38, "bid": 1.2, "ask": 1.4},
    ])
    puts_call_skew = pd.DataFrame([
        {"strike": 92.5, "impliedVolatility": 0.32, "bid": 1.4, "ask": 1.6},
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.4, "ask": 3.8},
    ])
    cs = analyze_option_chain_df(calls_call_skew, puts_call_skew, spot=100.0, expiry="2026-12-18", dte=28)
    assert cs["put_call_skew_pct"] == -6.0 and cs["skew_direction"] == "call_skewed"

    puts_put_skew = pd.DataFrame([
        {"strike": 92.5, "impliedVolatility": 0.44, "bid": 1.8, "ask": 2.0},
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.4, "ask": 3.8},
    ])
    ps = analyze_option_chain_df(calls_call_skew, puts_put_skew, spot=100.0, expiry="2026-12-18", dte=28)
    assert ps["put_call_skew_pct"] == 6.0 and ps["skew_direction"] == "put_skewed"


def test_edge_guards_breakeven_pe_net_cash_proforma_ev_ebitda_and_skew_units(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    # 1. Near-zero net income (1e-7 <= 1e-6) -> gaap_ttm_pe=None, pe_status="N/A ..."
    #    Debt-heavy (net_debt > 0) -> net_cash not emitted / None
    class _FakeNearZero:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [10_000.0, 4_000.0, 1e-7, 2_000.0]},
            index=["Total Revenue", "Gross Profit", "Net Income", "EBITDA"],
        )
        quarterly_cashflow = pd.DataFrame()
        quarterly_balance_sheet = pd.DataFrame()
        info = {
            "currentPrice": 50.0,
            "marketCap": 100_000.0,
            "enterpriseValue": 120_000.0,
            "totalDebt": 25_000.0,
            "totalCash": 5_000.0,
            "sharesOutstanding": 2_000.0,
            "freeCashflow": 1_000.0,
            "grossMargins": 0.40,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _t: _FakeNearZero())
    res_nz = valuation.compute_valuation("NZ_TEST", risk_free_rate_pct=4.5)
    assert "gaap_ttm_pe" not in res_nz
    assert res_nz["pe_status"] == "N/A (negative or near-zero TTM GAAP net income)"
    assert "net_cash" not in res_nz
    assert res_nz["info_net_debt"] == 20_000.0

    # 2. Extreme P/E (>1000x) -> gaap_ttm_pe=None, pe_status="NM (>1000x)"
    #    Pro-forma EV/EBITDA uses exact same gaap_ttm_ebitda denominator
    #    aligned_peers strictly excludes target ticker even if passed in peers
    class _FakeExtremePE:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [10_000.0, 4_000.0, 50.0, 2_000.0]},  # mcap 100k / 50 = 2000x > 1000x
            index=["Total Revenue", "Gross Profit", "Net Income", "EBITDA"],
        )
        quarterly_cashflow = pd.DataFrame()
        quarterly_balance_sheet = pd.DataFrame()
        info = {
            "currentPrice": 50.0,
            "marketCap": 100_000.0,
            "enterpriseValue": 120_000.0,
            "totalDebt": 25_000.0,
            "totalCash": 5_000.0,
            "sharesOutstanding": 2_000.0,
            "freeCashflow": 1_000.0,
            "grossMargins": 0.40,
        }

    class _FakePeer:
        info = {"trailingPE": 25.0, "enterpriseToEbitda": 15.0, "grossMargins": 0.40}

    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeExtremePE() if sym == "EXT_TEST" else _FakePeer(),
    )
    res_ext = valuation.compute_valuation(
        "EXT_TEST", peers=["EXT_TEST", "PEER_1"], risk_free_rate_pct=4.5, extra_net_debt=20_000.0
    )
    assert "gaap_ttm_pe" not in res_ext
    assert res_ext["pe_status"] == "NM (>1000x)"
    assert "pe" not in res_ext["peer_multiples"]["target"]
    assert res_ext["peer_multiples"]["aligned_peers"] == ["PEER_1"]
    assert res_ext["peer_multiples"]["target_ebitda_basis"] == "gaap_4q_sum"
    assert res_ext["peer_multiples"]["peer_ebitda_basis"] == "yfinance_info_ttm"
    # Base EV/EBITDA = 120,000 / 2,000 = 60.0; Pro-forma = (120,000 + 20,000) / 2,000 = 70.0
    assert res_ext["gaap_ttm_ev_ebitda"] == 60.0
    assert res_ext["pro_forma_ev_ebitda"] == 70.0

    # 3. put_call_skew_unit
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.8, "ask": 4.2},
        {"strike": 107.0, "impliedVolatility": 0.33, "bid": 1.2, "ask": 1.4},
    ])
    puts = pd.DataFrame([
        {"strike": 92.5, "impliedVolatility": 0.30, "bid": 1.4, "ask": 1.6},
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.4, "ask": 3.8},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28)
    assert opt["put_call_skew_unit"] == "iv_percentage_points"


def test_jpm_bank_mode_pretax_margin_and_otm_skew_definition(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    class _FakeJPM:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [45_000.0, 18_000.0, 14_000.0],
                "2026-06-30": [44_000.0, 17_500.0, 13_500.0],
                "2026-03-31": [43_000.0, 17_000.0, 13_000.0],
                "2025-12-31": [42_000.0, 16_500.0, 12_500.0],
            },
            index=["Total Revenue", "Pretax Income", "Net Income"],
        )
        quarterly_cashflow = pd.DataFrame()
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [400_000.0, 320_000.0, 280_000.0, 900_000.0]},
            index=["Total Debt", "Stockholders Equity", "Tangible Book Value", "Cash And Cash Equivalents"],
        )
        info = {
            "sector": "Financial Services",
            "currentPrice": 240.0,
            "marketCap": 696_000.0,
            "enterpriseValue": 250_000.0,
            "totalDebt": 400_000.0,
            "totalCash": 900_000.0,
            "sharesOutstanding": 2_900.0,
            "beta": 1.1,
            "priceToBook": 2.18,
            "enterpriseToRevenue": 1.5,
            "enterpriseToEbitda": 8.0,
        }

    class _FakeBankPeer:
        info = {
            "trailingPE": 14.0,
            "priceToSalesTrailing12Months": 3.5,
            "priceToBook": 1.8,
        }

    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeJPM() if sym == "JPM_TEST" else _FakeBankPeer(),
    )

    res = valuation.compute_valuation("JPM_TEST", peers=["BAC_P"], risk_free_rate_pct=4.5)
    assert res["is_financial_sector"] is True
    assert "enterprise_value" not in res
    assert "net_cash" not in res
    assert "info_net_debt" not in res
    assert "gaap_ttm_ev_ebitda" not in res
    assert "ev_to_sales" not in res["peer_multiples"]["target"]
    assert "ev_to_ebitda" not in res["peer_multiples"]["target"]
    # Revenue = 174,000; Pretax = 69,000 -> 39.66%
    assert res["gaap_ttm_pretax_income"] == 69_000.0
    assert abs(res["gaap_ttm_pretax_margin"] - (69_000.0 / 174_000.0 * 100.0)) < 0.05
    # P/S = 696,000 / 174,000 = 4.00; P/B = round(696k / 320k, 2) = 2.17; P/TBV = 696,000 / 280,000 = 2.49
    assert res["price_to_sales"] == 4.0
    assert res["price_to_book"] == 2.17
    assert abs(res["price_to_tangible_book"] - 2.49) <= 0.01
    assert res["peer_multiples"]["aligned_peer_medians"]["price_to_book"] == 1.8

    # OTM skew definition + component IVs reconcile exactly
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.8, "ask": 4.2},
        {"strike": 107.0, "impliedVolatility": 0.24, "bid": 1.2, "ask": 1.4},
    ])
    puts = pd.DataFrame([
        {"strike": 92.5, "impliedVolatility": 0.34, "bid": 1.6, "ask": 1.8},
        {"strike": 100.0, "impliedVolatility": 0.27, "bid": 3.4, "ask": 3.8},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28)
    assert opt["otm_put_iv_pct"] == 34.0
    assert opt["otm_call_iv_pct"] == 24.0
    assert opt["put_call_skew_pct"] == 10.0
    assert "OTM Put IV" in opt["put_call_skew_definition"]


def test_nvo_adr_currency_normalization_and_empty_peer_fallback(monkeypatch):
    import pandas as pd
    import valuation

    # 1. Verify fetch_fx_rate static fallback when offline
    monkeypatch.setattr(valuation.yf, "Ticker", lambda _s: (_ for _ in ()).throw(RuntimeError("offline")))
    assert abs(valuation.fetch_fx_rate("DKK", "USD") - 0.145) < 1e-6
    assert valuation.fetch_fx_rate("USD", "USD") == 1.0

    # 2. Simulate NVO reporting in DKK while trading in USD (_fx_rate_override=0.145)
    #    and empty peers=[] triggering industry_fallback -> LLY, MRK, ABBV, PFE, JNJ.
    class _FakeNVO:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [75_000.0, 63_000.0, 35_000.0, 26_000.0, 38_000.0, 500.0],
                "2026-06-30": [75_000.0, 63_000.0, 35_000.0, 26_000.0, 38_000.0, 500.0],
                "2026-03-31": [75_000.0, 63_000.0, 35_000.0, 26_000.0, 38_000.0, 500.0],
                "2025-12-31": [75_000.0, 63_000.0, 35_000.0, 26_000.0, 38_000.0, 500.0],
            },
            index=[
                "Total Revenue",
                "Gross Profit",
                "Operating Income",
                "Net Income",
                "EBITDA",
                "Interest Expense",
            ],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [30_000.0, -5_000.0],
                "2026-06-30": [30_000.0, -5_000.0],
                "2026-03-31": [30_000.0, -5_000.0],
                "2025-12-31": [30_000.0, -5_000.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [100_000.0, 20_000.0]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "financialCurrency": "DKK",
            "currency": "USD",
            "_fx_rate_override": 0.145,
            "industryKey": "drug-manufacturers-general",
            "sector": "Healthcare",
            "currentPrice": 110.0,
            "marketCap": 480_000.0,  # USD
            "enterpriseValue": 560_000.0,  # Mixed-ccy Yahoo EV (should be recomputed!)
            "totalDebt": 100_000.0,  # DKK -> 14,500 USD
            "totalCash": 20_000.0,   # DKK -> 2,900 USD (net debt = 11,600 USD; EV = 491,600 USD)
            "sharesOutstanding": 4_363.64,
            "beta": 0.9,
            "revenueGrowth": 0.18,
            "grossMargins": 0.84,
        }

    class _FakePharmaPeer:
        def __init__(self, pe: float, ev_eb: float, gm: float):
            self.info = {
                "trailingPE": pe,
                "enterpriseToEbitda": ev_eb,
                "grossMargins": gm,
                "currency": "USD",
                "financialCurrency": "USD",
            }

    pharma_peers = {
        "LLY": _FakePharmaPeer(55.0, 35.0, 0.81),
        "MRK": _FakePharmaPeer(16.0, 11.0, 0.76),
        "ABBV": _FakePharmaPeer(22.0, 14.0, 0.72),
        "PFE": _FakePharmaPeer(13.0, 9.0, 0.74),
        "JNJ": _FakePharmaPeer(17.0, 12.0, 0.69),
    }

    monkeypatch.setattr(valuation.yf, "Industry", lambda _k: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeNVO() if sym == "NVO_TEST" else pharma_peers[sym],
    )

    res = valuation.compute_valuation("NVO_TEST", peers=[], risk_free_rate_pct=4.5)
    assert res["financial_currency"] == "DKK"
    assert res["trading_currency"] == "USD"
    assert res["fx_rate_applied"] == 0.145

    # DKK TTM Rev=300k, EBITDA=152k, NI=104k, FCF=100k -> USD *0.145
    assert res["gaap_ttm_revenue"] == round(300_000.0 * 0.145)
    assert res["gaap_ttm_ebitda"] == round(152_000.0 * 0.145)
    assert res["gaap_ttm_net_income"] == round(104_000.0 * 0.145)
    assert res["gaap_ttm_fcf"] == round(100_000.0 * 0.145)
    assert res["info_net_debt"] == round(80_000.0 * 0.145)
    assert res["enterprise_value"] == round(480_000.0 + 80_000.0 * 0.145)

    expected_pe = 480_000.0 / (104_000.0 * 0.145)
    expected_ev_eb = (480_000.0 + 80_000.0 * 0.145) / (152_000.0 * 0.145)
    assert abs(res["gaap_ttm_pe"] - expected_pe) < 0.05
    assert abs(res["gaap_ttm_ev_ebitda"] - expected_ev_eb) < 0.05

    # DCF intrinsic value must be in USD (~$50-$120 range), not ~7x inflated in DKK!
    assert 20.0 < res["dcf"]["dcf_base_value"] < 200.0

    # Empty peers=[] populated LLY, MRK, ABBV, PFE, JNJ via industry_fallback
    pm = res["peer_multiples"]
    assert pm["peer_source"] == "industry_fallback"
    assert pm["aligned_peers"] == ["LLY", "MRK", "ABBV", "PFE", "JNJ"]
    assert pm["aligned_peer_medians"]["pe"] == 17.0
    assert pm["aligned_peer_medians"]["ev_to_ebitda"] == 12.0


def test_googl_dedup_distortion_capex_pfcf_cap_and_wide_collar(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    # 1. GOOGL-style:
    #    - Same-issuer peers (GOOG, GOOGM) excluded by CIK / normalized name and backfilled
    #    - Non-operating earnings distortion (GAAP NI > 1.25x OpInc) -> earnings_distortion_flag=True & uses yf_info_ev_ebitda in peer_multiples["target"]
    #    - Hyper-Capex cycle (Capex > 15% rev & FCF < 50% OpInc) -> capex_cycle_flag=True & normalized_capex_dcf_base > dcf_base_value
    #    - P/FCF > 200x capped to None before peer medians
    class _FakeGOOGL:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [100_000.0, 60_000.0, 30_000.0, 50_000.0, 55_000.0, 100.0],
                "2026-06-30": [100_000.0, 60_000.0, 30_000.0, 45_000.0, 50_000.0, 100.0],
                "2026-03-31": [100_000.0, 60_000.0, 30_000.0, 40_000.0, 45_000.0, 100.0],
                "2025-12-31": [100_000.0, 60_000.0, 30_000.0, 45_000.0, 50_000.0, 100.0],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA", "Interest Expense"],
        )
        # TTM Rev = 400k, OpInc = 120k, NI = 180k (> 1.25 * 120k), EBITDA = 200k
        # TTM OCF = 140k, CapEx = 100k (25% of rev > 15%), FCF = 40k (< 0.50 * 120k)
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [35_000.0, -25_000.0],
                "2026-06-30": [35_000.0, -25_000.0],
                "2026-03-31": [35_000.0, -25_000.0],
                "2025-12-31": [35_000.0, -25_000.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [20_000.0, 100_000.0]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "shortName": "Alphabet Inc.",
            "cik": "0001652044",
            "sector": "Communication Services",
            "industry": "Internet Content & Information",
            "currentPrice": 200.0,
            "marketCap": 2_400_000.0,
            "enterpriseValue": 2_320_000.0,
            "enterpriseToEbitda": 18.5,  # Normalized vs distorted GAAP EV/EBITDA = 2320/200 = 11.6
            "totalDebt": 20_000.0,
            "totalCash": 100_000.0,
            "sharesOutstanding": 12_000.0,
            "beta": 1.05,
            "revenueGrowth": 0.12,
            "grossMargins": 0.60,
        }

    class _FakePeerObj:
        def __init__(self, info: dict):
            self.info = info

    peers_map = {
        "GOOG": _FakePeerObj({"shortName": "Alphabet Inc. Class C", "cik": "0001652044", "trailingPE": 25.0, "grossMargins": 0.60}),
        "GOOGM": _FakePeerObj({"shortName": "Alphabet Inc.", "trailingPE": 25.0, "grossMargins": 0.60}),
        "META": _FakePeerObj({"shortName": "Meta Platforms, Inc.", "trailingPE": 24.0, "marketCap": 1_500_000.0, "freeCashflow": 50_000.0, "grossMargins": 0.80}),  # P/FCF = 30.0
        "NFLX": _FakePeerObj({"shortName": "Netflix, Inc.", "trailingPE": 40.0, "marketCap": 400_000.0, "freeCashflow": 1_000.0, "grossMargins": 0.45}),  # P/FCF = 400 > 200 -> None!
        "DIS": _FakePeerObj({"shortName": "The Walt Disney Company", "trailingPE": 20.0, "marketCap": 200_000.0, "freeCashflow": 10_000.0, "grossMargins": 0.35}),  # P/FCF = 20.0
        "TMUS": _FakePeerObj({"shortName": "T-Mobile US, Inc.", "trailingPE": 22.0, "marketCap": 250_000.0, "freeCashflow": 10_000.0, "grossMargins": 0.62}),  # P/FCF = 25.0
    }

    monkeypatch.setattr(valuation.yf, "Industry", lambda _k: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeGOOGL() if sym == "GOOGL_TEST" else peers_map[sym],
    )

    res = valuation.compute_valuation("GOOGL_TEST", peers=["GOOG", "GOOGM", "META"], risk_free_rate_pct=4.5)

    # Same-issuer deduplication + backfill
    pm = res["peer_multiples"]
    peer_tickers = [p["ticker"] for p in pm["peers"]]
    assert "GOOG" not in peer_tickers
    assert "GOOGM" not in peer_tickers
    assert "META" in peer_tickers
    assert len(peer_tickers) >= 3

    # P/FCF > 200 (NFLX 400x) capped to None before medians (META 30x, DIS 20x, TMUS 25x -> median 25.0, not 150+)
    nflx_row = next((p for p in pm["peers"] if p["ticker"] == "NFLX"), None)
    if nflx_row is not None:
        assert "price_to_fcf" not in nflx_row
    assert pm["peer_medians"]["price_to_fcf"] <= 30.0

    # Earnings distortion guard
    assert res["earnings_distortion_flag"] is True
    assert res["roe_distorted"] is True
    assert pm["target"]["roe_distorted"] is True
    assert "earnings_distortion_reason" in res
    assert res["gaap_ttm_ev_ebitda"] == 11.6
    assert pm["target"]["ev_to_ebitda"] == 18.5

    # Capex-cycle normalization DCF
    assert res["capex_cycle_flag"] is True
    assert res["capex_to_revenue_pct"] == 25.0
    assert res["normalized_capex_dcf_base"] > res["dcf"]["dcf_base_value"]

    # 2. Wide collar & prefer_wide_collar when tight collar caps upside < 10%
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.8, "ask": 4.2, "openInterest": 500},
        {"strike": 106.0, "impliedVolatility": 0.31, "bid": 1.4, "ask": 1.6, "openInterest": 400},
        {"strike": 114.0, "impliedVolatility": 0.32, "bid": 0.5, "ask": 0.7, "openInterest": 300},
    ])
    puts = pd.DataFrame([
        {"strike": 90.0, "impliedVolatility": 0.33, "bid": 1.4, "ask": 1.6, "openInterest": 400},
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.5, "ask": 3.9, "openInterest": 500},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28, garch_vol_pct=30.0)
    assert opt["suggested_collar"]["upside_cap_pct"] == 6.0  # < 10%
    assert opt["prefer_wide_collar"] is True
    assert opt["suggested_wide_collar"]["wide_call_strike"] == 114.0
    assert opt["suggested_wide_collar"]["upside_cap_pct"] == 14.0
    assert opt["suggested_wide_collar"]["wide_call_bid"] == 0.5
    # Exact penny-accurate collar math
    sc = opt["suggested_collar"]
    swc = opt["suggested_wide_collar"]
    assert sc["pricing_basis"] == "mid_to_mid"
    assert round(sc["put_price_used"] - sc["call_price_used"], 2) == sc["net_cost"]
    assert swc["pricing_basis"] == "mid_to_mid"
    assert round(swc["put_price_used"] - swc["call_price_used"], 2) == swc["net_cost"]


def test_googl_r2_website_preferred_filter_two_stage_capex_liquidity_split_and_collar_math(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    class _FakeGOOGL2:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [100_000.0, 60_000.0, 30_000.0, 40_000.0, 45_000.0, 100.0],
                "2026-06-30": [100_000.0, 60_000.0, 30_000.0, 40_000.0, 45_000.0, 100.0],
                "2026-03-31": [100_000.0, 60_000.0, 30_000.0, 40_000.0, 45_000.0, 100.0],
                "2025-12-31": [100_000.0, 60_000.0, 30_000.0, 40_000.0, 45_000.0, 100.0],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA", "Interest Expense"],
        )
        # Rev=400k, OCF=140k (35% margin), CapEx=100k (25% rev), FCF=40k (< 0.50 * 120k)
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [35_000.0, -25_000.0],
                "2026-06-30": [35_000.0, -25_000.0],
                "2026-03-31": [35_000.0, -25_000.0],
                "2025-12-31": [35_000.0, -25_000.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        # Pure Cash = 30k vs Total Cash & ST Inv = 100k (70% ST investments > 50% -> warning!)
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [40_000.0, 30_000.0]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "shortName": "Alphabet Inc.",
            "website": "https://abc.xyz",
            "sector": "Communication Services",
            "industry": "Internet Content & Information",
            "currentPrice": 200.0,
            "marketCap": 2_400_000.0,
            "enterpriseValue": 2_340_000.0,
            "enterpriseToEbitda": 18.0,
            "totalDebt": 40_000.0,
            "totalCash": 100_000.0,
            "sharesOutstanding": 12_000.0,
            "beta": 1.05,
            "revenueGrowth": 0.12,
            "grossMargins": 0.60,
        }

    class _FakePeer:
        def __init__(self, info: dict):
            self.info = info

    # GOOGM has no cik and a distinct shortName, but shares website https://abc.xyz AND has "Mandatory Convertible Preferred"
    peers_map = {
        "GOOGM": _FakePeer({"shortName": "GOOGM Series A Mandatory Convertible", "website": "https://www.abc.xyz/ir", "quoteType": "EQUITY", "trailingPE": 25.0, "grossMargins": 0.60}),
        "GOOGP": _FakePeer({"shortName": "Some Preferred", "quoteType": "PREFERRED", "trailingPE": 10.0, "grossMargins": 0.60}),
        "META": _FakePeer({"shortName": "Meta Platforms, Inc.", "website": "https://meta.com", "quoteType": "EQUITY", "trailingPE": 24.0, "grossMargins": 0.82}),  # +22pp -> aligned under +-25pp!
        "MSFT": _FakePeer({"shortName": "Microsoft Corp", "website": "https://microsoft.com", "quoteType": "EQUITY", "trailingPE": 30.0, "grossMargins": 0.69}),
        "AMZN": _FakePeer({"shortName": "Amazon.com, Inc.", "website": "https://amazon.com", "quoteType": "EQUITY", "trailingPE": 32.0, "grossMargins": 0.49}),
        "NFLX": _FakePeer({"shortName": "Netflix, Inc.", "website": "https://netflix.com", "quoteType": "EQUITY", "trailingPE": 35.0, "grossMargins": 0.45}),
        "DIS": _FakePeer({"shortName": "Walt Disney", "website": "https://thewaltdisneycompany.com", "quoteType": "EQUITY", "trailingPE": 20.0, "grossMargins": 0.36}),
    }

    monkeypatch.setattr(valuation.yf, "Industry", lambda _k: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeGOOGL2() if sym == "GOOGL_R2" else peers_map[sym],
    )

    res = valuation.compute_valuation("GOOGL_R2", peers=["GOOGM", "GOOGP", "META"], risk_free_rate_pct=4.5)

    # 1. Website + preferred filter dropped GOOGM & GOOGP; META stayed in aligned_peers!
    pm = res["peer_multiples"]
    peer_syms = [p["ticker"] for p in pm["peers"]]
    assert "GOOGM" not in peer_syms
    assert "GOOGP" not in peer_syms
    assert "META" in pm["aligned_peers"]

    # 2. 2-Stage Capex-taper DCF realistic & much lower than instant Year-1 12%-Capex jump
    assert res["capex_cycle_flag"] is True
    assert res["two_stage_capex_dcf_base"] == res["normalized_capex_dcf_base"]
    assert "Y1 Capex=" in res["two_stage_capex_assumptions"]
    assert "Y3-5 smooth taper" in res["two_stage_capex_assumptions"]
    # Old Year-1 12% jump would give ~92k FCFF -> much higher than 2-stage taper; verify realistic range
    old_instant_jump_fcff = 140_000.0 - 0.12 * 400_000.0 + 400.0 * 0.79
    old_instant_ps = valuation._dcf_per_share(old_instant_jump_fcff, 12_000.0, -60_000.0, res["wacc"]["wacc_pct"], 12.0)
    assert res["dcf"]["dcf_base_value"] < res["two_stage_capex_dcf_base"] < old_instant_ps

    # 3. Cash vs. Marketable Securities split
    assert res["liquidity_composition_warning"] is True
    assert res["cash_and_equivalents"] == 30_000.0
    assert res["short_term_investments"] == 70_000.0
    assert res["st_investments_pct_of_cash"] == 70.0
    assert res["pure_cash_net_debt"] == 10_000.0

    # 4. Exact penny-accurate collar math with odd-cent mids
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.80, "ask": 4.20, "openInterest": 500},
        {"strike": 106.0, "impliedVolatility": 0.31, "bid": 2.35, "ask": 2.45, "openInterest": 400},
        {"strike": 115.0, "impliedVolatility": 0.32, "bid": 1.55, "ask": 1.65, "openInterest": 300},
    ])
    puts = pd.DataFrame([
        {"strike": 90.0, "impliedVolatility": 0.33, "bid": 5.95, "ask": 6.11, "openInterest": 400},  # mid = 6.03
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.50, "ask": 3.90, "openInterest": 500},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28, garch_vol_pct=30.0)
    sc = opt["suggested_collar"]
    swc = opt["suggested_wide_collar"]
    assert sc["put_price_used"] == 6.03 and sc["call_price_used"] == 2.40 and sc["net_cost"] == 3.63
    assert sc["natural_net_cost"] == round(6.11 - 2.35, 2)
    assert swc["put_price_used"] == 6.03 and swc["call_price_used"] == 1.60 and swc["net_cost"] == 4.43
    assert swc["natural_net_cost"] == round(6.11 - 1.55, 2)


def test_googl_r3_active_dilution_coupled_two_stage_dcf_and_peer_forward_pe(monkeypatch):
    import pandas as pd
    import valuation

    # Mega-cap GOOGL-like: TTM Rev = $400B (>= $100B), OCF = $160B (40% margin),
    # CapEx = $140B (35% of rev), FCF = $20B (< 50% OpInc $120B)
    # Revenue growth = 24% -> g1 capped at 16.0%, taper_ratio = 18% / 35% = 0.5143 -> g2 = 16% * 0.5143 = 8.2%
    # Active equity issuance = $62B, repurchase = $10B -> net_equity_issuance = $52B (> 1% of $2.4T mcap -> flag=True)
    class _FakeMegaGOOGL:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [100e9, 60e9, 30e9, 25e9, 40e9, 0.2e9],
                "2026-06-30": [100e9, 60e9, 30e9, 25e9, 40e9, 0.2e9],
                "2026-03-31": [100e9, 60e9, 30e9, 25e9, 40e9, 0.2e9],
                "2025-12-31": [100e9, 60e9, 30e9, 25e9, 40e9, 0.2e9],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA", "Interest Expense"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [40e9, -35e9, 15.5e9, -2.5e9, 5e9],
                "2026-06-30": [40e9, -35e9, 15.5e9, -2.5e9, 5e9],
                "2026-03-31": [40e9, -35e9, 15.5e9, -2.5e9, 5e9],
                "2025-12-31": [40e9, -35e9, 15.5e9, -2.5e9, 5e9],
            },
            index=[
                "Operating Cash Flow",
                "Capital Expenditure",
                "Issuance Of Capital Stock",
                "Repurchase Of Capital Stock",
                "Issuance Of Debt",
            ],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [40e9, 100e9]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "shortName": "Alphabet Inc.",
            "website": "https://abc.xyz",
            "sector": "Communication Services",
            "industry": "Internet Content & Information",
            "currentPrice": 200.0,
            "marketCap": 2400e9,
            "enterpriseValue": 2340e9,
            "totalDebt": 40e9,
            "totalCash": 100e9,
            "sharesOutstanding": 12e9,
            "beta": 1.05,
            "revenueGrowth": 0.24,
            "grossMargins": 0.60,
        }

    class _FakePeer:
        def __init__(self, pe: float, fwd_pe: float, gm: float):
            self.info = {
                "quoteType": "EQUITY",
                "trailingPE": pe,
                "forwardPE": fwd_pe,
                "grossMargins": gm,
            }

    peers_map = {
        "META": _FakePeer(24.0, 21.0, 0.80),
        "MSFT": _FakePeer(32.0, 27.0, 0.69),
        "AMZN": _FakePeer(35.0, 29.0, 0.49),
    }

    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeMegaGOOGL() if sym == "GOOGL_R3" else peers_map[sym],
    )

    res = valuation.compute_valuation("GOOGL_R3", peers=["META", "MSFT", "AMZN"], risk_free_rate_pct=4.5)

    # 1. Active equity & preferred issuance tracking
    assert res["ttm_stock_issuance"] == 62e9
    assert res["ttm_stock_repurchase"] == 10e9
    assert res["net_equity_issuance"] == 52e9
    assert res["ttm_debt_issuance"] == 20e9
    assert res["active_equity_dilution_flag"] is True

    # 2. Coupled growth-Capex deceleration in 2-stage DCF
    assert "g1=16.0%" in res["two_stage_capex_assumptions"]
    assert "g2=9.1%" in res["two_stage_capex_assumptions"]
    assert res["two_stage_capex_dcf_base"] > res["dcf"]["dcf_base_value"]

    # 3. forward_pe on peer rows & medians
    pm = res["peer_multiples"]
    assert [p["forward_pe"] for p in pm["peers"]] == [21.0, 27.0, 29.0]
    assert pm["peer_medians"]["forward_pe"] == 27.0
    assert pm["aligned_peer_medians"]["forward_pe"] == 27.0


def test_googl_r4_common_plus_preferred_issuance_capex_floor_two_sided_non_op_and_wide_collar_mid(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    # 1. Common Stock Issuance + Preferred Stock Issuance across 3 quarters vs Issuance Of Capital Stock in only 1 quarter,
    #    plus accelerating Capex (last_q_capex=50B, prev=40B -> +25% QoQ) and two-sided non-op swings (Q3 -8B, Q2 +30B).
    class _FakeGOOGLR4:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [100e9, 30e9, 22e9, 18e9],   # gap = -8B (-26.7% of OpInc)
                "2026-06-30": [100e9, 30e9, 60e9, 50e9],   # gap = +30B (+100% of OpInc)
                "2026-03-31": [100e9, 30e9, 31e9, 25e9],   # gap = +1B (< 15%, omitted)
                "2025-12-31": [100e9, 30e9, 30e9, 24e9],   # gap = 0
            },
            index=["Total Revenue", "Operating Income", "Pretax Income", "Net Income"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [45e9, -50e9, 12.37e9, 12.37e9, 0.0, -2e9],
                "2026-06-30": [42e9, -40e9, float("nan"), 15.0e9, 19.1e9, -2e9],
                "2026-03-31": [40e9, -35e9, float("nan"), 15.53e9, 0.0, -2e9],
                "2025-12-31": [38e9, -30e9, float("nan"), 0.0, 0.0, -2e9],
            },
            index=[
                "Operating Cash Flow",
                "Capital Expenditure",
                "Issuance Of Capital Stock",
                "Common Stock Issuance",
                "Preferred Stock Issuance",
                "Repurchase Of Capital Stock",
            ],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [40e9, 100e9]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "shortName": "Alphabet Inc.",
            "sector": "Communication Services",
            "currentPrice": 200.0,
            "marketCap": 2400e9,
            "totalDebt": 40e9,
            "totalCash": 100e9,
            "sharesOutstanding": 12e9,
            "beta": 1.05,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _s: _FakeGOOGLR4())
    res = valuation.compute_valuation("GOOGL_R4", peers=[], risk_free_rate_pct=4.5)

    # Common (42.90B) + Preferred (19.10B) = 62.00B > 12.37B 1-quarter Issuance Of Capital Stock
    assert res["ttm_common_issuance"] == 42.9e9
    assert res["ttm_preferred_issuance"] == 19.1e9
    assert res["ttm_stock_issuance"] == 62.0e9
    assert res["net_equity_issuance"] == 54.0e9
    assert res["active_equity_dilution_flag"] is True

    # Capex run-rate floor
    assert res["last_q_capex"] == 50e9
    assert res["qoq_capex_growth_pct"] == 25.0

    # Two-sided quarterly non-op swings (Q3 negative + Q2 positive)
    gaps = res["quarterly_non_op_gaps"]
    assert len(gaps) == 2
    assert gaps[0]["period"] == "2026-09-30" and gaps[0]["non_op_gap"] == -8e9
    assert gaps[1]["period"] == "2026-06-30" and gaps[1]["non_op_gap"] == 30e9

    # 2. Wide collar strictly uses call_mid (NOT call_bid) for call_price_used and mid_to_mid net_cost
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.80, "ask": 4.20, "openInterest": 500},
        {"strike": 106.0, "impliedVolatility": 0.31, "bid": 2.30, "ask": 2.50, "openInterest": 400},  # mid = 2.40
        {"strike": 115.0, "impliedVolatility": 0.32, "bid": 1.50, "ask": 1.70, "openInterest": 300},  # mid = 1.60 != bid 1.50
    ])
    puts = pd.DataFrame([
        {"strike": 90.0, "impliedVolatility": 0.33, "bid": 5.95, "ask": 6.11, "openInterest": 400},  # mid = 6.03
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.50, "ask": 3.90, "openInterest": 500},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-18", dte=28, garch_vol_pct=30.0)
    swc = opt["suggested_wide_collar"]
    assert swc["put_mid"] == 6.03
    assert swc["call_mid"] == 1.60
    assert swc["call_bid"] == 1.50
    assert swc["call_price_used"] == 1.60
    assert swc["pricing_basis"] == "mid_to_mid"
    assert swc["net_cost"] == round(6.03 - 1.60, 2)
    assert swc["natural_net_cost"] == round(6.11 - 1.50, 2)


def test_googl_r5_bs_preferred_apic_audit_and_zero_buyback_quarters(monkeypatch):
    import pandas as pd
    import valuation

    # Cashflow has 0 preferred issuance and only 1 quarter of common stock issuance (12.37B),
    # but balance sheet carries Preferred Stock delta of 18.02B and Common+APIC delta of 45.0B.
    # Repurchase Of Capital Stock is 0 in Q1, Q2, Q3, and only positive in Q4 (2025-12-31).
    class _FakeGOOGLR5:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [100e9, 30e9, 30e9, 25e9]},
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [40e9, -35e9, 12.37e9, 0.0, 0.0],
                "2026-06-30": [40e9, -35e9, float("nan"), 0.0, 0.0],
                "2026-03-31": [40e9, -35e9, float("nan"), 0.0, 0.0],
                "2025-12-31": [40e9, -35e9, float("nan"), 0.0, -10e9],
            },
            index=[
                "Operating Cash Flow",
                "Capital Expenditure",
                "Common Stock Issuance",
                "Preferred Stock Issuance",
                "Repurchase Of Capital Stock",
            ],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {
                "2026-09-30": [40e9, 100e9, 18.02e9, 120e9],
                "2026-06-30": [40e9, 100e9, 10.00e9, 100e9],
                "2026-03-31": [40e9, 100e9, 0.0, 85e9],
                "2025-12-31": [40e9, 100e9, 0.0, 75e9],
            },
            index=["Total Debt", "Cash And Cash Equivalents", "Preferred Stock", "Additional Paid In Capital"],
        )
        info = {
            "shortName": "Alphabet Inc.",
            "sector": "Communication Services",
            "currentPrice": 200.0,
            "marketCap": 2400e9,
            "totalDebt": 40e9,
            "totalCash": 100e9,
            "sharesOutstanding": 12e9,
            "beta": 1.05,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _s: _FakeGOOGLR5())
    res = valuation.compute_valuation("GOOGL_R5", peers=[], risk_free_rate_pct=4.5)

    # 1. Preferred issuance populated from balance sheet delta (18.02B - 0.0 = 18.02B)
    assert res["preferred_issuance_source"] == "balance_sheet_4q_delta"
    assert res["preferred_stock_bs"] == 18.02e9
    assert res["preferred_stock_bs_4q_delta"] == 18.02e9
    assert res["ttm_preferred_issuance"] == 18.02e9
    # ttm_stock_issuance = common (12.37B) + preferred (18.02B) = 30.39B
    assert res["ttm_stock_issuance"] == round(12.37e9 + 18.02e9, 2)
    assert res["equity_issuance_audit_warning"] is True

    # APIC 4Q delta = 120B - 75B = 45B
    assert res["common_apic_4q_delta"] == 45.0e9

    # 2. Multi-quarter buyback streak verification: Q1, Q2, Q3 had zero buybacks
    assert res["zero_buyback_quarters"] == ["2026-09-30", "2026-06-30", "2026-03-31"]


def test_googl_r6_gross_apic_delta_and_common_issuance_truncation(monkeypatch):
    import pandas as pd
    import valuation

    # Cashflow has 1 quarter of common stock issuance (12.37B), 0 in others (nonzero_qs = 1).
    # Balance sheet has Common + APIC jumping from 100B to 153.94B (+53.94B gross).
    # SBC is 10B -> ex_sbc APIC delta is 43.94B.
    # Because common_issuance_nonzero_qs <= 1 and 43.94B > 12.37B, common_issuance_truncated must be True.
    class _FakeGOOGLR6:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [100e9, 30e9, 30e9, 25e9]},
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [40e9, -35e9, 2.5e9, 12.37e9, 0.0, -5e9],
                "2026-06-30": [40e9, -35e9, 2.5e9, 0.0, 0.0, -5e9],
                "2026-03-31": [40e9, -35e9, 2.5e9, 0.0, 0.0, -5e9],
                "2025-12-31": [40e9, -35e9, 2.5e9, 0.0, 0.0, -5e9],
            },
            index=[
                "Operating Cash Flow",
                "Capital Expenditure",
                "Stock Based Compensation",
                "Common Stock Issuance",
                "Preferred Stock Issuance",
                "Repurchase Of Capital Stock",
            ],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {
                "2026-09-30": [40e9, 100e9, 0.0, 153.94e9],
                "2026-06-30": [40e9, 100e9, 0.0, 130.00e9],
                "2026-03-31": [40e9, 100e9, 0.0, 115.00e9],
                "2025-12-31": [40e9, 100e9, 0.0, 100.00e9],
            },
            index=["Total Debt", "Cash And Cash Equivalents", "Preferred Stock", "Additional Paid In Capital"],
        )
        info = {
            "shortName": "Alphabet Inc.",
            "sector": "Communication Services",
            "currentPrice": 200.0,
            "marketCap": 2400e9,
            "totalDebt": 40e9,
            "totalCash": 100e9,
            "sharesOutstanding": 12e9,
            "beta": 1.05,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _s: _FakeGOOGLR6())
    res = valuation.compute_valuation("GOOGL_R6", peers=[], risk_free_rate_pct=4.5)

    assert res["gross_common_apic_4q_delta"] == 53.94e9
    # TTM SBC = 4 * 2.5B = 10B -> ex_sbc delta = 53.94B - 10B = 43.94B
    assert res["common_apic_4q_delta_ex_sbc"] == 43.94e9
    assert res["common_apic_4q_delta"] == 43.94e9
    assert res["common_issuance_nonzero_qs"] == 1
    assert res["common_issuance_truncated"] is True
    assert res["equity_issuance_audit_warning"] is True
    assert res["issuance_feed_incomplete"] is True
    assert "common_issuance_audit_note" in res
    assert "1Q common=" in res["common_issuance_audit_note"]
    assert "+$53.94B gross" in res["common_issuance_audit_note"]
    assert "NET of RSU tax withholdings" in res["common_issuance_audit_note"]


def test_fetch_yf_ohlcv_pads_lookback_by_20_days(monkeypatch):
    from datetime import date
    import pandas as pd
    import data

    data._CACHE.clear()
    captured: dict[str, str] = {}

    class _FakeOHLCVTicker:
        def history(self, start: str, end: str, interval: str = "1d", auto_adjust: bool = True):
            captured["start"] = start
            captured["end"] = end
            return pd.DataFrame({
                "Date": pd.to_datetime(["2026-11-20", "2026-11-23"]),
                "Open": [100.0, 101.0],
                "High": [102.0, 103.0],
                "Low": [99.0, 100.0],
                "Close": [101.0, 102.0],
                "Volume": [1000.0, 1100.0],
            })

    monkeypatch.setattr(data, "get_yf_ticker", lambda _s: _FakeOHLCVTicker())
    df = data.fetch_yf_ohlcv("PAD_TEST", 365)
    assert len(df) == 2
    delta_days = (date.fromisoformat(captured["end"]) - date.fromisoformat(captured["start"])).days
    assert delta_days >= 385


def test_iter3_issuance_feed_incomplete_and_run_rate_forward_capex_dcf(monkeypatch):
    import pandas as pd
    import engine
    import valuation

    # TTM Rev = $400B, TTM OCF = $180B (45% margin), TTM CapEx = $135B (33.75% rev),
    # but Q3 CapEx accelerated to $50B (annualized $200B = 50% of TTM rev -> capped 45% / (1+0.16) = 38.8% Y1!).
    class _FakeIter3:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [100e9, 60e9, 35e9, 30e9, 45e9, 0.2e9],
                "2026-06-30": [100e9, 60e9, 35e9, 30e9, 45e9, 0.2e9],
                "2026-03-31": [100e9, 60e9, 35e9, 30e9, 45e9, 0.2e9],
                "2025-12-31": [100e9, 60e9, 35e9, 30e9, 45e9, 0.2e9],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA", "Interest Expense"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [45e9, -50e9, 12.37e9, 0.0],
                "2026-06-30": [45e9, -35e9, 0.0, 0.0],
                "2026-03-31": [45e9, -25e9, 0.0, 0.0],
                "2025-12-31": [45e9, -25e9, 0.0, 0.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure", "Common Stock Issuance", "Repurchase Of Capital Stock"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {
                "2026-09-30": [40e9, 100e9, 150e9],
                "2025-12-31": [40e9, 100e9, 100e9],
            },
            index=["Total Debt", "Cash And Cash Equivalents", "Additional Paid In Capital"],
        )
        info = {
            "shortName": "Alphabet Inc.",
            "sector": "Communication Services",
            "currentPrice": 200.0,
            "marketCap": 2400e9,
            "totalDebt": 40e9,
            "totalCash": 100e9,
            "sharesOutstanding": 12e9,
            "beta": 1.05,
            "revenueGrowth": 0.16,
            "grossMargins": 0.60,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _s: _FakeIter3())

    # 1. Default uses annualized last_q_capex run-rate (~38.8% Y1, ~35.7% Y2, NOT 26%!)
    res_rr = valuation.compute_valuation("ITER3_TEST", peers=[], risk_free_rate_pct=4.5)
    assert res_rr["issuance_feed_incomplete"] is True
    assert "NET of RSU tax withholdings" in res_rr["common_issuance_audit_note"]
    assert "Y1 Capex=38.8% rev" in res_rr["two_stage_capex_assumptions"]
    assert "Y2=35.7% rev" in res_rr["two_stage_capex_assumptions"]

    # 2. Explicit forward_capex_pct=0.40 override via engine.handle_request
    res_ovr = engine.handle_request({
        "action": "valuation",
        "ticker": "ITER3_TEST",
        "peers": [],
        "risk_free_rate_pct": 4.5,
        "forward_capex_pct": 0.40,
    })
    assert "Y1 Capex=40.0% rev" in res_ovr["two_stage_capex_assumptions"]
    assert "Y2=36.8% rev" in res_ovr["two_stage_capex_assumptions"]
    assert res_ovr["two_stage_capex_dcf_base"] < res_rr["two_stage_capex_dcf_base"]


def test_iter4_bs_iv_solver_overrides_corrupted_after_hours_yahoo_iv():
    import pandas as pd
    from options import analyze_option_chain_df

    # Simulate after-hours Yahoo Finance option chain with corrupted impliedVolatility (0.0039 / 0.0625)
    # alongside real mid prices at spot=282.10, 30 DTE (straddle = 12.10 + 12.13 = 24.23 -> +-8.59% -> ~38% BS IV!).
    calls = pd.DataFrame([
        {"strike": 282.5, "impliedVolatility": 0.0039, "bid": 11.90, "ask": 12.30, "openInterest": 1000},
        {"strike": 302.5, "impliedVolatility": 0.0625, "bid": 4.20, "ask": 4.40, "openInterest": 800},
        {"strike": 320.0, "impliedVolatility": 0.0625, "bid": 1.40, "ask": 1.56, "openInterest": 600},
    ])
    puts = pd.DataFrame([
        {"strike": 255.0, "impliedVolatility": 0.0625, "bid": 3.25, "ask": 3.45, "openInterest": 900},
        {"strike": 260.0, "impliedVolatility": 0.0625, "bid": 4.70, "ask": 4.90, "openInterest": 900},
        {"strike": 282.5, "impliedVolatility": 0.0039, "bid": 11.93, "ask": 12.33, "openInterest": 1200},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=282.10, expiry="2026-12-24", dte=30, garch_vol_pct=34.0)
    assert opt["available"] is True
    assert 35.0 <= opt["atm_iv_pct"] <= 42.0
    assert opt["iv_to_garch_ratio"] > 1.0
    assert opt["iv_regime"] != "cheap_options"
    # OTM Put IV (K=260, mid=4.80) > OTM Call IV (K=302.5, mid=4.30) -> positive put skew (NOT 0.00 pp!)
    assert opt["otm_put_iv_pct"] > 35.0
    assert opt["otm_call_iv_pct"] > 30.0
    assert opt["put_call_skew_pct"] > 0.5
    assert opt["skew_direction"] == "put_skewed"


def test_iter7_get_ticker_info_retries_degraded_and_never_caches_empty(monkeypatch):
    import data

    data._CACHE.clear()
    calls = {"count": 0}
    sleeps: list[float] = []

    class _FlakyTicker:
        def __init__(self, _sym: str):
            calls["count"] += 1
            if calls["count"] == 1:
                self.info = {}  # degraded/empty on 1st attempt
            elif calls["count"] == 2:
                self.info = {"regularMarketPrice": 280.0, "marketCap": 3.4e12}  # valid on 2nd

    monkeypatch.setattr(data.yf, "Ticker", _FlakyTicker)
    monkeypatch.setattr(data.time, "sleep", lambda d: sleeps.append(d))

    info1 = data.get_ticker_info("RETRY_TEST")
    assert calls["count"] == 2
    assert sleeps == [0.5]
    assert info1["marketCap"] == 3.4e12

    # Subsequent call hits cache without invoking yf.Ticker again
    info2 = data.get_ticker_info("RETRY_TEST")
    assert calls["count"] == 2
    assert info2["regularMarketPrice"] == 280.0

    # If all 3 attempts fail/return degraded, empty dict is NOT cached
    data._CACHE.clear()
    fail_calls = {"count": 0}

    class _AlwaysEmptyTicker:
        def __init__(self, _sym: str):
            fail_calls["count"] += 1
            self.info = {"shortName": "Degraded No Price"}  # lacks marketCap & price

    monkeypatch.setattr(data.yf, "Ticker", _AlwaysEmptyTicker)
    res_empty = data.get_ticker_info("FAIL_TEST")
    assert fail_calls["count"] == 3
    assert res_empty == {"shortName": "Degraded No Price"}
    assert ("yf_info", "FAIL_TEST") not in data._CACHE


def test_asml_pb_prioritizes_fx_normalized_equity_over_yahoo_pb(monkeypatch):
    import pandas as pd
    import valuation

    class _FakeASML:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [10e9, 5e9, 4e9, 3.5e9, 4.5e9]},
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA"],
        )
        quarterly_cashflow = pd.DataFrame(
            {"2026-09-30": [5e9, -0.5e9]},
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        # Equity in EUR = 20.9758e9 * 1.0965 = 23.0e9 USD -> P/B = 515e9 / 23.0e9 = 22.39x
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [4e9, 14e9, 20.9758321933e9]},
            index=["Total Debt", "Cash And Cash Equivalents", "Stockholders Equity"],
        )
        info = {
            "financialCurrency": "EUR",
            "currency": "USD",
            "_fx_rate_override": 1.0965,
            "currentPrice": 1336.06,
            "marketCap": 515e9,
            "priceToBook": 1147.21,  # Corrupted 50x Yahoo P/B
            "totalDebt": 4e9,
            "totalCash": 14e9,
            "sharesOutstanding": 385e6,
            "beta": 1.2,
        }

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda _s: _FakeASML())
    res = valuation.compute_valuation("ASML_TEST", peers=[], risk_free_rate_pct=4.5)
    assert abs(res["price_to_book"] - 22.39) < 0.05
    assert abs(res["peer_multiples"]["target"]["price_to_book"] - 22.39) < 0.05


def test_cost_10y_fade_dcf_extra_net_debt_and_pure_play_anchor_peers(monkeypatch):
    import pandas as pd
    import valuation

    class _FakeCOST:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [70e9, 9e9, 2.5e9, 2.0e9, 3.0e9, 0.05e9],
                "2026-06-30": [70e9, 9e9, 2.5e9, 2.0e9, 3.0e9, 0.05e9],
                "2026-03-31": [70e9, 9e9, 2.5e9, 2.0e9, 3.0e9, 0.05e9],
                "2025-12-31": [70e9, 9e9, 2.5e9, 2.0e9, 3.0e9, 0.05e9],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA", "Interest Expense"],
        )
        # Capex = 4B (1.4% rev -> capex_cycle_flag=False), FCF = 8B
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [3e9, -1e9],
                "2026-06-30": [3e9, -1e9],
                "2026-03-31": [3e9, -1e9],
                "2025-12-31": [3e9, -1e9],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [8e9, 18e9]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "shortName": "Costco Wholesale Corporation",
            "sector": "Consumer Defensive",
            "industryKey": "discount-stores",
            "currentPrice": 900.0,
            "marketCap": 400e9,
            "totalDebt": 8e9,
            "totalCash": 18e9,
            "sharesOutstanding": 444e6,
            "beta": 0.85,
            "revenueGrowth": 0.10,
            "returnOnEquity": 0.284,  # 28.4% >= 20%
            "grossMargins": 0.128,
        }

    class _FakePeer:
        def __init__(self, name: str, gm: float):
            self.info = {"shortName": name, "quoteType": "EQUITY", "trailingPE": 25.0, "grossMargins": gm}

    peers_map = {
        "BJ": _FakePeer("BJ's Wholesale Club", 0.18),
        "WMT": _FakePeer("Walmart Inc.", 0.24),
        "TGT": _FakePeer("Target Corp.", 0.28),
        "KR": _FakePeer("The Kroger Co.", 0.22),
        "DG": _FakePeer("Dollar General Corp.", 0.30),
        "CASY": _FakePeer("Casey's General Stores", 0.24),
    }

    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeCOST() if sym == "COST" else peers_map[sym],
    )

    # 1. Base run: high-ROIC compounder emits dcf_10y_fade_base > dcf_base, and COST prioritizes BJ ahead of CASY
    res = valuation.compute_valuation("COST", peers=["WMT", "TGT", "KR", "DG", "CASY"], risk_free_rate_pct=4.5)
    assert res["dcf_10y_fade_base"] > res["dcf"]["dcf_base_value"]
    assert "ROE=28.4%" in res["dcf_10y_fade_assumptions"]

    peer_tickers = [p["ticker"] for p in res["peer_multiples"]["peers"]]
    assert peer_tickers[0] == "BJ"
    assert "CASY" not in peer_tickers  # capped at 5 -> BJ, WMT, TGT, KR, DG take priority

    # 2. Pro-forma special dividend ($30/sh * 444M = $13.32B extra_net_debt) lowers dcf_10y_fade_base by ~$30/sh
    res_div = valuation.compute_valuation(
        "COST", peers=["WMT", "TGT", "KR", "CASY"], risk_free_rate_pct=4.5, extra_net_debt=30.0 * 444e6
    )
    assert abs((res["dcf_10y_fade_base"] - res_div["dcf_10y_fade_base"]) - 30.0) <= 0.10


def test_nvda_and_critic_guards_options_quote_sanity_ev_sales_eps_anomaly_and_semi_peers(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    # 1. Crossed/inverted options quote (bid=5.90 > ask=5.80 -> mid=5.85) repaired so bid <= mid <= ask and natural >= mid
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.40, "bid": 3.90, "ask": 4.10, "openInterest": 500},
        {"strike": 112.0, "impliedVolatility": 0.42, "bid": 2.10, "ask": 1.90, "openInterest": 400},  # crossed call: mid=2.00
    ])
    puts = pd.DataFrame([
        {"strike": 90.0, "impliedVolatility": 0.44, "bid": 5.90, "ask": 5.80, "openInterest": 400},  # crossed put: mid=5.85
        {"strike": 100.0, "impliedVolatility": 0.40, "bid": 3.80, "ask": 4.00, "openInterest": 500},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=100.0, expiry="2026-12-24", dte=30, garch_vol_pct=35.0)
    sc = opt["suggested_collar"]
    assert sc["put_price_used"] == 5.85
    assert sc["put_ask"] >= sc["put_price_used"]
    assert sc["call_bid"] <= sc["call_price_used"]
    assert sc["natural_net_cost"] >= sc["net_cost"]

    # 2. NVDA-like:
    #    - Audited TTM EV/Sales (ev / gaap_ttm_revenue) ahead of stale >10%-divergent info["enterpriseToRevenue"]
    #    - Corrupted Q3 Diluted EPS ($2.70 vs implied $1.31 = 32B / 24.4B) triggers eps_feed_anomaly_flag & reconciled_ttm_eps
    #    - Semi peers AVGO, AMD, TSM prioritized ahead of software/ad peers (GOOGL, MSFT, META)
    class _FakeNVDA:
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-10-31": [68e9, 48e9, 40e9, 32e9, 42e9, 0.05e9, 2.70, 24.4e9],  # Corrupted EPS $2.70 vs $1.31!
                "2026-07-31": [60e9, 42e9, 35e9, 28e9, 37e9, 0.05e9, 1.15, 24.4e9],
                "2026-04-30": [55e9, 38e9, 32e9, 25e9, 34e9, 0.05e9, 1.02, 24.4e9],
                "2026-01-31": [50e9, 35e9, 29e9, 23e9, 31e9, 0.05e9, 0.94, 24.4e9],
            },
            index=[
                "Total Revenue",
                "Gross Profit",
                "Operating Income",
                "Net Income",
                "EBITDA",
                "Interest Expense",
                "Diluted EPS",
                "Diluted Average Shares",
            ],
        )
        # TTM Rev = 233B, TTM NI = 108B -> reconciled TTM EPS = 108B / 24.4B = 4.43
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-10-31": [35e9, -1e9],
                "2026-07-31": [30e9, -1e9],
                "2026-04-30": [28e9, -1e9],
                "2026-01-31": [25e9, -1e9],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-10-31": [10e9, 50e9]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "shortName": "NVIDIA Corporation",
            "sector": "Technology",
            "industryKey": "semiconductors",
            "currentPrice": 180.0,
            "marketCap": 4392e9,       # 4392B / 108B = 40.67x GAAP P/E; 180 / 4.43 = 40.63x!
            "enterpriseValue": 4352e9, # 4352B / 233B = 18.68x EV/Sales
            "enterpriseToRevenue": 24.50,  # Stale >10% divergent info EV/Sales!
            "totalDebt": 10e9,
            "totalCash": 50e9,
            "sharesOutstanding": 24.4e9,
            "beta": 1.6,
            "revenueGrowth": 0.25,
            "grossMargins": 0.70,
        }

    class _FakePeer:
        def __init__(self, name: str, gm: float):
            self.info = {"shortName": name, "quoteType": "EQUITY", "trailingPE": 30.0, "grossMargins": gm}

    peers_map = {
        "AVGO": _FakePeer("Broadcom Inc.", 0.65),
        "AMD": _FakePeer("Advanced Micro Devices", 0.52),
        "TSM": _FakePeer("Taiwan Semiconductor", 0.56),
        "QCOM": _FakePeer("Qualcomm Inc.", 0.56),
        "GOOGL": _FakePeer("Alphabet Inc.", 0.58),
        "MSFT": _FakePeer("Microsoft Corp.", 0.69),
        "META": _FakePeer("Meta Platforms", 0.80),
    }

    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeNVDA() if sym == "NVDA" else peers_map[sym],
    )

    res = valuation.compute_valuation("NVDA", peers=["GOOGL", "MSFT", "META"], risk_free_rate_pct=4.5)

    # Single-window audited ev_to_sales ahead of stale info["enterpriseToRevenue"]
    assert abs(res["peer_multiples"]["target"]["ev_to_sales"] - 18.68) <= 0.02
    assert res["yf_info_ev_sales"] == 24.50

    # Corrupted Q3 EPS ($2.70 vs $1.31) flagged & reconciled
    assert res["eps_feed_anomaly_flag"] is True
    assert "2026-10-31" in res["eps_feed_anomaly_note"]
    assert "$2.70" in res["eps_feed_anomaly_note"]
    assert "$1.31" in res["eps_feed_anomaly_note"]
    assert abs(res["reconciled_ttm_eps"] - 4.43) <= 0.01

    # Semi peers AVGO, AMD, TSM included
    peer_syms = [p["ticker"] for p in res["peer_multiples"]["peers"]]
    assert "AVGO" in peer_syms
    assert "AMD" in peer_syms
    assert "TSM" in peer_syms


def test_aapl_fcf_conversion_collar_offset_suppression_and_peer_distortion(monkeypatch):
    import pandas as pd
    import valuation
    from options import analyze_option_chain_df

    # 1. Deterministic FCF conversion ratios (GAAP 102.9% vs SBC-adj 86.6%) & peer_earnings_distorted
    class _FakeAAPL:
        quarterly_income_stmt = pd.DataFrame(
            {"2026-09-30": [400e9, 180e9, 140e9, 132.18e9]},
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income"],
        )
        # GAAP FCF = 136.06B (102.9% NI), SBC = 21.60B -> SBC-adj = 114.46B (86.6% NI)
        quarterly_cashflow = pd.DataFrame(
            {"2026-09-30": [146.06e9, -10.0e9, 21.60e9]},
            index=["Operating Cash Flow", "Capital Expenditure", "Stock Based Compensation"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {"2026-09-30": [100e9, 150e9]},
            index=["Total Debt", "Cash And Cash Equivalents"],
        )
        info = {
            "shortName": "Apple Inc.",
            "sector": "Technology",
            "currentPrice": 250.0,
            "marketCap": 3800e9,
            "totalDebt": 100e9,
            "totalCash": 150e9,
            "sharesOutstanding": 15.2e9,
            "beta": 1.1,
            "grossMargins": 0.45,
        }

    class _FakeDistortedPeer:
        info = {
            "shortName": "Alphabet Inc.",
            "quoteType": "EQUITY",
            "trailingPE": 14.57,
            "forwardPE": 18.24,
            "returnOnEquity": 0.4429,
            "grossMargins": 0.58,
        }

    monkeypatch.setattr(
        valuation,
        "get_yf_ticker",
        lambda sym: _FakeAAPL() if sym == "AAPL_TEST" else _FakeDistortedPeer(),
    )
    res = valuation.compute_valuation("AAPL_TEST", peers=["GOOGL"], risk_free_rate_pct=4.5)
    assert res["gaap_fcf_to_ni_pct"] == 102.9
    assert res["sbc_adj_fcf_to_ni_pct"] == 86.6
    assert res["peer_multiples"]["peers"][0]["peer_earnings_distorted"] is True

    # 2. $0.10 call vs $1.89 put (<25% offset) suppresses suggested_wide_collar and recommends outright_protective_put
    calls = pd.DataFrame([
        {"strike": 250.0, "impliedVolatility": 0.25, "bid": 4.90, "ask": 5.10, "openInterest": 1000},
        {"strike": 265.0, "impliedVolatility": 0.24, "bid": 1.80, "ask": 1.98, "openInterest": 800},
        {"strike": 285.0, "impliedVolatility": 0.22, "bid": 0.08, "ask": 0.12, "openInterest": 500},  # mid = 0.10 (<25% of 1.89)
    ])
    puts = pd.DataFrame([
        {"strike": 225.0, "impliedVolatility": 0.28, "bid": 1.80, "ask": 1.98, "openInterest": 900},  # mid = 1.89
        {"strike": 250.0, "impliedVolatility": 0.25, "bid": 4.80, "ask": 5.00, "openInterest": 1000},
    ])
    opt = analyze_option_chain_df(calls, puts, spot=250.0, expiry="2026-12-24", dte=30, garch_vol_pct=25.0)
    assert "suggested_wide_collar" not in opt
    assert not opt.get("prefer_wide_collar")
    assert opt["suggested_strategy"] == "outright_protective_put"
    assert "<25%" in opt["collar_suppressed_reason"]


def test_validate_bundle_catches_broken_invariants():
    from validators import validate_bundle

    broken = {
        "ticker": "TEST",
        "ratios": {"market_cap": 1_000_000.0},
        "options_iv": {
            "available": True,
            "atm_iv_pct": 1.2,  # < 5% anomalous
            "implied_move_pct": 8.0,
            "suggested_collar": {
                "call_bid": 2.50,
                "call_price_used": 2.40,  # inverted call_bid > call_mid
                "put_price_used": 5.00,
                "put_ask": 4.90,          # inverted put_ask < put_mid
                "net_cost": 2.60,
                "natural_net_cost": 2.40, # natural < net_cost
            },
        },
        "valuation": {
            "ticker": "TEST",
            "fx_rate_applied": 1.0,
            "is_financial_sector": False,
            "enterprise_value": 1_500_000.0,  # >10% away from 1,000,000 + 100,000
            "info_net_debt": 100_000.0,
            "eps_feed_anomaly_flag": True,
            "eps_feed_anomaly_note": "Q3 EPS mismatch",
            "issuance_feed_incomplete": True,
            "earnings_distortion_flag": True,
            "capex_cycle_flag": True,
            "capex_to_revenue_pct": 35.0,
            "liquidity_composition_warning": True,
            "st_investments_pct_of_cash": 78.0,
            "peer_multiples": {
                "peers": [{"ticker": "TEST"}, {"ticker": "PEER1"}, {"ticker": "PEER1"}],
            },
        },
    }

    warns = validate_bundle(broken)
    joined = "\n".join(warns)
    assert "options.atm_iv_pct" in joined
    assert "inverted call quote" in joined
    assert "inverted put quote" in joined
    assert "natural_net_cost" in joined
    assert "valuation.ev_mismatch" in joined
    assert "valuation.eps_feed_anomaly" in joined
    assert "valuation.issuance_feed_incomplete" in joined
    assert "valuation.earnings_distortion" in joined
    assert "valuation.capex_cycle" in joined
    assert "valuation.liquidity_composition" in joined
    assert "valuation.same_issuer_peer" in joined
    assert "valuation.duplicate_peer" in joined


def test_gex_profile_and_volume_confluence():
    import pandas as pd
    from options import _bs_gamma, compute_gex_profile, compute_gex_volume_confluence

    # 1. _bs_gamma sanity
    g_atm = _bs_gamma(100.0, 100.0, 30.0 / 365.0, 0.045, 0.30)
    assert g_atm > 0.04
    assert _bs_gamma(0.0, 100.0, 0.1, 0.045, 0.30) == 0.0
    assert _bs_gamma(100.0, 100.0, 0.0, 0.045, 0.30) == 0.0

    # 2. Positive gamma chain: large call OI at 110 (Call Wall), moderate put OI at 90 (Put Wall)
    calls = pd.DataFrame([
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.4, "ask": 3.6, "openInterest": 1000},
        {"strike": 110.0, "impliedVolatility": 0.28, "bid": 0.8, "ask": 1.0, "openInterest": 15000},
    ])
    puts = pd.DataFrame([
        {"strike": 90.0, "impliedVolatility": 0.34, "bid": 1.2, "ask": 1.4, "openInterest": 5000},
        {"strike": 100.0, "impliedVolatility": 0.30, "bid": 3.2, "ask": 3.4, "openInterest": 500},
    ])
    gex_pos = compute_gex_profile([(calls, puts, 30, "2026-12-24")], spot=100.0, rf=0.045)
    assert gex_pos["gamma_regime"] == "positive_gamma"
    assert gex_pos["total_net_gex_m"] > 0.0
    assert gex_pos["call_wall"] == 110.0
    assert gex_pos["put_wall"] == 90.0
    assert gex_pos["gamma_flip"] is not None
    assert 85.0 <= gex_pos["gamma_flip"] <= 115.0
    assert gex_pos["expiries_included"] == ["2026-12-24"]

    # 3. Confluence: Put Wall 90 near VAL 90.5 -> Support Floor; Call Wall 110 near VAH 109.5 -> Resistance Ceiling
    vol_rep = {
        "latest_price": 100.0,
        "atr_14": 3.0,
        "volume_profile": {
            "poc": 99.0,
            "val": 90.5,
            "vah": 109.5,
            "nearest_support": 90.5,
            "nearest_resistance": 109.5,
            "hvn_levels": [90.5, 99.0, 109.5],
            "lvn_levels": [95.0],
        },
    }
    conf_pos = compute_gex_volume_confluence(vol_rep, {"spot_price": 100.0, "gex_profile": gex_pos})
    assert conf_pos["regime_confluence"] == "Volatility-Dampened Range (Positive Gamma inside Value Area)"
    interps = {z["interpretation"] for z in conf_pos["confluence_zones"]}
    assert "Institutional Support Floor" in interps
    assert "Institutional Pin / Resistance Ceiling" in interps

    # 4. Negative gamma + nearest_support=None -> Double Air-Pocket
    puts_heavy = pd.DataFrame([
        {"strike": 95.0, "impliedVolatility": 0.35, "bid": 1.8, "ask": 2.0, "openInterest": 20000},
    ])
    calls_light = pd.DataFrame([
        {"strike": 105.0, "impliedVolatility": 0.28, "bid": 1.0, "ask": 1.2, "openInterest": 1000},
    ])
    gex_neg = compute_gex_profile([(calls_light, puts_heavy, 30, "2026-12-24")], spot=100.0, rf=0.045)
    assert gex_neg["gamma_regime"] == "negative_gamma"
    conf_neg = compute_gex_volume_confluence(
        {"latest_price": 100.0, "atr_14": 3.0, "volume_profile": {"poc": 102.0, "val": 98.0, "vah": 105.0, "nearest_support": None, "hvn_levels": [], "lvn_levels": [100.0]}},
        {"spot_price": 100.0, "gex_profile": gex_neg},
    )
    assert conf_neg["regime_confluence"] == "Double Air-Pocket (Negative Gamma + Thin Volume Support)"


def test_compute_valuation_overrides_stale_yfinance_ev(monkeypatch):
    import pandas as pd
    import valuation

    class _FakeTicker:
        info = {
            "sector": "Communication Services",
            "industry": "Internet Content & Information",
            "currentPrice": 273.10,
            "marketCap": 3_360_000_000_000.0,
            "enterpriseValue": 3_330_000_000_000.0,  # Stale yfinance EV (~2.1% off reconciled $3.263T)
            "totalDebt": 150_330_000_000.0,
            "totalCash": 265_100_000_000.0,  # net_cash = 114.77B -> info_net_debt = -114.77B
            "sharesOutstanding": 12_300_000_000.0,
            "beta": 1.15,
            "revenueGrowth": 0.15,
            "grossMargins": 0.6086,
            "operatingMargins": 0.3332,
        }
        quarterly_income_stmt = pd.DataFrame(
            {
                "2026-09-30": [127.58e9, 77.64e9, 40.58e9, 30.0e9, 46.0e9],
                "2026-06-30": [120.00e9, 73.00e9, 40.77e9, 29.0e9, 46.0e9],
                "2026-03-31": [115.00e9, 70.00e9, 39.70e9, 28.0e9, 45.0e9],
                "2025-12-31": [108.54e9, 66.00e9, 35.93e9, 25.0e9, 43.0e9],
            },
            index=["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EBITDA"],
        )
        quarterly_balance_sheet = pd.DataFrame(
            {
                "2026-09-30": [141.92e9, 265.10e9, 18.02e9],
                "2025-12-31": [100.00e9, 200.00e9, 0.0],
            },
            index=["Total Debt", "Cash Cash Equivalents And Short Term Investments", "Preferred Stock"],
        )
        quarterly_cashflow = pd.DataFrame(
            {
                "2026-09-30": [42.29e9, -51.36e9],
                "2026-06-30": [39.07e9, -44.92e9],
                "2026-03-31": [45.79e9, -35.67e9],
                "2025-12-31": [52.41e9, -27.86e9],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )

    monkeypatch.setattr(valuation, "get_yf_ticker", lambda sym: _FakeTicker())
    res = valuation.compute_valuation("GOOGL_EV_TEST", peers=[], risk_free_rate_pct=4.85)
    expected_ev = 3_360_000_000_000.0 + (150_330_000_000.0 - 265_100_000_000.0) + 18_020_000_000.0
    assert res["enterprise_value"] == round(expected_ev)
    expected_ev_ebitda = expected_ev / 180.0e9
    assert abs(res["gaap_ttm_ev_ebitda"] - expected_ev_ebitda) < 0.05


def test_fhs_captures_volatility_spike_and_fat_tails():
    from datetime import date, timedelta
    rng = np.random.default_rng(7)
    # 180 calm days (~1% daily vol) followed by 20 stressed days (~4% daily vol + fat-tail shock)
    calm_rets = rng.normal(0.0004, 0.010, size=180)
    stress_rets = rng.normal(-0.004, 0.042, size=20)
    stress_rets[-1] = -0.075
    rets = np.concatenate([calm_rets, stress_rets])

    prices = [100.0]
    for r in rets:
        prices.append(prices[-1] * (1.0 + float(r)))

    start = date(2026, 1, 2)
    bars = []
    for idx, close_p in enumerate(prices):
        d = (start + timedelta(days=idx)).isoformat()
        bars.append({
            "date": d,
            "open": round(close_p * 0.998, 4),
            "high": round(close_p * 1.012, 4),
            "low": round(close_p * 0.988, 4),
            "close": round(close_p, 4),
            "volume": 2_000_000,
        })

    res = compute_volatility_quant({
        "action": "volatility_quant",
        "ticker": "FHS_TEST",
        "bars": bars,
        "risk_free_rate_pct": 4.0,
    })
    assert res["tail_risk_method"] == "garch_t_fhs"
    # FHS adapts to the recent volatility spike, whereas unconditional HS is anchored to the calm 180 days.
    assert res["var_95_daily_pct"] < res["var_95_hs_pct"]
    assert res["cvar_95_daily_pct"] <= res["var_95_daily_pct"]
    assert res["var_99_daily_pct"] <= res["var_95_daily_pct"]
    assert res["cvar_99_daily_pct"] <= res["var_99_daily_pct"]
    assert res["var_95_student_t_pct"] < 0
    assert res["cvar_95_student_t_pct"] <= res["var_95_student_t_pct"]
    assert res["var_95_normal_pct"] < 0
    assert "return_skewness" in res and "return_excess_kurtosis" in res

    # Short series (<60 bars) falls back cleanly to historical_simulation_fallback.
    short_res = compute_volatility_quant({
        "action": "volatility_quant",
        "ticker": "SHORT_TEST",
        "bars": bars[:40],
        "risk_free_rate_pct": 4.0,
    })
    assert short_res["tail_risk_method"] == "historical_simulation_fallback"
    assert short_res["var_95_daily_pct"] == short_res["var_95_hs_pct"]
    assert short_res["cvar_95_daily_pct"] <= short_res["var_95_daily_pct"]


def test_serve_ndjson_persistent_worker_and_error_recovery():
    bars, _ = _make_synthetic_bars(60)
    proc = subprocess.Popen(
        [sys.executable, str(ENGINE_PATH), "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None

    try:
        requests = [
            {"id": "req-1", "action": "ping"},
            {"id": "req-2", "action": "volatility_quant", "ticker": "AAPL", "bars": bars},
            {"id": "req-3", "action": "unknown_action"},
            {"id": "req-4", "action": "ping"},
        ]
        responses = []
        for req in requests:
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, "expected NDJSON response line"
            responses.append(json.loads(line))

        proc.stdin.close()
        rc = proc.wait(timeout=10)
        assert rc == 0

        assert responses[0] == {"id": "req-1", "ok": True, "result": {"status": "ok"}}
        assert responses[1]["id"] == "req-2" and responses[1]["ok"] is True
        assert responses[1]["result"]["ticker"] == "AAPL"
        assert responses[1]["result"]["engine"] == "python-quant"
        assert responses[2]["id"] == "req-3" and responses[2]["ok"] is False
        assert "unknown action" in responses[2]["error"]
        assert responses[3] == {"id": "req-4", "ok": True, "result": {"status": "ok"}}
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_fhs_gjr_leverage_diagnostics_evt_and_5d_recursion():
    from models import fit_garch, fit_garch_fhs

    # Simulate a 350-day Student-t GJR-GARCH(1,1,1) series with clear leverage effect (gamma > 0)
    rng = np.random.default_rng(123)
    n = 350
    omega, alpha, gamma, beta = 0.08, 0.03, 0.18, 0.80
    sigma2 = np.empty(n, dtype=np.float64)
    rets_pct = np.empty(n, dtype=np.float64)
    sigma2[0] = omega / (1.0 - alpha - 0.5 * gamma - beta)
    z = rng.standard_t(df=6, size=n) * np.sqrt((6.0 - 2.0) / 6.0)
    for t in range(n):
        if t > 0:
            eps_prev = rets_pct[t - 1]
            sigma2[t] = omega + (alpha + gamma * (1.0 if eps_prev < 0.0 else 0.0)) * (eps_prev ** 2) + beta * sigma2[t - 1]
        rets_pct[t] = 0.03 + np.sqrt(sigma2[t]) * z[t]
    # Add a sharp negative shock on the final day so conditional vol spikes well above unconditional vol
    rets_pct[-1] = -6.5
    simple_rets = rets_pct / 100.0

    # Backward-compatible 3-tuple fit_garch still works
    gv, g5, gnu = fit_garch(simple_rets)
    assert gv is not None and gv > 0
    assert g5 is not None and g5 > 0
    assert gnu is not None and gnu > 2.0

    res = fit_garch_fhs(simple_rets)
    assert res["garch_model_type"] == "gjr_garch_111"
    assert res["garch_gamma"] is not None and res["garch_gamma"] > 0.0

    # Ljung-Box diagnostics present and finite
    assert 0.0 <= res["fhs_lb_z_pvalue"] <= 1.0
    assert 0.0 <= res["fhs_lb_z2_pvalue"] <= 1.0
    assert isinstance(res["fhs_diagnostics_ok"], bool)

    # 5-day path-dependent FHS VaR/CVaR present and diverges from naive sqrt(5) scaling after a vol spike
    assert res["var_95_5d_fhs_pct"] < res["var_95_fhs_pct"] < 0.0
    assert res["cvar_95_5d_fhs_pct"] <= res["var_95_5d_fhs_pct"]
    naive_5d_var = res["var_95_fhs_pct"] * np.sqrt(5.0)
    assert res["var_95_5d_fhs_pct"] > naive_5d_var
    assert abs(res["var_95_5d_fhs_pct"] - naive_5d_var) > 0.15

    # 99% tail metadata + POT/GPD EVT 99% VaR/CVaR
    assert res["fhs_resid_count"] == n
    assert res["fhs_99_tail_obs"] >= 1
    assert isinstance(res["fhs_thin_99_tail"], bool)
    assert res["var_99_evt_pct"] is not None and res["var_99_evt_pct"] < res["var_95_fhs_pct"]
    assert res["cvar_99_evt_pct"] is not None and res["cvar_99_evt_pct"] <= res["var_99_evt_pct"]

    # Strongly autocorrelated series should fail Ljung-Box residual diagnostics
    ar_rets = np.zeros(200, dtype=np.float64)
    eps = rng.normal(0.0, 0.01, size=200)
    for t in range(1, 200):
        ar_rets[t] = 0.75 * ar_rets[t - 1] + eps[t]
    ar_res = fit_garch_fhs(ar_rets)
    assert ar_res["fhs_lb_z_pvalue"] < 0.05
    assert ar_res["fhs_diagnostics_ok"] is False


def test_fhs_ewma_vt_fallback_on_nonconvergent_garch(monkeypatch):
    import models
    from datetime import date, timedelta

    bars, _ = _make_synthetic_bars(150)

    class _NonConvergentFit:
        convergence_flag = 4
        params = {"omega": 0.1, "alpha[1]": 0.5, "gamma[1]": 0.2, "beta[1]": 0.6}

    class _FakeArchModel:
        def fit(self, *args, **kwargs):
            return _NonConvergentFit()

    monkeypatch.setattr(models, "arch_model", lambda *args, **kwargs: _FakeArchModel())

    res = compute_volatility_quant({
        "action": "volatility_quant",
        "ticker": "EWMA_FB",
        "bars": bars,
        "risk_free_rate_pct": 4.0,
    })
    assert res["garch_model_type"] == "ewma_vt_fallback"
    assert res["tail_risk_method"] == "ewma_fhs_fallback"
    assert "garch_nu" not in res
    assert "garch_gamma" not in res
    assert res["garch_vol_annualized_pct"] > 0.0
    assert res["var_95_daily_pct"] < 0.0
    assert res["cvar_95_daily_pct"] <= res["var_95_daily_pct"]
    assert res["var_95_5d_fhs_pct"] < res["var_95_daily_pct"]
    assert res["cvar_95_5d_fhs_pct"] <= res["var_95_5d_fhs_pct"]


def test_sanitize_returns_for_fhs_bad_ticks_and_stale_bars():
    from data import sanitize_returns_for_fhs

    # Normal series + 2 stale zero-vol flat bars + 1 unadjusted split (+200%) + 1 bad-tick 1-day reversal (+80%, -44.4%)
    closes = [100.0, 101.0, 101.0, 101.0, 102.0, 306.0, 308.0, 554.4, 308.0, 310.0]
    vols = [1000.0, 1000.0, 0.0, 0.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]

    clean, meta = sanitize_returns_for_fhs(np.array(closes), np.array(vols))
    assert meta["fhs_stale_bars_removed"] == 2
    # +200% split (1 bar) + 1-day reversal pair (+80% and -44.4% -> 2 bars) = 3 bad ticks removed
    assert meta["fhs_bad_ticks_removed"] == 3
    assert len(clean) == (len(closes) - 1) - 2 - 3
    assert np.all(np.abs(clean) < 0.10)

    # Also verify compute_volatility_quant surfaces hygiene counters
    bars, _ = _make_synthetic_bars(100)
    # Inject a stale zero-volume flat bar at index 30 and a bad-tick reversal spike at index 60
    bars[30]["close"] = bars[29]["close"]
    bars[30]["volume"] = 0.0
    bars[60]["close"] = bars[59]["close"] * 1.85
    vol_res = compute_volatility_quant({"action": "volatility_quant", "ticker": "HYG_TEST", "bars": bars})
    assert vol_res["fhs_stale_bars_removed"] == 1
    assert vol_res["fhs_bad_ticks_removed"] == 2


def test_christoffersen_mcneil_frey_and_oos_fhs_backtest():
    from models import backtest_fhs_oos, christoffersen_backtest, mcneil_frey_es_test

    # 1. Christoffersen: well-spaced 5% hits pass UC, IND, CC
    hits_ok = np.zeros(200, dtype=np.int64)
    hits_ok[10::20] = 1  # exactly 10 hits (5.0%), evenly spaced -> no clustering
    cc_ok = christoffersen_backtest(hits_ok, alpha=0.05)
    assert cc_ok["n_obs"] == 200 and cc_ok["n_exceedances"] == 10
    assert cc_ok["kupiec_uc_pvalue"] > 0.90
    assert cc_ok["christoffersen_ind_pvalue"] > 0.30
    assert cc_ok["christoffersen_cc_pvalue"] > 0.50

    # Clustered 5% hits (10 consecutive hits in 200 days) pass UC but FAIL Markov independence & CC
    hits_clustered = np.zeros(200, dtype=np.int64)
    hits_clustered[50:60] = 1
    cc_bad = christoffersen_backtest(hits_clustered, alpha=0.05)
    assert cc_bad["kupiec_uc_pvalue"] > 0.90
    assert cc_bad["christoffersen_ind_pvalue"] < 0.001
    assert cc_bad["christoffersen_cc_pvalue"] < 0.001

    # 2. McNeil-Frey ES test: unbiased ES passes; underestimated ES fails one-sided test
    rng = np.random.default_rng(99)
    n = 400
    sig = np.full(n, 2.0)
    var_s = np.full(n, -3.0)
    r_series = np.clip(rng.normal(0.0, 1.0, size=n), -2.5, 2.5)
    # Inject 25 VaR breaches centered around -4.5
    breach_idx = np.arange(10, 260, 10)
    r_series[breach_idx] = -4.5 + rng.normal(0.0, 0.3, size=len(breach_idx))

    mf_ok = mcneil_frey_es_test(r_series, var_s, np.full(n, -4.5), sig)
    assert mf_ok["n_exceedances"] == len(breach_idx)
    assert mf_ok["pvalue_two_sided"] > 0.10

    mf_under = mcneil_frey_es_test(r_series, var_s, np.full(n, -3.2), sig)
    assert mf_under["n_exceedances"] == len(breach_idx)
    assert mf_under["mean_std_exceedance"] < -0.4
    assert mf_under["t_stat"] < -3.0
    assert mf_under["pvalue_underest"] < 0.001

    # 3. Expanding OOS FHS backtest (no look-ahead)
    bars, _ = _make_synthetic_bars(240)
    close = bars_to_dataframe(bars)["Close"].to_numpy(dtype=np.float64)
    rets = (close[1:] - close[:-1]) / close[:-1]
    bt = backtest_fhs_oos(rets, alpha=0.05, min_window=120, refit_every=25)
    assert bt["n_oos"] == len(rets) - 120
    assert bt["christoffersen"]["n_obs"] == bt["n_oos"]
    assert "kupiec_uc_pvalue" in bt["christoffersen"]
    assert "christoffersen_cc_pvalue" in bt["christoffersen"]
    assert "n_exceedances" in bt["mcneil_frey"]
