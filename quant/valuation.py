"""Institutional equity valuation: CAPM WACC, Bear/Base/Bull DCF, Reverse-DCF, and Peer Multiples."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import brentq

from data import (
    fetch_yf_10y_treasury_yield_pct,
    get_yf_ticker,
    round_opt,
    ttl_cache_get,
    ttl_cache_set,
)


_STATIC_USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "DKK": 0.145,
    "EUR": 1.08,
    "GBP": 1.27,
    "JPY": 0.0065,
    "TWD": 0.031,
    "CHF": 1.13,
    "CAD": 0.72,
    "AUD": 0.65,
    "CNY": 0.138,
    "HKD": 0.128,
    "KRW": 0.00072,
    "INR": 0.0119,
    "BRL": 0.175,
    "SEK": 0.094,
    "NOK": 0.091,
}

_INDUSTRY_PEER_RULES: list[tuple[tuple[str, ...], list[str]]] = [
    (("drug-manufacturers", "pharma", "biotech", "biotechnology", "healthcare"), ["LLY", "MRK", "ABBV", "PFE", "JNJ", "AMGN", "GILD"]),
    (("semiconductor", "chip"), ["NVDA", "AVGO", "AMD", "AMAT", "LRCX", "KLAC", "TSM"]),
    (("communication services", "internet content", "internet-content-information", "telecom", "media"), ["META", "MSFT", "AMZN", "NFLX", "DIS"]),
    (("software", "internet", "cloud", "information technology", "technology"), ["MSFT", "ORCL", "CRM", "GOOGL", "META", "ADBE"]),
    (("auto", "vehicle", "automotive"), ["TSLA", "GM", "F", "TM", "RIVN"]),
    (("bank", "financial", "insurance", "capital markets", "credit"), ["JPM", "BAC", "WFC", "C", "GS", "MS"]),
    (("e-commerce", "ecommerce", "retail", "consumer cyclical"), ["AMZN", "WMT", "COST", "MELI", "SHOP"]),
    (("energy", "oil", "gas"), ["XOM", "CVX", "COP", "SHEL", "TTE"]),
    (("consumer defensive", "beverage", "household", "packaged foods", "tobacco"), ["PG", "KO", "PEP", "UL", "COST"]),
    (("industrial", "aerospace", "defense", "machinery"), ["GE", "RTX", "HON", "CAT", "DE"]),
    (("basic materials", "mining", "metals", "chemical"), ["LIN", "BHP", "RIO", "FCX", "NEM"]),
    (("utilities",), ["NEE", "DUK", "SO", "D", "AEP"]),
    (("real estate", "reit"), ["PLD", "AMT", "EQIX", "SPG", "O"]),
]


def _resolve_currency_pair(info: dict[str, Any]) -> tuple[str, str, float]:
    """Return (fin_ccy, trade_ccy, fx_rate) where fx_rate converts fin_ccy -> trade_ccy."""
    trade_ccy = str(info.get("currency") or "USD").strip().upper() or "USD"
    fin_ccy = str(info.get("financialCurrency") or trade_ccy).strip().upper() or trade_ccy
    if fin_ccy == trade_ccy:
        return fin_ccy, trade_ccy, 1.0
    override = info.get("_fx_rate_override")
    if override is not None:
        try:
            ov = float(override)
            if math.isfinite(ov) and ov > 0.0:
                return fin_ccy, trade_ccy, ov
        except (TypeError, ValueError):
            pass
    return fin_ccy, trade_ccy, fetch_fx_rate(fin_ccy, trade_ccy)


def fetch_fx_rate(fin_ccy: str, trade_ccy: str) -> float:
    """Fetch spot FX rate (fin_ccy -> trade_ccy) via yfinance, with static major-currency fallback."""
    src = fin_ccy.strip().upper()
    dst = trade_ccy.strip().upper()
    if not src or not dst or src == dst:
        return 1.0

    cache_key = ("fx_rate", src, dst)
    hit, cached = ttl_cache_get(cache_key)
    if hit and isinstance(cached, (int, float)) and cached > 0.0:
        return float(cached)

    def _query_pair(pair_sym: str) -> float | None:
        try:
            t = yf.Ticker(pair_sym)
            fi = getattr(t, "fast_info", None)
            if fi is not None:
                lp = fi.get("last_price") if isinstance(fi, dict) else getattr(fi, "last_price", None)
                if lp is not None and math.isfinite(float(lp)) and float(lp) > 0.0:
                    return float(lp)
            hist = t.history(period="5d")
            if hist is not None and not hist.empty and "Close" in hist.columns:
                closes = hist["Close"].dropna()
                if len(closes) > 0:
                    val = float(closes.iloc[-1])
                    if math.isfinite(val) and val > 0.0:
                        return val
        except Exception:
            return None
        return None

    rate = _query_pair(f"{src}{dst}=X")
    if rate is None:
        inv = _query_pair(f"{dst}{src}=X")
        if inv is not None and inv > 0.0:
            rate = 1.0 / inv

    if rate is None:
        src_usd = _STATIC_USD_PER_UNIT.get(src)
        dst_usd = _STATIC_USD_PER_UNIT.get(dst)
        if src_usd is not None and dst_usd is not None and dst_usd > 0.0:
            rate = src_usd / dst_usd
        else:
            rate = 1.0

    ttl_cache_set(cache_key, float(rate))
    return float(rate)


def resolve_fallback_peers(ticker: str, info: dict[str, Any], max_peers: int = 5) -> list[str]:
    """Resolve up to max_peers peers from yf.Industry or deterministic industry/sector map."""
    norm = ticker.strip().upper()
    candidates: list[str] = []

    industry_key = str(info.get("industryKey") or "").strip()
    if industry_key:
        try:
            ind_obj = yf.Industry(industry_key)
            top = getattr(ind_obj, "top_companies", None)
            if top is not None and hasattr(top, "empty") and not top.empty:
                if "symbol" in top.columns:
                    candidates.extend(str(s) for s in top["symbol"].tolist())
                else:
                    candidates.extend(str(s) for s in top.index.tolist())
        except Exception:
            pass

    if not candidates:
        haystack = " ".join([
            industry_key.lower(),
            str(info.get("industry") or "").lower(),
            str(info.get("sector") or "").lower(),
        ])
        for keywords, peer_list in _INDUSTRY_PEER_RULES:
            if any(kw in haystack for kw in keywords):
                candidates = list(peer_list)
                break

    out: list[str] = []
    seen = {norm}
    for sym in candidates:
        clean = str(sym).strip().upper()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
        if len(out) >= max_peers:
            break
    return out


def blume_adjust_beta(raw_beta: float) -> float:
    """Apply Blume (1971) mean-reversion adjustment: (2/3)*raw + 1/3, clamped to [0.35, 2.50]."""
    adj = (2.0 / 3.0) * float(raw_beta) + (1.0 / 3.0)
    return max(0.35, min(2.50, adj))


def select_wacc_beta(
    info_beta: float | None,
    daily_beta: float | None = None,
    daily_r2: float | None = None,
) -> tuple[float, float, str]:
    """Select beta for WACC: 5Y monthly Blume, 1Y daily Blume (R^2 >= 0.20), R^2-shrunk (0 < R^2 < 0.20), or 1.0."""
    if info_beta is not None and math.isfinite(float(info_beta)) and float(info_beta) > 0.0:
        raw = float(info_beta)
        return blume_adjust_beta(raw), raw, "5y_monthly_info"
    if daily_beta is not None and math.isfinite(float(daily_beta)) and float(daily_beta) > 0.0:
        raw = float(daily_beta)
        if daily_r2 is None or (math.isfinite(float(daily_r2)) and float(daily_r2) >= 0.20):
            return blume_adjust_beta(raw), raw, "1y_daily_fallback"
        if math.isfinite(float(daily_r2)) and float(daily_r2) > 0.0:
            r2 = float(daily_r2)
            shrunk = max(0.35, min(2.50, r2 * raw + (1.0 - r2) * 1.0))
            return shrunk, raw, "1y_daily_r2_shrunk"
    return 1.0, 1.0, "prior_1.0"


def compute_wacc(
    risk_free_pct: float,
    beta: float | None,
    market_cap: float | None,
    total_debt: float | None,
    interest_expense: float | None = None,
    tax_rate: float = 0.21,
    erp_pct: float = 5.0,
) -> dict[str, Any]:
    """Compute CAPM cost of equity, after-tax cost of debt, capital weights, and WACC %."""
    rf = max(0.0, float(risk_free_pct))
    beta_used = float(beta) if (beta is not None and math.isfinite(beta) and beta > 0.0) else 1.0
    ke_pct = rf + beta_used * erp_pct

    mcap = float(market_cap) if (market_cap is not None and math.isfinite(market_cap) and market_cap > 0.0) else 0.0
    debt = float(total_debt) if (total_debt is not None and math.isfinite(total_debt) and total_debt > 0.0) else 0.0

    if debt > 0.0 and interest_expense is not None and math.isfinite(interest_expense) and abs(interest_expense) > 0.0:
        raw_kd = abs(float(interest_expense)) / debt * 100.0
        kd_pre_pct = max(rf, min(rf + 8.0, raw_kd))
    else:
        kd_pre_pct = rf + 2.0
    kd_after_pct = kd_pre_pct * (1.0 - max(0.0, min(0.50, tax_rate)))

    total_cap = mcap + debt
    if total_cap > 0.0:
        eq_w = mcap / total_cap
        debt_w = debt / total_cap
    else:
        eq_w = 1.0
        debt_w = 0.0

    wacc_pct = eq_w * ke_pct + debt_w * kd_after_pct
    return {
        "cost_of_equity_pct": round_opt(ke_pct, 2),
        "cost_of_debt_after_tax_pct": round_opt(kd_after_pct, 2),
        "equity_weight_pct": round_opt(eq_w * 100.0, 2),
        "debt_weight_pct": round_opt(debt_w * 100.0, 2),
        "wacc_pct": round_opt(wacc_pct, 2),
        "risk_free_pct": round_opt(rf, 2),
        "beta_used": round_opt(beta_used, 2),
        "erp_pct": round_opt(erp_pct, 2),
    }


def _dcf_per_share(
    base_fcf: float,
    shares: float,
    net_debt: float,
    wacc_pct: float,
    fcf_growth_pct: float,
    terminal_growth_pct: float = 2.5,
    years: int = 5,
) -> float | None:
    if base_fcf <= 0.0 or shares <= 0.0:
        return None
    w = wacc_pct / 100.0
    g = fcf_growth_pct / 100.0
    tg = terminal_growth_pct / 100.0
    if w <= tg + 0.0025:
        w = tg + 0.0025

    pv_fcf = 0.0
    fcf = base_fcf
    for t in range(1, years + 1):
        fcf *= 1.0 + g
        pv_fcf += fcf / ((1.0 + w) ** t)

    tv = fcf * (1.0 + tg) / (w - tg)
    pv_tv = tv / ((1.0 + w) ** years)
    equity_value = (pv_fcf + pv_tv) - net_debt
    return equity_value / shares


def compute_dcf_matrix(
    base_fcf: float | None,
    shares: float | None,
    net_debt: float,
    wacc_pct: float,
    fcf_growth_pct: float,
    terminal_growth_pct: float = 2.5,
    years: int = 5,
    current_price: float | None = None,
) -> dict[str, Any]:
    """Compute a 3x3 Bear/Base/Bull DCF sensitivity matrix across WACC and FCF growth."""
    if (
        base_fcf is None
        or not math.isfinite(base_fcf)
        or base_fcf <= 0.0
        or shares is None
        or not math.isfinite(shares)
        or shares <= 0.0
    ):
        return {"dcf_applicable": False, "reason": "negative_or_missing_fcf"}

    wacc_grid = {
        "low_wacc": max(terminal_growth_pct + 0.5, wacc_pct - 1.0),
        "base_wacc": max(terminal_growth_pct + 0.5, wacc_pct),
        "high_wacc": max(terminal_growth_pct + 0.5, wacc_pct + 1.0),
    }
    growth_grid = {
        "bear": fcf_growth_pct - 3.0,
        "base": fcf_growth_pct,
        "bull": fcf_growth_pct + 3.0,
    }

    matrix: dict[str, dict[str, float | None]] = {}
    for w_label, w_val in wacc_grid.items():
        row: dict[str, float | None] = {}
        for g_label, g_val in growth_grid.items():
            ps = _dcf_per_share(base_fcf, shares, net_debt, w_val, g_val, terminal_growth_pct, years)
            row[g_label] = round_opt(ps, 2)
        matrix[w_label] = row

    tg_grid = {"tg_0.0": 0.0, "tg_1.5": 1.5, "tg_2.5": 2.5}
    tg_matrix: dict[str, dict[str, float | None]] = {}
    for w_label, w_val in wacc_grid.items():
        tg_row: dict[str, float | None] = {}
        for tg_label, tg_val in tg_grid.items():
            ps = _dcf_per_share(base_fcf, shares, net_debt, w_val, fcf_growth_pct, tg_val, years)
            tg_row[tg_label] = round_opt(ps, 2)
        tg_matrix[w_label] = tg_row

    base_val = matrix["base_wacc"]["base"]
    upside_pct: float | None = None
    if base_val is not None and current_price is not None and current_price > 0.0:
        upside_pct = round_opt((base_val - current_price) / current_price * 100.0, 2)

    out: dict[str, Any] = {
        "dcf_applicable": True,
        "base_fcf": round_opt(base_fcf, 0),
        "shares": round_opt(shares, 0),
        "net_debt": round_opt(net_debt, 0),
        "assumed_fcf_growth_pct": round_opt(fcf_growth_pct, 2),
        "terminal_growth_pct": round_opt(terminal_growth_pct, 2),
        "dcf_bear_value": matrix["base_wacc"]["bear"],
        "dcf_base_value": base_val,
        "dcf_bull_value": matrix["base_wacc"]["bull"],
        "dcf_zero_terminal_value": tg_matrix["base_wacc"]["tg_0.0"],
        "base_upside_pct": upside_pct,
        "sensitivity_matrix": matrix,
        "terminal_growth_matrix": tg_matrix,
    }
    return {k: v for k, v in out.items() if v is not None}


def compute_reverse_dcf(
    target_price: float | None,
    base_fcf: float | None,
    shares: float | None,
    net_debt: float,
    wacc_pct: float,
    terminal_growth_pct: float = 2.5,
    years: int = 5,
) -> float | None:
    """Solve for the 5-year FCF CAGR (%) implied by target_price using scipy.optimize.brentq."""
    if (
        target_price is None
        or not math.isfinite(target_price)
        or target_price <= 0.0
        or base_fcf is None
        or not math.isfinite(base_fcf)
        or base_fcf <= 0.0
        or shares is None
        or not math.isfinite(shares)
        or shares <= 0.0
    ):
        return None

    def _objective(g_dec: float) -> float:
        ps = _dcf_per_share(base_fcf, shares, net_debt, wacc_pct, g_dec * 100.0, terminal_growth_pct, years)
        if ps is None:
            return -target_price
        return ps - target_price

    lo, hi = -0.30, (1.00 if years >= 10 else 0.80)
    f_lo = _objective(lo)
    f_hi = _objective(hi)
    if f_lo * f_hi > 0.0:
        return None

    try:
        sol = float(brentq(_objective, lo, hi, xtol=1e-6, maxiter=100))
        return round_opt(sol * 100.0, 2)
    except Exception:
        return None


def _sum_ttm_row(df: pd.DataFrame | None, row_names: list[str], max_quarters: int = 4) -> float | None:
    """Sort columns newest-first and sum up to max_quarters non-NaN entries for the first matching row."""
    if df is None or df.empty:
        return None
    cols = sorted(list(df.columns), key=lambda c: str(c), reverse=True)
    for name in row_names:
        if name not in df.index:
            continue
        series = pd.to_numeric(df.loc[name, cols], errors="coerce").dropna().iloc[:max_quarters]
        if len(series) > 0:
            vals = [float(v) for v in series.tolist() if math.isfinite(float(v))]
            if vals:
                return float(sum(vals))
    return None


def _sum_q_cols(df: pd.DataFrame, row_names: list[str], q_cols: list[Any]) -> float | None:
    for name in row_names:
        if name not in df.index:
            continue
        series = pd.to_numeric(df.loc[name, q_cols], errors="coerce").dropna()
        if len(series) > 0:
            vals = [float(v) for v in series.tolist() if math.isfinite(float(v))]
            if vals:
                return float(sum(vals))
    return None


def compute_ttm_fcf_from_cashflow(cf_df: pd.DataFrame | None) -> dict[str, float | None]:
    """Compute GAAP TTM FCF (OCF - |CapEx|) and SBC-adjusted FCF using per-row 4Q non-NaN slicing."""
    if cf_df is None or cf_df.empty:
        return {
            "gaap_ttm_fcf": None,
            "sbc_adjusted_fcf": None,
            "ttm_sbc": None,
            "ttm_operating_cashflow": None,
            "ttm_capex": None,
            "last_q_capex": None,
            "qoq_capex_growth_pct": None,
            "ttm_common_issuance": None,
            "ttm_preferred_issuance": None,
            "ttm_stock_issuance": None,
            "ttm_stock_repurchase": None,
            "ttm_debt_issuance": None,
        }

    ocf = _sum_ttm_row(cf_df, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    capex = _sum_ttm_row(cf_df, ["Capital Expenditure", "Purchase Of PPE"])
    if ocf is not None and capex is not None:
        gaap_fcf: float | None = ocf - abs(capex)
    else:
        gaap_fcf = _sum_ttm_row(cf_df, ["Free Cash Flow"])

    raw_sbc = _sum_ttm_row(cf_df, ["Stock Based Compensation"])
    ttm_sbc = abs(raw_sbc) if raw_sbc is not None else None
    sbc_adj = (gaap_fcf - ttm_sbc) if (gaap_fcf is not None and ttm_sbc is not None) else None

    q_cols = sorted(list(cf_df.columns), key=lambda c: str(c), reverse=True)[:4]
    last_q_capex: float | None = None
    qoq_capex_growth_pct: float | None = None
    for cname in ("Capital Expenditure", "Purchase Of PPE"):
        if cname in cf_df.index:
            c_series = pd.to_numeric(cf_df.loc[cname, q_cols], errors="coerce").dropna()
            c_vals = [abs(float(v)) for v in c_series.tolist() if math.isfinite(float(v))]
            if c_vals:
                last_q_capex = c_vals[0]
                if len(c_vals) >= 2 and c_vals[1] > 0.0:
                    qoq_capex_growth_pct = round_opt((c_vals[0] - c_vals[1]) / c_vals[1] * 100.0, 2)
                break

    ttm_common_issuance = _sum_q_cols(cf_df, ["Common Stock Issuance", "Proceeds From Issuance Of Common Stock"], q_cols)
    ttm_preferred_issuance = _sum_q_cols(cf_df, ["Preferred Stock Issuance", "Issuance Of Preferred Stock"], q_cols)
    ttm_capital_stock_issuance = _sum_q_cols(cf_df, ["Issuance Of Capital Stock"], q_cols)

    # Count non-zero quarters of common stock issuance across the 4 quarterly cash-flow columns
    common_issuance_nonzero_qs = 0
    for col in q_cols:
        for cname in ("Common Stock Issuance", "Proceeds From Issuance Of Common Stock", "Issuance Of Capital Stock"):
            if cname in cf_df.index:
                val = pd.to_numeric(cf_df.loc[cname, col], errors="coerce")
                if pd.notna(val) and abs(float(val)) > 1e-6:
                    common_issuance_nonzero_qs += 1
                    break

    if (
        ttm_common_issuance is not None
        or ttm_preferred_issuance is not None
        or ttm_capital_stock_issuance is not None
    ):
        combined_cp = (ttm_common_issuance or 0.0) + (ttm_preferred_issuance or 0.0)
        stock_issuance: float | None = max(ttm_capital_stock_issuance or 0.0, combined_cp)
    else:
        net_comm = _sum_q_cols(cf_df, ["Net Common Stock Issuance"], q_cols)
        stock_issuance = max(0.0, net_comm) if net_comm is not None else None

    raw_repurch = _sum_q_cols(cf_df, ["Repurchase Of Capital Stock"], q_cols)
    stock_repurchase = abs(raw_repurch) if raw_repurch is not None else None
    debt_issuance = _sum_q_cols(cf_df, ["Issuance Of Debt", "Long Term Debt Issuance"], q_cols)

    zero_buyback_quarters: list[str] = []
    for col in q_cols:
        if "Repurchase Of Capital Stock" in cf_df.index:
            v = pd.to_numeric(cf_df.loc["Repurchase Of Capital Stock", col], errors="coerce")
            if pd.isna(v) or abs(float(v)) < 1e-9:
                zero_buyback_quarters.append(str(col)[:10])
        else:
            zero_buyback_quarters.append(str(col)[:10])

    return {
        "gaap_ttm_fcf": gaap_fcf,
        "sbc_adjusted_fcf": sbc_adj,
        "ttm_sbc": ttm_sbc,
        "ttm_operating_cashflow": ocf,
        "ttm_capex": abs(capex) if capex is not None else None,
        "last_q_capex": last_q_capex,
        "qoq_capex_growth_pct": qoq_capex_growth_pct,
        "ttm_common_issuance": ttm_common_issuance,
        "ttm_preferred_issuance": ttm_preferred_issuance,
        "ttm_capital_stock_issuance": ttm_capital_stock_issuance,
        "common_issuance_nonzero_qs": common_issuance_nonzero_qs,
        "ttm_stock_issuance": stock_issuance,
        "ttm_stock_repurchase": stock_repurchase,
        "ttm_debt_issuance": debt_issuance,
        "zero_buyback_quarters": zero_buyback_quarters,
    }


def extract_bs_equity_issuance_signals(bs_df: pd.DataFrame | None) -> dict[str, float | None]:
    """Extract balance-sheet Preferred Stock level / 4Q delta and Common Stock + APIC 4Q delta (unscaled, >= 0)."""
    out: dict[str, float | None] = {
        "preferred_stock_bs": None,
        "preferred_stock_bs_4q_delta": None,
        "common_apic_4q_delta_gross": None,
    }
    if bs_df is None or bs_df.empty:
        return out
    cols = sorted(list(bs_df.columns), key=lambda c: str(c), reverse=True)[:4]

    def _col_val(names: list[str], col: Any) -> float | None:
        for n in names:
            if n in bs_df.index:
                v = pd.to_numeric(bs_df.loc[n, col], errors="coerce")
                if pd.notna(v) and math.isfinite(float(v)):
                    return float(v)
        return None

    pref_names = ["Preferred Stock", "Preferred Stock Equity"]
    latest_pref = _col_val(pref_names, cols[0])
    oldest_pref = _col_val(pref_names, cols[-1])
    out["preferred_stock_bs"] = latest_pref if latest_pref is not None else 0.0
    if len(cols) >= 2:
        out["preferred_stock_bs_4q_delta"] = max(0.0, (latest_pref or 0.0) - (oldest_pref or 0.0))
    else:
        out["preferred_stock_bs_4q_delta"] = 0.0

    def _common_apic(col: Any) -> float | None:
        cs = _col_val(["Common Stock"], col)
        apic = _col_val(["Additional Paid In Capital"], col)
        if cs is None and apic is None:
            return None
        return (cs or 0.0) + (apic or 0.0)

    latest_ca = _common_apic(cols[0])
    oldest_ca = _common_apic(cols[-1])
    if len(cols) >= 2 and latest_ca is not None and oldest_ca is not None:
        out["common_apic_4q_delta_gross"] = max(0.0, latest_ca - oldest_ca)
    return out


def extract_quarterly_non_op_gaps(inc_df: pd.DataFrame | None, fx_rate: float = 1.0) -> list[dict[str, Any]]:
    """Return quarters where |pretax_income - operating_income| > 15% of |operating_income|."""
    if inc_df is None or inc_df.empty:
        return []
    q_cols = sorted(list(inc_df.columns), key=lambda c: str(c), reverse=True)[:4]
    op_name = next((n for n in ("Operating Income", "EBIT") if n in inc_df.index), None)
    pretax_name = "Pretax Income" if "Pretax Income" in inc_df.index else None
    if not op_name or not pretax_name:
        return []
    out: list[dict[str, Any]] = []
    for col in q_cols:
        op_raw = pd.to_numeric(inc_df.loc[op_name, col], errors="coerce")
        pt_raw = pd.to_numeric(inc_df.loc[pretax_name, col], errors="coerce")
        if pd.notna(op_raw) and pd.notna(pt_raw):
            op_v = float(op_raw) * fx_rate
            pt_v = float(pt_raw) * fx_rate
            if math.isfinite(op_v) and math.isfinite(pt_v):
                gap = pt_v - op_v
                if abs(gap) > 0.15 * abs(op_v):
                    out.append({
                        "period": str(col)[:10],
                        "operating_income": round_opt(op_v, 0),
                        "pretax_income": round_opt(pt_v, 0),
                        "non_op_gap": round_opt(gap, 0),
                    })
    return out


def compute_ttm_margins_from_income(inc_df: pd.DataFrame | None) -> dict[str, float | None]:
    """Compute GAAP TTM revenue, gross profit, operating income, net income, pretax income, EBITDA, and margin %."""
    rev = _sum_ttm_row(inc_df, ["Total Revenue", "Operating Revenue"], max_quarters=4)
    gp = _sum_ttm_row(inc_df, ["Gross Profit"], max_quarters=4)
    op_inc = _sum_ttm_row(inc_df, ["Operating Income", "EBIT"], max_quarters=4)
    pretax = _sum_ttm_row(inc_df, ["Pretax Income"], max_quarters=4)
    ni = _sum_ttm_row(inc_df, ["Net Income Common Stockholders", "Net Income"], max_quarters=4)
    ebitda = _sum_ttm_row(inc_df, ["EBITDA", "Normalized EBITDA"], max_quarters=4)
    if ebitda is None and op_inc is not None:
        dep = _sum_ttm_row(inc_df, ["Reconciled Depreciation"], max_quarters=4)
        if dep is not None:
            ebitda = op_inc + abs(dep)
    gm_pct = (gp / rev * 100.0) if (rev and rev > 0 and gp is not None) else None
    om_pct = (op_inc / rev * 100.0) if (rev and rev > 0 and op_inc is not None) else None
    pm_pct = (pretax / rev * 100.0) if (rev and rev > 0 and pretax is not None) else None
    return {
        "gaap_ttm_revenue": rev,
        "gaap_ttm_gross_profit": gp,
        "gaap_ttm_operating_income": op_inc,
        "gaap_ttm_net_income": ni,
        "gaap_ttm_pretax_income": pretax,
        "gaap_ttm_pretax_margin": pm_pct,
        "gaap_ttm_ebitda": ebitda,
        "gaap_gross_margin_pct": gm_pct,
        "gaap_operating_margin_pct": om_pct,
    }


def extract_balance_sheet_net_debt(bs_df: pd.DataFrame | None) -> dict[str, float | None]:
    """Extract latest balance sheet total debt, cash, and net debt (excluding operating lease delta if separate)."""
    debt = _sum_ttm_row(bs_df, ["Total Debt", "Long Term Debt And Capital Lease Obligation"], max_quarters=1)
    cash = _sum_ttm_row(bs_df, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"], max_quarters=1)
    net_debt = (debt - cash) if (debt is not None and cash is not None) else None
    return {
        "balance_sheet_total_debt": debt,
        "balance_sheet_cash": cash,
        "balance_sheet_net_debt": net_debt,
    }


def extract_ttm_interest_expense(t_obj: Any) -> float:
    """Extract TTM interest expense from quarterly_income_stmt (or annual income_stmt fallback), >= 0."""
    q_inc = getattr(t_obj, "quarterly_income_stmt", None)
    val = _sum_ttm_row(q_inc, ["Interest Expense", "Interest Expense Non Operating"], max_quarters=4)
    if val is not None:
        return abs(val)
    a_inc = getattr(t_obj, "income_stmt", None)
    val_a = _sum_ttm_row(a_inc, ["Interest Expense", "Interest Expense Non Operating"], max_quarters=1)
    if val_a is not None:
        return abs(val_a)
    return 0.0


def _extract_peer_row(
    symbol: str,
    info: dict[str, Any],
    fcf_override: float | None = None,
    pe_override: float | None = None,
    force_none_pe: bool = False,
    ev_ebitda_override: float | None = None,
    force_none_ev_ebitda: bool = False,
    ev_sales_override: float | None = None,
    force_none_ev_sales: bool = False,
    rev_override: float | None = None,
    equity_override: float | None = None,
    tbv_override: float | None = None,
) -> dict[str, Any]:
    fin_ccy, trade_ccy, fx_rate = _resolve_currency_pair(info)
    mcap = info.get("marketCap")
    if fcf_override is not None:
        fcf = fcf_override
    else:
        raw_fcf = info.get("freeCashflow")
        fcf = (float(raw_fcf) * fx_rate) if (raw_fcf is not None and fin_ccy != trade_ccy) else raw_fcf
    raw_p_fcf = (float(mcap) / float(fcf)) if (mcap and fcf and float(fcf) > 0) else None
    p_fcf = raw_p_fcf if (raw_p_fcf is not None and 0.0 < raw_p_fcf <= 200.0) else None
    if force_none_pe:
        pe_val = None
    elif pe_override is not None:
        pe_val = pe_override
    else:
        pe_val = info.get("trailingPE")

    fx_ev: float | None = None
    if fx_rate != 1.0 and mcap and float(mcap) > 0:
        p_debt = float(info.get("totalDebt") or 0.0) * fx_rate
        p_cash = float(info.get("totalCash") or 0.0) * fx_rate
        fx_ev = float(mcap) + (p_debt - p_cash)

    if force_none_ev_ebitda:
        ev_ebitda_val = None
    elif ev_ebitda_override is not None:
        ev_ebitda_val = ev_ebitda_override
    elif fx_ev is not None and info.get("ebitda") and float(info["ebitda"]) > 0:
        ev_ebitda_val = fx_ev / (float(info["ebitda"]) * fx_rate)
    else:
        ev_ebitda_val = info.get("enterpriseToEbitda")

    if force_none_ev_sales:
        ev_sales_val = None
    elif ev_sales_override is not None:
        ev_sales_val = ev_sales_override
    elif fx_ev is not None and info.get("totalRevenue") and float(info["totalRevenue"]) > 0:
        ev_sales_val = fx_ev / (float(info["totalRevenue"]) * fx_rate)
    else:
        ev_sales_val = info.get("enterpriseToRevenue")

    if mcap and float(mcap) > 0 and rev_override and float(rev_override) > 0:
        p_s_val = float(mcap) / float(rev_override)
    elif fx_rate != 1.0 and mcap and float(mcap) > 0 and info.get("totalRevenue") and float(info["totalRevenue"]) > 0:
        p_s_val = float(mcap) / (float(info["totalRevenue"]) * fx_rate)
    else:
        p_s_val = info.get("priceToSalesTrailing12Months")

    if mcap and float(mcap) > 0 and equity_override and float(equity_override) > 0:
        p_b_val = float(mcap) / float(equity_override)
    else:
        raw_pb = info.get("priceToBook")
        if fx_rate != 1.0 and raw_pb is not None and math.isfinite(float(raw_pb)) and float(raw_pb) > 500.0:
            p_b_val = None
        else:
            p_b_val = raw_pb

    p_tbv_val = (
        (float(mcap) / float(tbv_override))
        if (mcap and float(mcap) > 0 and tbv_override and float(tbv_override) > 0)
        else None
    )

    raw_fwd_pe = info.get("forwardPE")
    fwd_pe_val = (
        float(raw_fwd_pe)
        if (raw_fwd_pe is not None and math.isfinite(float(raw_fwd_pe)) and 0.0 < float(raw_fwd_pe) <= 200.0)
        else None
    )

    roe_pct_val = round_opt(info["returnOnEquity"] * 100.0, 2) if info.get("returnOnEquity") is not None else None
    pe_r = round_opt(pe_val, 2)
    fwd_pe_r = round_opt(fwd_pe_val, 2)
    peer_earnings_distorted = bool(
        pe_r is not None
        and fwd_pe_r is not None
        and pe_r > 0.0
        and fwd_pe_r > 0.0
        and pe_r < 0.85 * fwd_pe_r
        and roe_pct_val is not None
        and roe_pct_val >= 35.0
    )

    return {
        "ticker": symbol,
        "pe": pe_r,
        "forward_pe": fwd_pe_r,
        "ev_to_ebitda": round_opt(ev_ebitda_val, 2),
        "ev_to_sales": round_opt(ev_sales_val, 2),
        "price_to_sales": round_opt(p_s_val, 2),
        "price_to_book": round_opt(p_b_val, 2),
        "price_to_tangible_book": round_opt(p_tbv_val, 2),
        "price_to_fcf": round_opt(p_fcf, 2),
        "gross_margin_pct": round_opt(info["grossMargins"] * 100.0, 2) if info.get("grossMargins") is not None else None,
        "operating_margin_pct": round_opt(info["operatingMargins"] * 100.0, 2) if info.get("operatingMargins") is not None else None,
        "roe_pct": roe_pct_val,
        "peer_earnings_distorted": True if peer_earnings_distorted else None,
    }


_ISSUER_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "holdings", "holding", "group",
    "co", "company", "ltd", "limited", "plc", "nv", "sa", "se", "ag", "ab", "asa",
    "kk", "spa", "oyj", "class", "cl", "series", "ser", "common", "stock",
    "ordinary", "shares", "adr", "ads", "a", "b", "c", "mandatory", "convertible", "preferred",
}

_NON_EQUITY_KEYWORDS = (
    "preferred", "convertible", "depositary", "mandatory", "series ", "notes", "debenture", "warrant",
)


def _is_non_equity_or_preferred(info: dict[str, Any]) -> bool:
    qt = str(info.get("quoteType") or "").strip().upper()
    if qt and qt != "EQUITY":
        return True
    name = " ".join([str(info.get("shortName") or ""), str(info.get("longName") or "")]).lower()
    return any(kw in name for kw in _NON_EQUITY_KEYWORDS)


def _normalize_domain(url: Any) -> str:
    raw = str(url or "").strip().lower()
    if not raw:
        return ""
    for prefix in ("https://", "http://"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    raw = raw.split("/", 1)[0].split(":", 1)[0].strip()
    if raw.startswith("www."):
        raw = raw[4:]
    return raw


def _normalize_phone_zip(info: dict[str, Any]) -> str:
    phone_digits = "".join(ch for ch in str(info.get("phone") or "") if ch.isdigit())
    zip_clean = str(info.get("zip") or "").strip().lower().replace(" ", "")
    if phone_digits and zip_clean:
        return f"{phone_digits}|{zip_clean}"
    return ""


def _normalize_issuer_name(info: dict[str, Any]) -> str:
    """Normalize shortName/longName by stripping punctuation, share-class, and corporate suffixes."""
    raw = str(info.get("shortName") or info.get("longName") or "").lower().strip()
    if not raw:
        return ""
    for ch in (",", ".", "&", "(", ")", "-", "/"):
        raw = raw.replace(ch, " ")
    tokens = [t for t in raw.split() if t and t not in _ISSUER_SUFFIXES]
    return " ".join(tokens)


def _issuer_identity(info: dict[str, Any]) -> tuple[str | None, str, set[str], str]:
    cik = str(info.get("cik") or "").strip()
    domains = {d for d in (_normalize_domain(info.get("website")), _normalize_domain(info.get("irWebsite"))) if d}
    return (cik or None, _normalize_issuer_name(info), domains, _normalize_phone_zip(info))


_SUBINDUSTRY_ANCHOR_PEERS: dict[str, list[str]] = {
    "COST": ["BJ", "WMT", "TGT", "KR"],
    "BJ": ["COST", "WMT", "TGT", "KR"],
    "WMT": ["COST", "TGT", "KR", "AMZN"],
    "TGT": ["WMT", "COST", "BJ", "KR"],
    "NVDA": ["AVGO", "AMD", "TSM", "QCOM"],
    "AMD": ["NVDA", "AVGO", "INTC", "TSM"],
    "AVGO": ["NVDA", "AMD", "QCOM", "TXN"],
}

_INDUSTRY_KEY_ANCHOR_PEERS: dict[str, list[str]] = {
    "discount-stores": ["COST", "BJ", "WMT", "TGT", "KR"],
    "semiconductors": ["NVDA", "AVGO", "AMD", "TSM", "QCOM"],
}


def check_quarterly_eps_anomalies(inc_df: pd.DataFrame | None, fx_rate: float = 1.0) -> dict[str, Any]:
    """Flag quarters where reported Diluted EPS diverges >25% from Net Income / Diluted Average Shares."""
    if inc_df is None or inc_df.empty:
        return {"eps_feed_anomaly_flag": False, "eps_feed_anomaly_note": None, "latest_diluted_shares": None}
    q_cols = sorted(list(inc_df.columns), key=lambda c: str(c), reverse=True)[:4]
    ni_name = next((n for n in ("Net Income Common Stockholders", "Net Income") if n in inc_df.index), None)
    eps_name = next((n for n in ("Diluted EPS", "Basic EPS") if n in inc_df.index), None)
    sh_name = next((n for n in ("Diluted Average Shares", "Basic Average Shares") if n in inc_df.index), None)

    latest_diluted_shares: float | None = None
    if sh_name:
        for col in q_cols:
            sh_raw = pd.to_numeric(inc_df.loc[sh_name, col], errors="coerce")
            if pd.notna(sh_raw) and math.isfinite(float(sh_raw)) and float(sh_raw) > 0.0:
                latest_diluted_shares = float(sh_raw)
                break

    if not (ni_name and eps_name and sh_name):
        return {"eps_feed_anomaly_flag": False, "eps_feed_anomaly_note": None, "latest_diluted_shares": latest_diluted_shares}

    anomalies: list[str] = []
    for col in q_cols:
        ni_raw = pd.to_numeric(inc_df.loc[ni_name, col], errors="coerce")
        eps_raw = pd.to_numeric(inc_df.loc[eps_name, col], errors="coerce")
        sh_raw = pd.to_numeric(inc_df.loc[sh_name, col], errors="coerce")
        if pd.notna(ni_raw) and pd.notna(eps_raw) and pd.notna(sh_raw):
            ni_v = float(ni_raw) * fx_rate
            rep_eps = float(eps_raw) * fx_rate
            sh_v = float(sh_raw)
            if ni_v > 0.0 and rep_eps > 0.0 and sh_v > 0.0:
                implied_eps = ni_v / sh_v
                if abs(rep_eps - implied_eps) / implied_eps > 0.25:
                    anomalies.append(
                        f"{str(col)[:10]} reported EPS=${rep_eps:.2f} vs implied=${implied_eps:.2f} (NetIncome/DilutedShares)"
                    )

    return {
        "eps_feed_anomaly_flag": len(anomalies) > 0,
        "eps_feed_anomaly_note": "; ".join(anomalies) if anomalies else None,
        "latest_diluted_shares": latest_diluted_shares,
    }


def compute_10y_fade_dcf(
    base_fcf: float,
    shares: float,
    net_debt: float,
    wacc_pct: float,
    base_growth_pct: float,
    terminal_growth_pct: float = 2.5,
) -> float | None:
    """10-Year Explicit Fade DCF: Y1-5 compound at base_growth_pct, Y6-10 linearly fade to terminal_growth_pct."""
    if base_fcf <= 0.0 or shares <= 0.0:
        return None
    w = wacc_pct / 100.0
    g0 = base_growth_pct / 100.0
    tg = terminal_growth_pct / 100.0
    if w <= tg:
        return None

    pv_fcf = 0.0
    fcf = float(base_fcf)
    for t in range(1, 11):
        if t <= 5:
            g_t = g0
        else:
            frac = (t - 5) / 5.0
            g_t = g0 - (g0 - tg) * frac
        fcf *= 1.0 + g_t
        pv_fcf += fcf / ((1.0 + w) ** t)

    tv = fcf * (1.0 + tg) / (w - tg)
    pv_tv = tv / ((1.0 + w) ** 10)
    equity_value = (pv_fcf + pv_tv) - net_debt
    return round_opt(equity_value / shares, 2)


def fetch_peer_multiples(
    ticker: str,
    peers: list[str] | None,
    target_fcf_override: float | None = None,
    target_gross_margin_pct: float | None = None,
    target_pe_override: float | None = None,
    force_none_target_pe: bool = False,
    target_ev_ebitda_override: float | None = None,
    force_none_target_ev_ebitda: bool = False,
    target_ev_sales_override: float | None = None,
    force_none_target_ev_sales: bool = False,
    target_rev_override: float | None = None,
    target_equity_override: float | None = None,
    target_tbv_override: float | None = None,
) -> dict[str, Any]:
    """Fetch valuation & profitability multiples for target and up to 5 peers, plus all & margin-aligned medians."""
    norm_target = ticker.strip().upper()
    clean_peers: list[str] = []
    seen = {norm_target}
    for p in peers or []:
        sym = str(p).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            clean_peers.append(sym)
        if len(clean_peers) >= 5:
            break

    target_info = get_yf_ticker(norm_target).info or {}
    if clean_peers:
        peer_source = "related_tickers"
    else:
        clean_peers = resolve_fallback_peers(norm_target, target_info, max_peers=5)
        peer_source = "industry_fallback"

    anchor_list = _SUBINDUSTRY_ANCHOR_PEERS.get(norm_target) or _INDUSTRY_KEY_ANCHOR_PEERS.get(
        str(target_info.get("industryKey") or "").strip().lower()
    )
    if anchor_list:
        merged_peers: list[str] = []
        seen_m = {norm_target}
        for sym in list(anchor_list) + clean_peers:
            s_up = str(sym).strip().upper()
            if s_up and s_up not in seen_m:
                seen_m.add(s_up)
                merged_peers.append(s_up)
            if len(merged_peers) >= 5:
                break
        clean_peers = merged_peers
        seen.update(clean_peers)
    target_row = _extract_peer_row(
        norm_target,
        target_info,
        fcf_override=target_fcf_override,
        pe_override=target_pe_override,
        force_none_pe=force_none_target_pe,
        ev_ebitda_override=target_ev_ebitda_override,
        force_none_ev_ebitda=force_none_target_ev_ebitda,
        ev_sales_override=target_ev_sales_override,
        force_none_ev_sales=force_none_target_ev_sales,
        rev_override=target_rev_override,
        equity_override=target_equity_override,
        tbv_override=target_tbv_override,
    )
    t_gm = target_gross_margin_pct if target_gross_margin_pct is not None else target_row.get("gross_margin_pct")

    seen_ciks: set[str] = set()
    seen_names: set[str] = set()
    seen_domains: set[str] = set()
    seen_phone_zips: set[str] = set()
    t_cik, t_name, t_domains, t_pz = _issuer_identity(target_info)
    if t_cik:
        seen_ciks.add(t_cik)
    if t_name:
        seen_names.add(t_name)
    seen_domains.update(t_domains)
    if t_pz:
        seen_phone_zips.add(t_pz)

    peer_rows: list[dict[str, Any]] = []
    excluded_outlier_peers: list[str] = []

    def _try_add_peer(sym: str) -> None:
        try:
            p_info = get_yf_ticker(sym).info or {}
            if _is_non_equity_or_preferred(p_info):
                return
            p_cik, p_name, p_domains, p_pz = _issuer_identity(p_info)
            if (
                (p_cik and p_cik in seen_ciks)
                or (p_name and p_name in seen_names)
                or bool(p_domains & seen_domains)
                or (p_pz and p_pz in seen_phone_zips)
            ):
                return
            if p_cik:
                seen_ciks.add(p_cik)
            if p_name:
                seen_names.add(p_name)
            seen_domains.update(p_domains)
            if p_pz:
                seen_phone_zips.add(p_pz)
            row = _extract_peer_row(sym, p_info)
            p_gm = row.get("gross_margin_pct")
            aligned = True if (t_gm is None or p_gm is None or abs(float(p_gm) - float(t_gm)) <= 25.0) else False
            row["margin_aligned"] = aligned
            if not aligned:
                excluded_outlier_peers.append(sym)
            peer_rows.append(row)
        except Exception:
            return

    for sym in clean_peers:
        _try_add_peer(sym)

    if len(peer_rows) < 3:
        fb_peers = resolve_fallback_peers(norm_target, target_info, max_peers=8)
        for fb_sym in fb_peers:
            if len(peer_rows) >= 5:
                break
            if fb_sym in seen:
                continue
            seen.add(fb_sym)
            _try_add_peer(fb_sym)

    # Fallback to +-30pp gross-margin band if < 3 peers align at +-25pp
    if t_gm is not None and len([r for r in peer_rows if r.get("margin_aligned", True)]) < 3:
        excluded_outlier_peers = []
        for row in peer_rows:
            p_gm = row.get("gross_margin_pct")
            aligned = True if (p_gm is None or abs(float(p_gm) - float(t_gm)) <= 30.0) else False
            row["margin_aligned"] = aligned
            if not aligned:
                excluded_outlier_peers.append(row["ticker"])

    metric_keys = [
        "pe", "forward_pe", "ev_to_ebitda", "ev_to_sales",
        "price_to_sales", "price_to_book", "price_to_tangible_book",
        "price_to_fcf", "gross_margin_pct", "operating_margin_pct", "roe_pct",
    ]

    def _compute_medians(rows: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
        medians: dict[str, float] = {}
        vs_peer: dict[str, float] = {}
        for k in metric_keys:
            vals = [r[k] for r in rows if r.get(k) is not None and math.isfinite(r[k])]
            if vals:
                med = float(np.median(vals))
                medians[k] = round_opt(med, 2)  # type: ignore[assignment]
                t_val = target_row.get(k)
                if t_val is not None and abs(med) > 1e-6:
                    prem = (float(t_val) - med) / abs(med) * 100.0
                    vs_peer[k] = round_opt(prem, 2)  # type: ignore[assignment]
        return medians, vs_peer

    peer_medians, target_vs_peer_pct = _compute_medians(peer_rows)
    aligned_rows = [r for r in peer_rows if r.get("margin_aligned", True)]
    aligned_peer_medians, aligned_target_vs_peer_pct = _compute_medians(aligned_rows)

    return {
        "target": {k: v for k, v in target_row.items() if v is not None},
        "peers": [{k: v for k, v in r.items() if v is not None} for r in peer_rows],
        "peer_source": peer_source,
        "peer_medians": peer_medians,
        "target_vs_peer_pct": target_vs_peer_pct,
        "aligned_peers": [r["ticker"] for r in aligned_rows if r["ticker"] != norm_target],
        "aligned_peer_medians": aligned_peer_medians,
        "aligned_target_vs_peer_pct": aligned_target_vs_peer_pct,
        "excluded_outlier_peers": excluded_outlier_peers,
        "target_ebitda_basis": "gaap_4q_sum",
        "peer_ebitda_basis": "yfinance_info_ttm",
    }


def compute_valuation(
    ticker: str,
    peers: list[str] | None = None,
    risk_free_rate_pct: float | None = None,
    beta: float | None = None,
    beta_r2: float | None = None,
    extra_net_debt: float = 0.0,
    forward_capex_pct: float | None = None,
) -> dict[str, Any]:
    """Orchestrate WACC, Bear/Base/Bull DCF, Reverse-DCF, and Peer Multiples (300s TTL cache)."""
    norm = ticker.strip().upper()
    if not norm:
        raise ValueError("ticker is required")

    peer_tuple = tuple(sorted({str(p).strip().upper() for p in (peers or []) if str(p).strip()}))
    cache_key = (
        "valuation",
        norm,
        peer_tuple,
        round_opt(risk_free_rate_pct, 2),
        round_opt(beta, 2),
        round_opt(beta_r2, 3),
        round_opt(extra_net_debt, 0),
        round_opt(forward_capex_pct, 4),
    )
    hit, cached = ttl_cache_get(cache_key)
    if hit:
        return cached

    t_obj = get_yf_ticker(norm)
    info = t_obj.info or {}
    if risk_free_rate_pct is not None:
        rf = float(risk_free_rate_pct)
        rf_source = "explicit"
    else:
        rf, rf_source = fetch_yf_10y_treasury_yield_pct()

    beta_used, beta_raw, beta_source = select_wacc_beta(
        info.get("beta"),
        daily_beta=beta,
        daily_r2=beta_r2,
    )

    spot = info.get("currentPrice") or info.get("regularMarketPrice")
    mcap = info.get("marketCap")
    fin_ccy, trade_ccy, fx_rate = _resolve_currency_pair(info)

    def _scale(v: float | None) -> float | None:
        return (float(v) * fx_rate) if v is not None else None

    total_debt = float(info.get("totalDebt") or 0.0) * fx_rate
    total_cash = float(info.get("totalCash") or 0.0) * fx_rate
    info_net_debt = total_debt - total_cash
    extra_nd = float(extra_net_debt) if (extra_net_debt and math.isfinite(float(extra_net_debt))) else 0.0
    net_debt_used = info_net_debt + extra_nd
    shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")

    bs_df = getattr(t_obj, "quarterly_balance_sheet", None)
    if bs_df is None or (hasattr(bs_df, "empty") and bs_df.empty):
        bs_df = getattr(t_obj, "balance_sheet", None)
    bs_nd = extract_balance_sheet_net_debt(bs_df)
    for k in ("balance_sheet_total_debt", "balance_sheet_cash", "balance_sheet_net_debt"):
        bs_nd[k] = _scale(bs_nd[k])
    net_debt_lease_delta = (
        (info_net_debt - bs_nd["balance_sheet_net_debt"])
        if bs_nd["balance_sheet_net_debt"] is not None
        else None
    )

    q_inc_df = getattr(t_obj, "quarterly_income_stmt", None)
    inc_margins = compute_ttm_margins_from_income(q_inc_df)
    quarterly_non_op_gaps = extract_quarterly_non_op_gaps(q_inc_df, fx_rate=fx_rate)
    for k in (
        "gaap_ttm_revenue",
        "gaap_ttm_gross_profit",
        "gaap_ttm_operating_income",
        "gaap_ttm_net_income",
        "gaap_ttm_pretax_income",
        "gaap_ttm_ebitda",
    ):
        inc_margins[k] = _scale(inc_margins[k])

    tax_rate = 0.21
    cf_ttm = compute_ttm_fcf_from_cashflow(getattr(t_obj, "quarterly_cashflow", None))
    for k in (
        "gaap_ttm_fcf",
        "sbc_adjusted_fcf",
        "ttm_sbc",
        "ttm_operating_cashflow",
        "ttm_capex",
        "last_q_capex",
        "ttm_common_issuance",
        "ttm_preferred_issuance",
        "ttm_stock_issuance",
        "ttm_stock_repurchase",
        "ttm_debt_issuance",
    ):
        cf_ttm[k] = _scale(cf_ttm[k])

    ttm_common_issuance = cf_ttm.get("ttm_common_issuance")
    ttm_preferred_issuance = cf_ttm.get("ttm_preferred_issuance")
    ttm_stock_issuance = cf_ttm.get("ttm_stock_issuance")
    ttm_stock_repurchase = cf_ttm.get("ttm_stock_repurchase")
    ttm_debt_issuance = cf_ttm.get("ttm_debt_issuance")
    last_q_capex = cf_ttm.get("last_q_capex")
    qoq_capex_growth_pct = cf_ttm.get("qoq_capex_growth_pct")
    net_equity_issuance: float | None = None
    ttm_capital_stock_issuance = cf_ttm.get("ttm_capital_stock_issuance")
    common_issuance_nonzero_qs = cf_ttm.get("common_issuance_nonzero_qs") or 0
    zero_buyback_quarters = cf_ttm.get("zero_buyback_quarters") or []

    bs_sig = extract_bs_equity_issuance_signals(bs_df)
    preferred_stock_bs = _scale(bs_sig["preferred_stock_bs"])
    preferred_stock_bs_4q_delta = _scale(bs_sig["preferred_stock_bs_4q_delta"])
    gross_common_apic_4q_delta = _scale(bs_sig["common_apic_4q_delta_gross"])
    common_apic_4q_delta_ex_sbc: float | None = None
    if gross_common_apic_4q_delta is not None:
        common_apic_4q_delta_ex_sbc = max(0.0, gross_common_apic_4q_delta - float(cf_ttm["ttm_sbc"] or 0.0))
    common_apic_4q_delta = common_apic_4q_delta_ex_sbc

    preferred_issuance_source: str | None = None
    if (
        (ttm_preferred_issuance or 0.0) == 0.0
        and preferred_stock_bs_4q_delta is not None
        and preferred_stock_bs_4q_delta > 0.0
    ):
        ttm_preferred_issuance = round(float(preferred_stock_bs_4q_delta), 2)
        preferred_issuance_source = "balance_sheet_4q_delta"
        if ttm_common_issuance is not None or ttm_capital_stock_issuance is not None or ttm_stock_issuance is not None:
            ttm_stock_issuance = max(
                float(ttm_capital_stock_issuance or 0.0),
                float(ttm_common_issuance or 0.0) + float(ttm_preferred_issuance),
                float(ttm_stock_issuance or 0.0),
            )
        else:
            ttm_stock_issuance = float(ttm_preferred_issuance)

    # Detect if cash-flow common stock issuance is truncated (e.g. only 1 quarter captured despite large BS APIC increase)
    t_comm = float(ttm_common_issuance or 0.0)
    common_issuance_truncated = bool(
        common_issuance_nonzero_qs <= 1
        and (
            (common_apic_4q_delta_ex_sbc is not None and common_apic_4q_delta_ex_sbc > max(t_comm, 1.0))
            or (gross_common_apic_4q_delta is not None and gross_common_apic_4q_delta > 1.5 * max(t_comm, 1.0))
        )
    )

    common_issuance_audit_note: str | None = None
    if common_issuance_truncated:
        gross_str = f"${gross_common_apic_4q_delta/1e9:.2f}B" if gross_common_apic_4q_delta else "N/A"
        ex_sbc_str = f"${common_apic_4q_delta_ex_sbc/1e9:.2f}B" if common_apic_4q_delta_ex_sbc else "N/A"
        comm_str = f"${t_comm/1e9:.2f}B"
        pref_str = f"${float(ttm_preferred_issuance or 0.0)/1e9:.2f}B"
        sub_str = f"${(t_comm + float(ttm_preferred_issuance or 0.0))/1e9:.2f}B"
        common_issuance_audit_note = (
            f"AUTOMATED CASH-FLOW FEED IS INCOMPLETE (captured only {common_issuance_nonzero_qs}Q common={comm_str} "
            f"+ BS preferred delta={pref_str} = {sub_str} partial subtotal). "
            f"Balance Sheet Common+APIC jumped +{gross_str} gross (+{ex_sbc_str} ex-SBC), which is NET of RSU tax withholdings "
            f"and share retirements — so gross common issuance is typically HIGHER than the ex-SBC APIC delta. "
            f"Reconcile and SUM all documented YTD common/ATM/private-placement + preferred tranches from filings rather than citing the partial subtotal as total TTM issuance."
        )

    equity_issuance_audit_warning = bool(
        common_issuance_truncated
        or (common_apic_4q_delta is not None and common_apic_4q_delta > 1.5 * max(t_comm, 1.0))
        or (
            preferred_stock_bs is not None
            and preferred_stock_bs > 0.0
            and preferred_issuance_source == "balance_sheet_4q_delta"
        )
    )

    if ttm_stock_issuance is not None or ttm_stock_repurchase is not None:
        net_equity_issuance = round((ttm_stock_issuance or 0.0) - (ttm_stock_repurchase or 0.0), 2)
    active_equity_dilution_flag = bool(
        ttm_stock_issuance is not None
        and ttm_stock_issuance > 0.0
        and mcap
        and float(mcap) > 0.0
        and net_equity_issuance is not None
        and net_equity_issuance > 0.01 * float(mcap)
    )
    ttm_interest = extract_ttm_interest_expense(t_obj) * fx_rate
    yf_info_fcf = _scale(info.get("freeCashflow"))
    if cf_ttm["gaap_ttm_fcf"] is not None:
        levered_fcf = cf_ttm["gaap_ttm_fcf"]
        fcf_source = "quarterly_cashflow_4q"
    else:
        levered_fcf = yf_info_fcf
        fcf_source = "info_fallback"

    fcff_ttm: float | None = None
    if levered_fcf is not None and math.isfinite(float(levered_fcf)):
        fcff_ttm = float(levered_fcf) + abs(ttm_interest) * (1.0 - tax_rate)

    raw_p_fcf_gaap = (float(mcap) / float(levered_fcf)) if (mcap and levered_fcf and float(levered_fcf) > 0) else None
    p_fcf_gaap = raw_p_fcf_gaap if (raw_p_fcf_gaap is not None and 0.0 < raw_p_fcf_gaap <= 200.0) else None
    sbc_adj = cf_ttm["sbc_adjusted_fcf"]
    raw_p_fcf_sbc = (float(mcap) / float(sbc_adj)) if (mcap and sbc_adj and float(sbc_adj) > 0) else None
    p_fcf_sbc_adj = raw_p_fcf_sbc if (raw_p_fcf_sbc is not None and 0.0 < raw_p_fcf_sbc <= 200.0) else None

    rev_growth = info.get("revenueGrowth")
    if rev_growth is not None and math.isfinite(float(rev_growth)):
        fcf_growth_pct = max(2.0, min(25.0, float(rev_growth) * 100.0))
    else:
        fcf_growth_pct = 8.0

    wacc_info = compute_wacc(
        risk_free_pct=rf,
        beta=beta_used,
        market_cap=mcap,
        total_debt=total_debt,
        interest_expense=ttm_interest if ttm_interest > 0 else None,
        tax_rate=tax_rate,
    )
    wacc_info["beta_raw"] = round_opt(beta_raw, 2)
    wacc_info["beta_blume"] = round_opt(beta_used, 2)
    wacc_info["beta_source"] = beta_source
    wacc_info["rf_source"] = rf_source
    wacc_info["risk_free_source"] = rf_source
    wacc_pct = float(wacc_info["wacc_pct"])

    dcf_info = compute_dcf_matrix(
        base_fcf=fcff_ttm,
        shares=shares,
        net_debt=net_debt_used,
        wacc_pct=wacc_pct,
        fcf_growth_pct=fcf_growth_pct,
        current_price=float(spot) if spot is not None else None,
    )
    reverse_cagr = compute_reverse_dcf(
        target_price=float(spot) if spot is not None else None,
        base_fcf=fcff_ttm,
        shares=shares,
        net_debt=net_debt_used,
        wacc_pct=wacc_pct,
        years=5,
    )
    reverse_cagr_10y: float | None = None
    if reverse_cagr is None:
        reverse_cagr_10y = compute_reverse_dcf(
            target_price=float(spot) if spot is not None else None,
            base_fcf=fcff_ttm,
            shares=shares,
            net_debt=net_debt_used,
            wacc_pct=wacc_pct,
            years=10,
        )

    gaap_ttm_ni = inc_margins["gaap_ttm_net_income"]
    force_none_pe = False
    pe_status: str | None = None
    gaap_ttm_pe: float | None = None
    if gaap_ttm_ni is not None and float(gaap_ttm_ni) <= 1e-6:
        force_none_pe = True
        pe_status = "N/A (negative or near-zero TTM GAAP net income)"
    elif mcap and gaap_ttm_ni and float(gaap_ttm_ni) > 1e-6:
        raw_pe = float(mcap) / float(gaap_ttm_ni)
        if raw_pe > 1000.0:
            force_none_pe = True
            pe_status = "NM (>1000x)"
        else:
            gaap_ttm_pe = raw_pe
    yf_info_pe = info.get("trailingPE")

    sector = str(info.get("sector") or "").strip()
    is_financial_sector = sector.lower() in {"financial services", "financials", "financial"}

    reconciled_ev = (
        (float(mcap) + info_net_debt + float(preferred_stock_bs or 0.0))
        if (mcap and float(mcap) > 0)
        else None
    )
    if fx_rate != 1.0:
        ev_val = reconciled_ev if (reconciled_ev is not None and reconciled_ev > 0.0) else None
    else:
        yf_ev = info.get("enterpriseValue")
        yf_ev_valid = (
            yf_ev is not None
            and math.isfinite(float(yf_ev))
            and float(yf_ev) > 0.0
        )
        if (
            reconciled_ev is not None
            and reconciled_ev > 0.0
            and (total_debt > 0.0 or total_cash > 0.0)
        ):
            if not yf_ev_valid or abs(float(yf_ev) - reconciled_ev) / reconciled_ev > 0.015:
                ev_val = reconciled_ev
            else:
                ev_val = float(yf_ev)
        elif yf_ev_valid:
            ev_val = float(yf_ev)
        else:
            ev_val = reconciled_ev
    gaap_ttm_ebitda = inc_margins["gaap_ttm_ebitda"]
    force_none_ev_ebitda = gaap_ttm_ebitda is not None and float(gaap_ttm_ebitda) <= 0.0
    gaap_ttm_ev_ebitda = (
        (float(ev_val) / float(gaap_ttm_ebitda))
        if (ev_val and float(ev_val) > 0 and gaap_ttm_ebitda and float(gaap_ttm_ebitda) > 0)
        else None
    )
    pro_forma_ev_ebitda: float | None = None
    if (
        extra_nd != 0.0
        and ev_val is not None
        and (float(ev_val) + extra_nd) > 0.0
        and gaap_ttm_ebitda is not None
        and float(gaap_ttm_ebitda) > 0.0
    ):
        pro_forma_ev_ebitda = (float(ev_val) + extra_nd) / float(gaap_ttm_ebitda)
    yf_info_ev_ebitda = info.get("enterpriseToEbitda")

    net_cash: float | None = round_opt(-info_net_debt, 2) if info_net_debt < 0.0 else None
    info_net_debt_out: float | None = info_net_debt
    bs_net_debt_out: float | None = bs_nd["balance_sheet_net_debt"]
    force_none_ev_sales = False

    if is_financial_sector:
        ev_val = None
        gaap_ttm_ev_ebitda = None
        pro_forma_ev_ebitda = None
        net_cash = None
        info_net_debt_out = None
        bs_net_debt_out = None
        force_none_ev_ebitda = True
        force_none_ev_sales = True

    tbv = _scale(_sum_ttm_row(bs_df, ["Tangible Book Value"], max_quarters=1))
    st_eq = _scale(_sum_ttm_row(bs_df, ["Stockholders Equity", "Common Stock Equity"], max_quarters=1))
    cash_and_equivalents = _scale(_sum_ttm_row(bs_df, ["Cash And Cash Equivalents"], max_quarters=1))

    liquidity_composition_warning = False
    short_term_investments: float | None = None
    st_investments_pct_of_cash: float | None = None
    pure_cash_net_debt: float | None = None
    if not is_financial_sector and cash_and_equivalents is not None and total_cash > 0.0:
        short_term_investments = max(0.0, total_cash - cash_and_equivalents)
        st_investments_pct_of_cash = round(short_term_investments / total_cash * 100.0, 1)
        pure_cash_net_debt = round(total_debt - cash_and_equivalents, 2)
        if short_term_investments / total_cash > 0.50:
            liquidity_composition_warning = True

    gaap_ttm_op_inc = inc_margins["gaap_ttm_operating_income"]
    gaap_ttm_rev = inc_margins["gaap_ttm_revenue"]

    distortion_reasons: list[str] = []
    if (
        gaap_ttm_ni is not None
        and gaap_ttm_op_inc is not None
        and float(gaap_ttm_ni) > 0.0
        and float(gaap_ttm_op_inc) > 0.0
        and float(gaap_ttm_ni) > 1.25 * float(gaap_ttm_op_inc)
    ):
        distortion_reasons.append(
            f"GAAP TTM net income ({gaap_ttm_ni:,.0f}) > 1.25x operating income ({gaap_ttm_op_inc:,.0f})"
        )
    if (
        gaap_ttm_ev_ebitda is not None
        and yf_info_ev_ebitda is not None
        and float(gaap_ttm_ev_ebitda) > 0.0
        and 0.0 < float(yf_info_ev_ebitda) < 200.0
        and gaap_ttm_ni is not None
        and float(gaap_ttm_ni) > 0.0
        and abs(float(gaap_ttm_ev_ebitda) - float(yf_info_ev_ebitda)) / float(yf_info_ev_ebitda) > 0.25
    ):
        distortion_reasons.append(
            f"GAAP TTM EV/EBITDA ({gaap_ttm_ev_ebitda:.2f}x) diverges >25% from normalized Yahoo EV/EBITDA ({float(yf_info_ev_ebitda):.2f}x)"
        )
    earnings_distortion_flag = len(distortion_reasons) > 0
    earnings_distortion_reason = "; ".join(distortion_reasons) if earnings_distortion_flag else None

    peer_ev_ebitda_override = gaap_ttm_ev_ebitda
    if (
        not is_financial_sector
        and earnings_distortion_flag
        and yf_info_ev_ebitda is not None
        and 0.0 < float(yf_info_ev_ebitda) < 200.0
    ):
        peer_ev_ebitda_override = float(yf_info_ev_ebitda)

    capex_cycle_flag = False
    ttm_capex = cf_ttm["ttm_capex"]
    ttm_ocf = cf_ttm["ttm_operating_cashflow"]
    capex_to_revenue_pct: float | None = None
    normalized_mid_cycle_fcff: float | None = None
    two_stage_capex_dcf_base: float | None = None
    normalized_capex_dcf_base: float | None = None
    two_stage_capex_assumptions: str | None = None
    if (
        gaap_ttm_rev is not None
        and float(gaap_ttm_rev) > 0.0
        and ttm_capex is not None
        and (float(ttm_capex) / float(gaap_ttm_rev)) > 0.15
        and cf_ttm["gaap_ttm_fcf"] is not None
        and gaap_ttm_op_inc is not None
        and float(gaap_ttm_op_inc) > 0.0
        and float(cf_ttm["gaap_ttm_fcf"]) < 0.50 * float(gaap_ttm_op_inc)
    ):
        capex_cycle_flag = True
        capex_to_revenue_pct = round_opt(float(ttm_capex) / float(gaap_ttm_rev) * 100.0, 2)
        if ttm_ocf is not None and fcff_ttm is not None and shares and float(shares) > 0.0:
            ocf_margin = float(ttm_ocf) / float(gaap_ttm_rev)
            curr_capex_pct = float(ttm_capex) / float(gaap_ttm_rev)
            base_growth = fcf_growth_pct / 100.0
            g1 = min(base_growth, 0.16) if float(gaap_ttm_rev) >= 100e9 else min(base_growth, 0.20)

            run_rate_capex_pct = (
                min((float(last_q_capex) * 4.0) / float(gaap_ttm_rev), 0.45)
                if (last_q_capex is not None and float(last_q_capex) * 4.0 > float(ttm_capex))
                else curr_capex_pct
            )
            if (
                forward_capex_pct is not None
                and math.isfinite(float(forward_capex_pct))
                and 0.05 <= float(forward_capex_pct) <= 0.65
            ):
                y1_capex_pct = float(forward_capex_pct)
            else:
                y1_capex_pct = min(max(curr_capex_pct, run_rate_capex_pct / (1.0 + g1)), 0.45)

            steady_capex_pct = min(y1_capex_pct, 0.20)
            y2_capex_pct = max(y1_capex_pct * 0.92, steady_capex_pct)
            taper_ratio = steady_capex_pct / y1_capex_pct if y1_capex_pct > 0.0 else 1.0
            g2 = max(0.06, min(g1 * taper_ratio, 0.12))
            tg = 0.025
            w = max(tg + 0.0025, wacc_pct / 100.0)
            interest_at = abs(ttm_interest) * (1.0 - tax_rate)

            rev_t = float(gaap_ttm_rev)
            pv_fcff = 0.0
            fcff_y5 = float(fcff_ttm)
            y1_implied_capex = float(ttm_capex)
            for yr in range(1, 6):
                if yr <= 2:
                    rev_t *= 1.0 + g1
                    c_pct = y1_capex_pct if yr == 1 else y2_capex_pct
                    if yr == 1:
                        y1_implied_capex = rev_t * c_pct
                else:
                    rev_t *= 1.0 + g2
                    c_pct = min(y1_capex_pct, y2_capex_pct - (y2_capex_pct - steady_capex_pct) * ((yr - 2) / 3.0))
                fcff_y = rev_t * (ocf_margin - c_pct) + interest_at
                pv_fcff += fcff_y / ((1.0 + w) ** yr)
                if yr == 5:
                    fcff_y5 = fcff_y

            if fcff_y5 > 0.0:
                pv_tv = (fcff_y5 * (1.0 + tg) / (w - tg)) / ((1.0 + w) ** 5)
                two_stage_ps = ((pv_fcff + pv_tv) - net_debt_used) / float(shares)
                two_stage_capex_dcf_base = round_opt(two_stage_ps, 2)
                normalized_capex_dcf_base = two_stage_capex_dcf_base
                normalized_mid_cycle_fcff = fcff_y5
                two_stage_capex_assumptions = (
                    f"Y1 Capex={y1_capex_pct*100:.1f}% rev (${y1_implied_capex/1e9:.1f}B), "
                    f"Y2={y2_capex_pct*100:.1f}% rev (g1={g1*100:.1f}% rev growth); "
                    f"Y3-5 smooth taper to Y5={steady_capex_pct*100:.1f}% rev (g2={g2*100:.1f}% rev growth); 2.5% terminal growth"
                )

    dcf_10y_fade_base: float | None = None
    dcf_10y_fade_assumptions: str | None = None
    raw_roe = info.get("returnOnEquity")
    roe_pct_val = (float(raw_roe) * 100.0) if (raw_roe is not None and math.isfinite(float(raw_roe))) else None
    if (
        not is_financial_sector
        and not capex_cycle_flag
        and fcff_ttm is not None
        and float(fcff_ttm) > 0.0
        and roe_pct_val is not None
        and roe_pct_val >= 20.0
        and (fcf_growth_pct / 100.0) >= 0.06
        and (wacc_pct / 100.0) > 0.025
        and shares
        and float(shares) > 0.0
    ):
        dcf_10y_fade_base = compute_10y_fade_dcf(
            float(fcff_ttm),
            float(shares),
            net_debt_used,
            wacc_pct,
            fcf_growth_pct,
            terminal_growth_pct=2.5,
        )
        if dcf_10y_fade_base is not None:
            dcf_10y_fade_assumptions = (
                f"High-ROIC compounder (ROE={roe_pct_val:.1f}%): Y1-5 FCFF growth={fcf_growth_pct:.1f}%, "
                f"Y6-10 linear fade to 2.5% terminal growth; WACC={wacc_pct:.2f}%"
            )

    gaap_ttm_ev_sales = (
        (float(ev_val) / float(gaap_ttm_rev))
        if (not is_financial_sector and ev_val and float(ev_val) > 0 and gaap_ttm_rev and float(gaap_ttm_rev) > 0)
        else None
    )
    raw_yf_ev_sales = info.get("enterpriseToRevenue")
    yf_info_ev_sales: float | None = None
    if (
        gaap_ttm_ev_sales is not None
        and raw_yf_ev_sales is not None
        and math.isfinite(float(raw_yf_ev_sales))
        and float(raw_yf_ev_sales) > 0.0
        and abs(gaap_ttm_ev_sales - float(raw_yf_ev_sales)) / float(raw_yf_ev_sales) > 0.10
    ):
        yf_info_ev_sales = float(raw_yf_ev_sales)

    eps_check = check_quarterly_eps_anomalies(q_inc_df, fx_rate=fx_rate)
    eps_feed_anomaly_flag = bool(eps_check["eps_feed_anomaly_flag"])
    eps_feed_anomaly_note = eps_check["eps_feed_anomaly_note"]
    reconciled_ttm_eps: float | None = None
    dil_sh = eps_check["latest_diluted_shares"] or shares
    if eps_feed_anomaly_flag and gaap_ttm_ni is not None and dil_sh and float(dil_sh) > 0.0:
        reconciled_ttm_eps = round_opt(float(gaap_ttm_ni) / float(dil_sh), 2)

    peer_info = fetch_peer_multiples(
        norm,
        peers,
        target_fcf_override=levered_fcf,
        target_gross_margin_pct=inc_margins["gaap_gross_margin_pct"],
        target_pe_override=gaap_ttm_pe,
        force_none_target_pe=force_none_pe,
        target_ev_ebitda_override=peer_ev_ebitda_override,
        force_none_target_ev_ebitda=force_none_ev_ebitda,
        target_ev_sales_override=gaap_ttm_ev_sales,
        force_none_target_ev_sales=force_none_ev_sales,
        target_rev_override=inc_margins["gaap_ttm_revenue"],
        target_equity_override=st_eq,
        target_tbv_override=tbv,
    )
    target_row = peer_info.get("target", {})
    if earnings_distortion_flag and isinstance(target_row, dict):
        target_row["roe_distorted"] = True
        peer_info["target"] = target_row

    out: dict[str, Any] = {
        "ticker": norm,
        "source": "yfinance",
        "financial_currency": fin_ccy,
        "trading_currency": trade_ccy,
        "fx_rate_applied": round(fx_rate, 6),
        "is_financial_sector": is_financial_sector,
        "current_price": round_opt(spot, 2),
        "fcf_source": fcf_source,
        "gaap_ttm_fcf": round_opt(cf_ttm["gaap_ttm_fcf"], 0),
        "fcff_ttm": round_opt(fcff_ttm, 0),
        "sbc_adjusted_fcf": round_opt(cf_ttm["sbc_adjusted_fcf"], 0),
        "gaap_fcf_to_ni_pct": (
            round(float(cf_ttm["gaap_ttm_fcf"]) / float(gaap_ttm_ni) * 100.0, 1)
            if (cf_ttm["gaap_ttm_fcf"] is not None and gaap_ttm_ni is not None and float(gaap_ttm_ni) > 0.0)
            else None
        ),
        "sbc_adj_fcf_to_ni_pct": (
            round(float(cf_ttm["sbc_adjusted_fcf"]) / float(gaap_ttm_ni) * 100.0, 1)
            if (cf_ttm["sbc_adjusted_fcf"] is not None and gaap_ttm_ni is not None and float(gaap_ttm_ni) > 0.0)
            else None
        ),
        "ttm_sbc": round_opt(cf_ttm["ttm_sbc"], 0),
        "ttm_common_issuance": round_opt(ttm_common_issuance, 0),
        "ttm_preferred_issuance": round_opt(ttm_preferred_issuance, 0),
        "ttm_stock_issuance": round_opt(ttm_stock_issuance, 0),
        "ttm_stock_repurchase": round_opt(ttm_stock_repurchase, 0),
        "net_equity_issuance": round_opt(net_equity_issuance, 0),
        "ttm_debt_issuance": round_opt(ttm_debt_issuance, 0),
        "active_equity_dilution_flag": active_equity_dilution_flag,
        "preferred_issuance_source": preferred_issuance_source,
        "preferred_stock_bs": round_opt(preferred_stock_bs, 0) if (preferred_stock_bs or 0.0) > 0.0 else None,
        "preferred_stock_bs_4q_delta": round_opt(preferred_stock_bs_4q_delta, 0) if (preferred_stock_bs_4q_delta or 0.0) > 0.0 else None,
        "gross_common_apic_4q_delta": round_opt(gross_common_apic_4q_delta, 0) if (gross_common_apic_4q_delta or 0.0) > 0.0 else None,
        "common_apic_4q_delta_ex_sbc": round_opt(common_apic_4q_delta_ex_sbc, 0) if (common_apic_4q_delta_ex_sbc or 0.0) > 0.0 else None,
        "common_apic_4q_delta": round_opt(common_apic_4q_delta, 0) if (common_apic_4q_delta or 0.0) > 0.0 else None,
        "common_issuance_nonzero_qs": common_issuance_nonzero_qs,
        "common_issuance_truncated": True if common_issuance_truncated else None,
        "issuance_feed_incomplete": True if common_issuance_truncated else None,
        "common_issuance_audit_note": common_issuance_audit_note,
        "equity_issuance_audit_warning": True if equity_issuance_audit_warning else None,
        "zero_buyback_quarters": zero_buyback_quarters if zero_buyback_quarters else None,
        "last_q_capex": round_opt(last_q_capex, 0),
        "qoq_capex_growth_pct": qoq_capex_growth_pct,
        "quarterly_non_op_gaps": quarterly_non_op_gaps if quarterly_non_op_gaps else None,
        "ttm_interest_expense": round_opt(ttm_interest, 0),
        "yf_info_fcf": round_opt(yf_info_fcf, 0),
        "p_fcf_gaap": round_opt(p_fcf_gaap, 2),
        "p_fcf_sbc_adj": round_opt(p_fcf_sbc_adj, 2),
        "price_to_sales": target_row.get("price_to_sales"),
        "price_to_book": target_row.get("price_to_book"),
        "price_to_tangible_book": target_row.get("price_to_tangible_book"),
        "gaap_ttm_revenue": round_opt(inc_margins["gaap_ttm_revenue"], 0),
        "gaap_ttm_gross_profit": round_opt(inc_margins["gaap_ttm_gross_profit"], 0),
        "gaap_ttm_operating_income": round_opt(gaap_ttm_op_inc, 0),
        "gaap_ttm_net_income": round_opt(gaap_ttm_ni, 0),
        "gaap_ttm_pretax_income": round_opt(inc_margins["gaap_ttm_pretax_income"], 0),
        "gaap_ttm_pretax_margin": round_opt(inc_margins["gaap_ttm_pretax_margin"], 2),
        "gaap_ttm_pe": round_opt(gaap_ttm_pe, 2),
        "pe_status": pe_status,
        "yf_info_pe": round_opt(yf_info_pe, 2),
        "gaap_ttm_ebitda": round_opt(gaap_ttm_ebitda, 0),
        "gaap_ttm_ev_ebitda": round_opt(gaap_ttm_ev_ebitda, 2),
        "pro_forma_ev_ebitda": round_opt(pro_forma_ev_ebitda, 2),
        "yf_info_ev_ebitda": round_opt(yf_info_ev_ebitda, 2),
        "yf_info_ev_sales": round_opt(yf_info_ev_sales, 2),
        "eps_feed_anomaly_flag": True if eps_feed_anomaly_flag else None,
        "eps_feed_anomaly_note": eps_feed_anomaly_note,
        "reconciled_ttm_eps": reconciled_ttm_eps,
        "earnings_distortion_flag": earnings_distortion_flag,
        "earnings_distortion_reason": earnings_distortion_reason,
        "roe_distorted": True if earnings_distortion_flag else None,
        "capex_cycle_flag": capex_cycle_flag,
        "ttm_capex": round_opt(ttm_capex, 2) if capex_cycle_flag else None,
        "capex_to_revenue_pct": capex_to_revenue_pct,
        "normalized_mid_cycle_fcff": round_opt(normalized_mid_cycle_fcff, 0),
        "two_stage_capex_dcf_base": two_stage_capex_dcf_base,
        "normalized_capex_dcf_base": round_opt(normalized_capex_dcf_base, 2),
        "two_stage_capex_assumptions": two_stage_capex_assumptions,
        "liquidity_composition_warning": True if liquidity_composition_warning else None,
        "cash_and_equivalents": round_opt(cash_and_equivalents, 0) if liquidity_composition_warning else None,
        "short_term_investments": round_opt(short_term_investments, 0) if liquidity_composition_warning else None,
        "st_investments_pct_of_cash": st_investments_pct_of_cash if liquidity_composition_warning else None,
        "pure_cash_net_debt": round_opt(pure_cash_net_debt, 0) if liquidity_composition_warning else None,
        "enterprise_value": round_opt(ev_val, 0),
        "gaap_gross_margin_pct": round_opt(inc_margins["gaap_gross_margin_pct"], 2),
        "gaap_operating_margin_pct": round_opt(inc_margins["gaap_operating_margin_pct"], 2),
        "info_net_debt": round_opt(info_net_debt_out, 0),
        "net_cash": net_cash,
        "balance_sheet_total_debt": round_opt(bs_nd["balance_sheet_total_debt"], 0),
        "balance_sheet_cash": round_opt(bs_nd["balance_sheet_cash"], 0),
        "balance_sheet_net_debt": round_opt(bs_net_debt_out, 0),
        "net_debt_lease_delta": round_opt(net_debt_lease_delta, 0),
        "pro_forma_extra_net_debt": round_opt(extra_nd, 0) if extra_nd != 0.0 else None,
        "net_debt_used": round_opt(net_debt_used, 0),
        "wacc": wacc_info,
        "dcf": dcf_info,
        "dcf_10y_fade_base": dcf_10y_fade_base,
        "dcf_10y_fade_assumptions": dcf_10y_fade_assumptions,
        "reverse_dcf_implied_cagr_pct": reverse_cagr,
        "reverse_dcf_10y_implied_cagr_pct": reverse_cagr_10y,
        "peer_multiples": peer_info,
    }
    res = {k: v for k, v in out.items() if v is not None}
    ttl_cache_set(cache_key, res)
    return res
