"""Options implied volatility, IV/GARCH ratio, skew, and straddle implied move."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from data import get_yf_ticker, round_opt, ttl_cache_get, ttl_cache_set


def _bs_implied_vol(
    price: float,
    spot: float,
    strike: float,
    t_years: float,
    rf: float,
    is_call: bool,
) -> float | None:
    """Solve Black-Scholes implied volatility (decimal) from option mid price via brentq."""
    if (
        price <= 0.0
        or spot <= 0.0
        or strike <= 0.0
        or t_years <= 0.0
        or not (math.isfinite(price) and math.isfinite(spot) and math.isfinite(strike) and math.isfinite(t_years))
    ):
        return None
    disc = math.exp(-rf * t_years)
    intrinsic = max(0.0, spot - strike * disc) if is_call else max(0.0, strike * disc - spot)
    if price <= intrinsic + 1e-4:
        return None
    sqrt_t = math.sqrt(t_years)

    def _bs_err(sigma: float) -> float:
        d1 = (math.log(spot / strike) + (rf + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t
        if is_call:
            model = spot * float(norm.cdf(d1)) - strike * disc * float(norm.cdf(d2))
        else:
            model = strike * disc * float(norm.cdf(-d2)) - spot * float(norm.cdf(-d1))
        return model - price

    try:
        f_lo = _bs_err(0.01)
        f_hi = _bs_err(5.0)
        if f_lo * f_hi > 0.0:
            return None
        iv = float(brentq(_bs_err, 0.01, 5.0, xtol=1e-5, maxiter=100))
        return iv if math.isfinite(iv) and 0.01 <= iv <= 5.0 else None
    except Exception:
        return None


def _bs_gamma(spot: float, strike: float, t_years: float, rf: float, sigma: float) -> float:
    """Compute Black-Scholes option gamma; return 0.0 on invalid inputs."""
    if (
        spot <= 0.0
        or strike <= 0.0
        or t_years <= 0.0
        or sigma <= 0.0
        or not (math.isfinite(spot) and math.isfinite(strike) and math.isfinite(t_years) and math.isfinite(sigma))
    ):
        return 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rf + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    val = float(norm.pdf(d1)) / (spot * sigma * sqrt_t)
    return val if math.isfinite(val) else 0.0


def compute_gex_profile(
    chains: list[tuple[pd.DataFrame, pd.DataFrame, int, str]],
    spot: float,
    rf: float = 0.045,
) -> dict[str, Any]:
    """Compute OI-based Dealer Gamma Exposure ($M per 1% move), walls, and gamma flip across front expiries."""
    if spot <= 0.0 or not math.isfinite(spot) or not chains:
        return {}

    contracts: list[tuple[float, float, float, float, bool]] = []
    expiries_included: list[str] = []
    lo_strike, hi_strike = 0.75 * spot, 1.25 * spot

    for calls_df, puts_df, dte, exp_str in chains:
        if dte < 1 or dte > 65:
            continue
        t_years = max(float(dte), 1.0) / 365.0
        added = False
        for df, is_call in ((calls_df, True), (puts_df, False)):
            if df is None or df.empty or "openInterest" not in df.columns:
                continue
            for _, row in df.iterrows():
                k_raw = pd.to_numeric(row.get("strike"), errors="coerce")
                oi_raw = pd.to_numeric(row.get("openInterest"), errors="coerce")
                if pd.isna(k_raw) or pd.isna(oi_raw):
                    continue
                k = float(k_raw)
                oi = float(oi_raw)
                if oi <= 0.0 or k < lo_strike or k > hi_strike:
                    continue
                sigma = _resolve_contract_iv(row, spot, t_years, rf, is_call)
                if sigma is None or sigma <= 0.0:
                    continue
                contracts.append((k, t_years, float(sigma), oi, is_call))
                added = True
        if added:
            expiries_included.append(exp_str)

    if not contracts:
        return {}

    def _net_gex_at(s: float) -> float:
        tot = 0.0
        s2_scale = 100.0 * (s ** 2) * 0.01 / 1e6
        for k, t_y, sig, oi, is_call in contracts:
            g = _bs_gamma(s, k, t_y, rf, sig)
            sign = 1.0 if is_call else -1.0
            tot += sign * oi * g * s2_scale
        return tot

    total_net_gex_m = 0.0
    call_gex_by_k: dict[float, float] = {}
    put_gex_by_k: dict[float, float] = {}
    s2_scale_spot = 100.0 * (spot ** 2) * 0.01 / 1e6

    for k, t_y, sig, oi, is_call in contracts:
        g = _bs_gamma(spot, k, t_y, rf, sig)
        gex_m = (1.0 if is_call else -1.0) * oi * g * s2_scale_spot
        total_net_gex_m += gex_m
        if is_call and k >= spot:
            call_gex_by_k[k] = call_gex_by_k.get(k, 0.0) + gex_m
        elif (not is_call) and k <= spot:
            put_gex_by_k[k] = put_gex_by_k.get(k, 0.0) + gex_m

    if total_net_gex_m > 0.0:
        gamma_regime = "positive_gamma"
    elif total_net_gex_m < 0.0:
        gamma_regime = "negative_gamma"
    else:
        gamma_regime = "neutral"

    call_wall: float | None = None
    call_wall_gex_m: float | None = None
    if call_gex_by_k:
        call_wall, call_wall_gex_m = max(call_gex_by_k.items(), key=lambda kv: kv[1])

    put_wall: float | None = None
    put_wall_gex_m: float | None = None
    if put_gex_by_k:
        put_wall, put_wall_gex_m = min(put_gex_by_k.items(), key=lambda kv: kv[1])

    grid_s = [spot * (0.85 + 0.30 * i / 40.0) for i in range(41)]
    grid_g = [_net_gex_at(s) for s in grid_s]
    crossings: list[float] = []
    for i in range(len(grid_s) - 1):
        s0, g0 = grid_s[i], grid_g[i]
        s1, g1 = grid_s[i + 1], grid_g[i + 1]
        if (g0 == 0.0 and g1 == 0.0):
            continue
        if (g0 <= 0.0 <= g1) or (g0 >= 0.0 >= g1):
            cross = s0 if g1 == g0 else s0 + (0.0 - g0) * (s1 - s0) / (g1 - g0)
            crossings.append(cross)
    gamma_flip = min(crossings, key=lambda c: abs(c - spot)) if crossings else None

    out: dict[str, Any] = {
        "total_net_gex_m": round_opt(total_net_gex_m, 2),
        "gamma_regime": gamma_regime,
        "call_wall": round_opt(call_wall, 2),
        "call_wall_gex_m": round_opt(call_wall_gex_m, 2),
        "put_wall": round_opt(put_wall, 2),
        "put_wall_gex_m": round_opt(put_wall_gex_m, 2),
        "gamma_flip": round_opt(gamma_flip, 2),
        "expiries_included": expiries_included,
        "convention": "Standard OI-based Dealer GEX estimate (long call / short put OI convention across front expiries)",
    }
    return {k: v for k, v in out.items() if v is not None}


def compute_gex_volume_confluence(vol_report: dict[str, Any], opt_report: dict[str, Any]) -> dict[str, Any]:
    """Cross-reference Dealer GEX walls/flip against Volume Profile POC/VAH/VAL/HVN/LVN."""
    spot_raw = opt_report.get("spot_price") or vol_report.get("latest_price")
    if spot_raw is None or float(spot_raw) <= 0.0:
        return {}
    spot = float(spot_raw)
    atr_raw = vol_report.get("atr_14")
    atr = float(atr_raw) if (atr_raw is not None and math.isfinite(float(atr_raw)) and float(atr_raw) > 0.0) else 0.0
    tol = max(0.015 * spot, 0.5 * atr)

    vp = vol_report.get("volume_profile") if isinstance(vol_report.get("volume_profile"), dict) else {}
    gex = opt_report.get("gex_profile") if isinstance(opt_report.get("gex_profile"), dict) else {}
    if not gex:
        return {}

    poc = vp.get("poc")
    vah = vp.get("vah")
    val = vp.get("val")
    nearest_sup = vp.get("nearest_support")
    nearest_res = vp.get("nearest_resistance")
    hvns = [float(x) for x in (vp.get("hvn_levels") or []) if x is not None and math.isfinite(float(x))]
    lvns = [float(x) for x in (vp.get("lvn_levels") or []) if x is not None and math.isfinite(float(x))]

    def _match_vp(target: float | None, candidates: list[tuple[str, Any]]) -> tuple[str, float] | None:
        if target is None or not math.isfinite(float(target)):
            return None
        t_val = float(target)
        valid: list[tuple[float, str, float]] = []
        for label, raw in candidates:
            if raw is not None and math.isfinite(float(raw)):
                p = float(raw)
                dist = abs(t_val - p)
                if dist <= tol:
                    valid.append((dist, label, p))
        if not valid:
            return None
        _, best_lbl, best_p = min(valid, key=lambda item: item[0])
        return best_lbl, best_p

    confluence_zones: list[dict[str, Any]] = []
    put_wall = gex.get("put_wall")
    sup_match = _match_vp(
        put_wall,
        [("VAL", val), ("POC", poc), ("Nearest Support", nearest_sup)] + [("HVN", h) for h in hvns if h <= spot],
    )
    if sup_match is not None and put_wall is not None:
        lbl, vp_p = sup_match
        confluence_zones.append({
            "level_type": "Support Confluence",
            "price": round_opt(float(put_wall), 2),
            "volume_feature": f"{lbl} (${vp_p:.2f})",
            "gex_feature": f"Put Wall (${float(put_wall):.2f})",
            "interpretation": "Institutional Support Floor",
        })

    call_wall = gex.get("call_wall")
    res_match = _match_vp(
        call_wall,
        [("VAH", vah), ("POC", poc), ("Nearest Resistance", nearest_res)] + [("HVN", h) for h in hvns if h >= spot],
    )
    if res_match is not None and call_wall is not None:
        lbl, vp_p = res_match
        confluence_zones.append({
            "level_type": "Resistance Confluence",
            "price": round_opt(float(call_wall), 2),
            "volume_feature": f"{lbl} (${vp_p:.2f})",
            "gex_feature": f"Call Wall (${float(call_wall):.2f})",
            "interpretation": "Institutional Pin / Resistance Ceiling",
        })

    gamma_flip = gex.get("gamma_flip")
    flip_match = _match_vp(
        gamma_flip,
        [("POC", poc), ("VAH", vah), ("VAL", val)] + [("HVN", h) for h in hvns] + [("LVN", l) for l in lvns],
    )
    if flip_match is not None and gamma_flip is not None:
        lbl, vp_p = flip_match
        confluence_zones.append({
            "level_type": "Gamma Flip Pivot",
            "price": round_opt(float(gamma_flip), 2),
            "volume_feature": f"{lbl} (${vp_p:.2f})",
            "gex_feature": f"Gamma Flip (${float(gamma_flip):.2f})",
            "interpretation": "Gamma Flip Regime Pivot",
        })

    gamma_regime = str(gex.get("gamma_regime") or "neutral")
    in_lvn = any(abs(spot - l) <= tol for l in lvns)
    if gamma_regime == "negative_gamma" and (nearest_sup is None or in_lvn):
        regime_confluence = "Double Air-Pocket (Negative Gamma + Thin Volume Support)"
    elif gamma_regime == "positive_gamma" and val is not None and vah is not None and float(val) <= spot <= float(vah):
        regime_confluence = "Volatility-Dampened Range (Positive Gamma inside Value Area)"
    elif gamma_regime == "positive_gamma":
        regime_confluence = "Dealer-Stabilized Trend (Positive Gamma)"
    elif gamma_regime == "negative_gamma":
        regime_confluence = "Dealer-Amplified Volatility (Negative Gamma)"
    else:
        regime_confluence = "Balanced Dealer Positioning"

    return {
        "tolerance": round_opt(tol, 2),
        "regime_confluence": regime_confluence,
        "confluence_zones": confluence_zones,
    }


def _resolve_contract_iv(
    row: pd.Series,
    spot: float,
    t_years: float,
    rf: float,
    is_call: bool,
) -> float | None:
    """Resolve contract IV (decimal), overriding corrupted/after-hours Yahoo IVs via Black-Scholes mid price."""
    yf_raw = row.get("impliedVolatility")
    yf_iv = float(yf_raw) if (yf_raw is not None and pd.notna(yf_raw) and math.isfinite(float(yf_raw))) else None
    mid = _mid_price(row)
    bs_iv = _bs_implied_vol(mid, spot, float(row["strike"]), t_years, rf, is_call) if mid is not None else None

    if yf_iv is None or yf_iv < 0.05 or yf_iv > 5.0:
        return bs_iv
    if bs_iv is not None and bs_iv > 0.0 and abs(bs_iv - yf_iv) / bs_iv > 0.35:
        return bs_iv
    return yf_iv


def _sanitized_quotes(row: pd.Series) -> tuple[float | None, float | None, float | None]:
    """Return (bid, mid, ask) with crossed/inverted quotes repaired so bid <= mid <= ask."""
    raw_bid = row.get("bid")
    raw_ask = row.get("ask")
    bid = float(raw_bid) if (raw_bid is not None and math.isfinite(float(raw_bid)) and float(raw_bid) > 0.0) else None
    ask = float(raw_ask) if (raw_ask is not None and math.isfinite(float(raw_ask)) and float(raw_ask) > 0.0) else None
    if bid is not None and ask is not None:
        if bid > ask:
            bid, ask = ask, bid
        mid = (bid + ask) / 2.0
        bid_r = round_opt(bid, 2)
        mid_r = round_opt(mid, 2)
        ask_r = round_opt(ask, 2)
        if bid_r is not None and mid_r is not None:
            bid_r = min(bid_r, mid_r)
        if ask_r is not None and mid_r is not None:
            ask_r = max(ask_r, mid_r)
        return bid_r, mid_r, ask_r
    last = row.get("lastPrice")
    if last is not None and math.isfinite(float(last)) and float(last) > 0.0:
        mid_r = round_opt(float(last), 2)
        if bid is not None:
            bid_r = min(round_opt(bid, 2) or mid_r, mid_r)  # type: ignore[arg-type]
        else:
            bid_r = None
        if ask is not None:
            ask_r = max(round_opt(ask, 2) or mid_r, mid_r)  # type: ignore[arg-type]
        else:
            ask_r = None
        return bid_r, mid_r, ask_r
    return round_opt(bid, 2), None, round_opt(ask, 2)


def _mid_price(row: pd.Series) -> float | None:
    bid = row.get("bid")
    ask = row.get("ask")
    if bid is not None and ask is not None and math.isfinite(float(bid)) and math.isfinite(float(ask)):
        if float(bid) > 0.0 and float(ask) > 0.0:
            lo, hi = min(float(bid), float(ask)), max(float(bid), float(ask))
            return (lo + hi) / 2.0
    last = row.get("lastPrice")
    if last is not None and math.isfinite(float(last)) and float(last) > 0.0:
        return float(last)
    return None


def analyze_option_chain_df(
    calls_df: pd.DataFrame,
    puts_df: pd.DataFrame,
    spot: float,
    expiry: str,
    dte: int,
    garch_vol_pct: float | None = None,
) -> dict[str, Any]:
    """Analyze a single expiry option chain DataFrame pair (100% offline-testable)."""
    if spot <= 0.0 or not math.isfinite(spot):
        return {"available": False, "reason": "invalid_spot_price"}
    if calls_df is None or puts_df is None or calls_df.empty or puts_df.empty:
        return {"available": False, "reason": "empty_option_chain"}

    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        c = df.copy()
        c["strike"] = pd.to_numeric(c["strike"], errors="coerce")
        if "impliedVolatility" in c.columns:
            c["impliedVolatility"] = pd.to_numeric(c["impliedVolatility"], errors="coerce")
        else:
            c["impliedVolatility"] = float("nan")
        c = c.dropna(subset=["strike"])
        has_iv = c["impliedVolatility"].notna() & (c["impliedVolatility"] > 0.0)
        has_bid = (
            (pd.to_numeric(c["bid"], errors="coerce").fillna(0.0) > 0.0)
            if "bid" in c.columns
            else pd.Series(False, index=c.index)
        )
        has_last = (
            (pd.to_numeric(c["lastPrice"], errors="coerce").fillna(0.0) > 0.0)
            if "lastPrice" in c.columns
            else pd.Series(False, index=c.index)
        )
        return c[(c["strike"] > 0.0) & (has_iv | has_bid | has_last)].reset_index(drop=True)

    calls = _clean(calls_df)
    puts = _clean(puts_df)
    if calls.empty or puts.empty:
        return {"available": False, "reason": "no_valid_iv_quotes"}

    t_years = max(float(dte), 1.0) / 365.0
    rf_dec = 0.045

    atm_call_idx = int((calls["strike"] - spot).abs().idxmin())
    atm_put_idx = int((puts["strike"] - spot).abs().idxmin())
    atm_call_row = calls.loc[atm_call_idx]
    atm_put_row = puts.loc[atm_put_idx]

    atm_call_iv_dec = _resolve_contract_iv(atm_call_row, spot, t_years, rf_dec, True)
    atm_put_iv_dec = _resolve_contract_iv(atm_put_row, spot, t_years, rf_dec, False)
    if atm_call_iv_dec is None and atm_put_iv_dec is None:
        return {"available": False, "reason": "no_valid_iv_quotes"}
    if atm_call_iv_dec is None:
        atm_call_iv_dec = atm_put_iv_dec
    if atm_put_iv_dec is None:
        atm_put_iv_dec = atm_call_iv_dec

    atm_call_iv_pct = float(atm_call_iv_dec) * 100.0
    atm_put_iv_pct = float(atm_put_iv_dec) * 100.0
    atm_iv_pct = (atm_call_iv_pct + atm_put_iv_pct) / 2.0

    iv_to_garch: float | None = None
    iv_regime: str | None = None
    if garch_vol_pct is not None and math.isfinite(garch_vol_pct) and garch_vol_pct > 0.0:
        iv_to_garch = atm_iv_pct / float(garch_vol_pct)
        if iv_to_garch < 0.90:
            iv_regime = "cheap_options"
        elif iv_to_garch <= 1.15:
            iv_regime = "fair"
        else:
            iv_regime = "rich_options"

    # Put/Call Skew: ~5-10% OTM put IV minus ~5-10% OTM call IV.
    otm_puts = puts[(puts["strike"] >= 0.90 * spot) & (puts["strike"] <= 0.95 * spot)]
    if otm_puts.empty:
        otm_puts = puts[puts["strike"] < spot]
    otm_calls = calls[(calls["strike"] >= 1.05 * spot) & (calls["strike"] <= 1.10 * spot)]
    if otm_calls.empty:
        otm_calls = calls[calls["strike"] > spot]

    skew_pct: float | None = None
    otm_put_iv: float | None = None
    otm_call_iv: float | None = None
    if not otm_puts.empty and not otm_calls.empty:
        put_target_idx = int((otm_puts["strike"] - 0.925 * spot).abs().idxmin())
        call_target_idx = int((otm_calls["strike"] - 1.075 * spot).abs().idxmin())
        p_iv = _resolve_contract_iv(otm_puts.loc[put_target_idx], spot, t_years, rf_dec, False)
        c_iv = _resolve_contract_iv(otm_calls.loc[call_target_idx], spot, t_years, rf_dec, True)
        if p_iv is not None and c_iv is not None:
            otm_put_iv = float(p_iv) * 100.0
            otm_call_iv = float(c_iv) * 100.0
            skew_pct = otm_put_iv - otm_call_iv

    # Implied move from ATM straddle mid-price.
    call_mid = _mid_price(atm_call_row)
    put_mid = _mid_price(atm_put_row)
    implied_move_pct: float | None = None
    if call_mid is not None and put_mid is not None:
        implied_move_pct = (call_mid + put_mid) / spot * 100.0

    put_call_oi_ratio: float | None = None
    if "openInterest" in calls.columns and "openInterest" in puts.columns:
        call_oi = float(pd.to_numeric(calls["openInterest"], errors="coerce").fillna(0.0).sum())
        put_oi = float(pd.to_numeric(puts["openInterest"], errors="coerce").fillna(0.0).sum())
        if call_oi > 0.0:
            put_call_oi_ratio = put_oi / call_oi

    suggested_collar: dict[str, Any] | None = None
    otm_puts_all = puts[puts["strike"] < spot]
    otm_calls_all = calls[calls["strike"] > spot]
    if not otm_puts_all.empty and not otm_calls_all.empty:
        put_candidates = [
            (row, _mid_price(row)) for _, row in otm_puts_all.iterrows()
        ]
        liquid_puts = [(r, m) for r, m in put_candidates if m is not None and m > 0.0]
        put_pool = liquid_puts if liquid_puts else put_candidates
        best_put_row, best_put_mid = min(
            put_pool, key=lambda item: abs(float(item[0]["strike"]) - 0.90 * spot)
        )
        put_strike = float(best_put_row["strike"])

        call_candidates = [
            (row, _mid_price(row)) for _, row in otm_calls_all.iterrows()
        ]
        liquid_calls = [(r, m) for r, m in call_candidates if m is not None and m > 0.0]
        if best_put_mid is not None and liquid_calls:
            best_call_row, best_call_mid = min(
                liquid_calls,
                key=lambda item: (
                    abs(float(item[1]) - float(best_put_mid)),
                    abs(float(item[0]["strike"]) - 1.12 * spot),
                ),
            )
        else:
            call_pool = liquid_calls if liquid_calls else call_candidates
            best_call_row, best_call_mid = min(
                call_pool, key=lambda item: abs(float(item[0]["strike"]) - 1.12 * spot)
            )
        call_strike = float(best_call_row["strike"])

        _, p_mid_s, put_ask = _sanitized_quotes(best_put_row)
        call_bid, c_mid_s, _ = _sanitized_quotes(best_call_row)
        put_price_used = p_mid_s if p_mid_s is not None else round_opt(best_put_mid, 2)
        call_price_used = c_mid_s if c_mid_s is not None else round_opt(best_call_mid, 2)
        if put_ask is not None and put_price_used is not None:
            put_ask = max(put_ask, put_price_used)
        if call_bid is not None and call_price_used is not None:
            call_bid = min(call_bid, call_price_used)
        net_cost = round(float(put_price_used) - float(call_price_used), 2) if (put_price_used is not None and call_price_used is not None) else None
        natural_net_cost = round(float(put_ask) - float(call_bid), 2) if (put_ask is not None and call_bid is not None) else None

        collar_raw: dict[str, Any] = {
            "expiry": expiry,
            "dte": int(dte),
            "put_strike": round_opt(put_strike, 2),
            "put_mid": put_price_used,
            "put_price_used": put_price_used,
            "call_strike": round_opt(call_strike, 2),
            "call_mid": call_price_used,
            "call_price_used": call_price_used,
            "pricing_basis": "mid_to_mid" if net_cost is not None else None,
            "net_cost": net_cost,
            "put_ask": put_ask,
            "call_bid": call_bid,
            "natural_net_cost": natural_net_cost,
            "downside_floor_pct": round_opt((put_strike - spot) / spot * 100.0, 2),
            "upside_cap_pct": round_opt((call_strike - spot) / spot * 100.0, 2),
        }
        if iv_regime == "rich_options" and skew_pct is not None and skew_pct < 0.0:
            wide_calls = otm_calls_all[otm_calls_all["strike"] >= 1.15 * spot]
            if not wide_calls.empty:
                collar_raw["wide_call_strike"] = round_opt(float(wide_calls["strike"].min()), 2)
        suggested_collar = {k: v for k, v in collar_raw.items() if v is not None}

    if iv_regime == "rich_options":
        suggested_strategy = "cash_secured_put_or_wide_collar"
    elif iv_regime == "cheap_options":
        suggested_strategy = "outright_protective_put"
    else:
        suggested_strategy = "zero_cost_collar"

    collar_suppressed_reason: str | None = None
    prefer_wide_collar = False
    suggested_wide_collar: dict[str, Any] | None = None
    if suggested_collar is not None and not otm_calls_all.empty:
        tight_cap = ((float(suggested_collar["call_strike"]) / spot) - 1.0) < 0.10
        if tight_cap or suggested_strategy == "cash_secured_put_or_wide_collar":
            prefer_wide_collar = True
            wide_pool = otm_calls_all[otm_calls_all["strike"] >= 1.12 * spot]
            if wide_pool.empty:
                wide_pool = otm_calls_all[otm_calls_all["strike"] > float(suggested_collar["call_strike"])]
            if not wide_pool.empty:
                wide_idx = int(wide_pool["strike"].idxmin())
                wide_row = wide_pool.loc[wide_idx]
                w_strike = float(wide_row["strike"])
                w_call_bid_r, w_call_mid, _ = _sanitized_quotes(wide_row)
                w_call_used = w_call_mid if w_call_mid is not None else w_call_bid_r
                if w_call_bid_r is not None and w_call_used is not None:
                    w_call_bid_r = min(w_call_bid_r, w_call_used)
                p_used = suggested_collar.get("put_price_used") or suggested_collar.get("put_mid")
                if (
                    p_used is not None
                    and float(p_used) > 0.0
                    and w_call_used is not None
                    and (float(w_call_used) / float(p_used) < 0.25 or float(w_call_used) < 0.25)
                ):
                    offset_pct = float(w_call_used) / float(p_used)
                    collar_suppressed_reason = (
                        f"short call (${float(w_call_used):.2f}) offsets only {offset_pct*100:.1f}% (<25%) "
                        f"of long put (${float(p_used):.2f}); use outright protective put"
                    )
                    suggested_wide_collar = None
                    prefer_wide_collar = False
                    if iv_regime != "rich_options":
                        suggested_strategy = "outright_protective_put"
                else:
                    w_net_cost = round(float(p_used) - float(w_call_used), 2) if (p_used is not None and w_call_used is not None) else None
                    w_put_ask = suggested_collar.get("put_ask")
                    if w_put_ask is not None and p_used is not None:
                        w_put_ask = max(float(w_put_ask), float(p_used))
                    w_nat_net = round(float(w_put_ask) - float(w_call_bid_r), 2) if (w_put_ask is not None and w_call_bid_r is not None) else None
                    wide_raw: dict[str, Any] = {
                        "expiry": expiry,
                        "dte": int(dte),
                        "put_strike": suggested_collar.get("put_strike"),
                        "put_mid": p_used,
                        "put_price_used": p_used,
                        "wide_call_strike": round_opt(w_strike, 2),
                        "wide_call_bid": w_call_bid_r if w_call_bid_r is not None else w_call_mid,
                        "call_mid": w_call_mid,
                        "call_price_used": w_call_used,
                        "pricing_basis": "mid_to_mid" if w_net_cost is not None else None,
                        "net_cost": w_net_cost,
                        "put_ask": w_put_ask,
                        "call_bid": w_call_bid_r,
                        "natural_net_cost": w_nat_net,
                        "downside_floor_pct": suggested_collar.get("downside_floor_pct"),
                        "upside_cap_pct": round_opt((w_strike - spot) / spot * 100.0, 2),
                    }
                    suggested_wide_collar = {k: v for k, v in wide_raw.items() if v is not None}

    if suggested_collar is not None:
        sc_put = suggested_collar.get("put_price_used") or suggested_collar.get("put_mid")
        sc_call = suggested_collar.get("call_price_used") or suggested_collar.get("call_mid")
        if (
            sc_put is not None
            and float(sc_put) > 0.0
            and sc_call is not None
            and (float(sc_call) / float(sc_put) < 0.25 or float(sc_call) < 0.25)
        ):
            offset_pct = float(sc_call) / float(sc_put)
            if collar_suppressed_reason is None:
                collar_suppressed_reason = (
                    f"short call (${float(sc_call):.2f}) offsets only {offset_pct*100:.1f}% (<25%) "
                    f"of long put (${float(sc_put):.2f}); use outright protective put"
                )
            suggested_collar = None
            if iv_regime != "rich_options":
                suggested_strategy = "outright_protective_put"

    skew_direction: str | None = None
    if skew_pct is not None:
        if skew_pct > 0.5:
            skew_direction = "put_skewed"
        elif skew_pct < -0.5:
            skew_direction = "call_skewed"
        else:
            skew_direction = "balanced"

    out: dict[str, Any] = {
        "available": True,
        "expiry": expiry,
        "dte": int(dte),
        "spot_price": round_opt(spot, 2),
        "atm_call_iv_pct": round_opt(atm_call_iv_pct, 2),
        "atm_put_iv_pct": round_opt(atm_put_iv_pct, 2),
        "atm_iv_pct": round_opt(atm_iv_pct, 2),
        "iv_to_garch_ratio": round_opt(iv_to_garch, 2),
        "iv_regime": iv_regime,
        "suggested_strategy": suggested_strategy,
        "put_call_skew_pct": round_opt(skew_pct, 2),
        "put_call_skew_unit": "iv_percentage_points" if skew_pct is not None else None,
        "put_call_skew_definition": (
            "OTM Put IV (5-10% OTM) - OTM Call IV (5-10% OTM), in IV percentage points"
            if skew_pct is not None
            else None
        ),
        "otm_put_iv_pct": round_opt(otm_put_iv, 2),
        "otm_call_iv_pct": round_opt(otm_call_iv, 2),
        "skew_direction": skew_direction,
        "implied_move_pct": round_opt(implied_move_pct, 2),
        "put_call_oi_ratio": round_opt(put_call_oi_ratio, 2),
        "suggested_collar": suggested_collar,
        "prefer_wide_collar": True if prefer_wide_collar else None,
        "suggested_wide_collar": suggested_wide_collar,
        "collar_suppressed_reason": collar_suppressed_reason,
    }
    return {k: v for k, v in out.items() if v is not None}


def compute_options_iv(ticker: str, garch_vol_pct: float | None = None) -> dict[str, Any]:
    """Fetch option chain near 30 DTE from yfinance and compute IV/GARCH/skew metrics (300s cache)."""
    norm = ticker.strip().upper()
    if not norm:
        raise ValueError("ticker is required")

    cache_key = ("options_iv", norm, round_opt(garch_vol_pct, 2))
    hit, cached = ttl_cache_get(cache_key)
    if hit:
        return cached

    try:
        t = get_yf_ticker(norm)
        expiries = list(getattr(t, "options", []) or [])
        if not expiries:
            return {"ticker": norm, "available": False, "reason": "no_options_expiries"}

        today = datetime.now(timezone.utc).date()
        scored: list[tuple[int, str]] = []
        for exp in expiries:
            try:
                exp_dt = datetime.strptime(exp, "%Y-%m-%d").date()
                dte = (exp_dt - today).days
                if dte >= 1:
                    scored.append((dte, exp))
            except ValueError:
                continue
        if not scored:
            return {"ticker": norm, "available": False, "reason": "no_future_expiries"}

        in_window = [item for item in scored if 14 <= item[0] <= 60]
        pool = in_window if in_window else scored
        best_dte, best_exp = min(pool, key=lambda x: abs(x[0] - 30))

        info = t.info or {}
        spot = info.get("currentPrice") or info.get("regularMarketPrice")
        if spot is None or float(spot) <= 0.0:
            hist = t.history(period="5d", interval="1d")
            if hist is not None and not hist.empty:
                spot = float(hist["Close"].iloc[-1])
        if spot is None or float(spot) <= 0.0:
            return {"ticker": norm, "available": False, "reason": "missing_spot_price"}

        chain = t.option_chain(best_exp)
        res = analyze_option_chain_df(
            chain.calls,
            chain.puts,
            spot=float(spot),
            expiry=best_exp,
            dte=best_dte,
            garch_vol_pct=garch_vol_pct,
        )
        gex_chains: list[tuple[pd.DataFrame, pd.DataFrame, int, str]] = [
            (chain.calls, chain.puts, best_dte, best_exp),
        ]
        extra_exps = sorted(
            [item for item in scored if 1 <= item[0] <= 65 and item[1] != best_exp],
            key=lambda x: abs(x[0] - 30),
        )[:2]
        for edte, eexp in extra_exps:
            try:
                ec = t.option_chain(eexp)
                gex_chains.append((ec.calls, ec.puts, edte, eexp))
            except Exception:
                continue
        gex_prof = compute_gex_profile(gex_chains, float(spot), rf=0.045)
        if gex_prof:
            res["gex_profile"] = gex_prof
        res["ticker"] = norm
        ttl_cache_set(cache_key, res)
        return res
    except Exception as exc:
        return {"ticker": norm, "available": False, "reason": str(exc)}
