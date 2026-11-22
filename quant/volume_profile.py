"""Institutional Volume Profile (POC, VAH, VAL, HVN congestion, LVN liquidity air-pockets)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from data import round_opt


def compute_volume_profile(
    df: pd.DataFrame,
    latest_close: float,
    num_bins: int = 40,
    value_area_pct: float = 0.70,
) -> dict[str, Any] | None:
    """Compute Volume Profile levels from OHLCV bars."""
    if df is None or len(df) < 10 or num_bins < 3:
        return None

    lows = pd.to_numeric(df["Low"], errors="coerce").to_numpy(dtype=np.float64)
    highs = pd.to_numeric(df["High"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=np.float64)
    vols = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    valid = np.isfinite(lows) & np.isfinite(highs) & np.isfinite(closes) & (vols > 0.0)
    if not np.any(valid):
        return None

    min_low = float(np.min(lows[valid]))
    max_high = float(np.max(highs[valid]))
    if not math.isfinite(min_low) or not math.isfinite(max_high) or max_high <= min_low:
        return None

    edges = np.linspace(min_low, max_high, num_bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2.0
    bin_vol = np.zeros(num_bins, dtype=np.float64)

    for lo, hi, cl, vol in zip(lows, highs, closes, vols):
        if not (math.isfinite(vol) and vol > 0.0 and math.isfinite(cl)):
            continue
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            idx = int(np.clip(np.searchsorted(edges, cl, side="right") - 1, 0, num_bins - 1))
            bin_vol[idx] += vol
            continue
        overlap = np.maximum(0.0, np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]))
        overlap_sum = float(np.sum(overlap))
        if overlap_sum > 0.0:
            bin_vol += vol * (overlap / overlap_sum)
        else:
            idx = int(np.clip(np.searchsorted(edges, cl, side="right") - 1, 0, num_bins - 1))
            bin_vol[idx] += vol

    total_vol = float(np.sum(bin_vol))
    if total_vol <= 0.0:
        return None

    poc_idx = int(np.argmax(bin_vol))
    poc = float(mids[poc_idx])

    # Expand Value Area outward from POC one bin at a time until >= value_area_pct * total_vol.
    lo_idx = poc_idx
    hi_idx = poc_idx
    cum_vol = float(bin_vol[poc_idx])
    target_vol = value_area_pct * total_vol

    while cum_vol < target_vol and (lo_idx > 0 or hi_idx < num_bins - 1):
        left_vol = float(bin_vol[lo_idx - 1]) if lo_idx > 0 else -1.0
        right_vol = float(bin_vol[hi_idx + 1]) if hi_idx < num_bins - 1 else -1.0
        if right_vol > left_vol or lo_idx == 0:
            hi_idx += 1
            cum_vol += max(0.0, right_vol)
        else:
            lo_idx -= 1
            cum_vol += max(0.0, left_vol)

    val = float(mids[lo_idx])
    vah = float(mids[hi_idx])

    min_dist = max(2, num_bins // 10)
    # Pad with zeros at both ends so boundary HVNs (e.g. near period high/low) are detected.
    padded_vol = np.pad(bin_vol, 1, mode="constant", constant_values=0.0)
    hvn_peaks, _ = find_peaks(padded_vol, distance=min_dist)
    hvn_indices = [p - 1 for p in hvn_peaks.tolist() if 0 <= p - 1 < num_bins]
    hvn_sorted = sorted(hvn_indices, key=lambda i: float(bin_vol[i]), reverse=True)[:4]
    hvn_levels = sorted(float(round_opt(float(mids[i]), 2)) for i in hvn_sorted)

    nz = np.flatnonzero(bin_vol > 0.0)
    lvn_levels: list[float] = []
    if len(nz) >= 5:
        first_nz, last_nz = int(nz[0]), int(nz[-1])
        if last_nz - first_nz >= 4:
            sub = bin_vol[first_nz : last_nz + 1]
            inv = float(np.max(sub)) - sub
            lvn_peaks, _ = find_peaks(inv, distance=min_dist)
            lvn_sorted = sorted(lvn_peaks.tolist(), key=lambda i: float(inv[i]), reverse=True)[:4]
            lvn_levels = sorted(float(round_opt(float(mids[first_nz + i]), 2)) for i in lvn_sorted)

    if latest_close > vah:
        price_position = "above_value_area"
    elif latest_close < val:
        price_position = "below_value_area"
    else:
        price_position = "inside_value_area"

    poc_r = round_opt(poc, 2)
    vah_r = round_opt(vah, 2)
    val_r = round_opt(val, 2)
    candidates = [c for c in ([val_r, poc_r, vah_r] + hvn_levels) if c is not None]
    supports = [c for c in candidates if c < latest_close]
    resistances = [c for c in candidates if c > latest_close]

    out: dict[str, Any] = {
        "poc": poc_r,
        "vah": vah_r,
        "val": val_r,
        "price_position": price_position,
        "hvn_levels": hvn_levels,
        "lvn_levels": lvn_levels,
        "nearest_support": max(supports) if supports else None,
        "nearest_resistance": min(resistances) if resistances else None,
    }
    return {k: v for k, v in out.items() if v is not None}
