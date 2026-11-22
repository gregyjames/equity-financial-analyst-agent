"""Unit tests for quant/engine.py (offline synthetic bars + error handling)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from engine import compute_volatility_quant

ENGINE_PATH = Path(__file__).resolve().parent / "engine.py"


def _make_synthetic_bars(n: int = 120) -> tuple[list[dict], list[dict]]:
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    bars = []
    spy_bars = []
    price = 100.0
    spy = 500.0
    for i in range(n):
        if i < 40:
            ret = 0.008 if i % 2 == 0 else -0.003
        elif i < 80:
            # Higher-volatility drawdown & oscillation regime.
            ret = -0.025 if i % 2 == 0 else 0.014
        else:
            ret = 0.006 if i % 3 != 0 else -0.002
        price *= 1.0 + ret
        spy *= 1.0 + (ret * 0.6 + 0.0005)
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


def test_volatility_quant_synthetic_bars():
    bars, spy_bars = _make_synthetic_bars(120)
    res = compute_volatility_quant({
        "action": "volatility_quant",
        "ticker": "nvda",
        "lookback_days": 180,
        "bars": bars,
        "spy_bars": spy_bars,
    })

    assert res["ticker"] == "NVDA"
    assert res["engine"] == "python-quant"
    assert res["bars_analyzed"] == 120
    assert res["latest_close"] > 0
    assert res["max_drawdown_pct"] < 0
    assert res["atr_14"] > 0 and res["atr_14_pct"] > 0
    assert res["sma_50"] > 0
    assert 0 <= res["rsi_14"] <= 100
    assert "macd" in res and "macd_signal" in res
    assert res["adx_14"] > 0
    assert res["var_95_daily_pct"] < 0
    assert res["cvar_95_daily_pct"] <= res["var_95_daily_pct"]
    assert res["garch_vol_annualized_pct"] > 0
    assert res["garch_forecast_5d_pct"] > 0
    assert res["hmm_regime"] in {"low", "moderate", "high"}
    assert res["volatility_regime"] == res["hmm_regime"]
    assert abs(sum(res["hmm_regime_probs"].values()) - 1.0) < 0.01
    assert "sharpe_ratio" in res and "sortino_ratio" in res and "calmar_ratio" in res
    assert res["beta_spy"] > 0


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
