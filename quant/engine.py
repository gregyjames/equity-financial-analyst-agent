#!/usr/bin/env python3
"""Thin CLI entrypoint for the local Python quant & fundamentals engine (one-shot or --serve NDJSON)."""

from __future__ import annotations

import contextlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

# Ensure sibling modules under quant/ are importable both from repo root CLI and pytest.
_QUANT_DIR = str(Path(__file__).resolve().parent)
if _QUANT_DIR not in sys.path:
    sys.path.insert(0, _QUANT_DIR)

warnings.filterwarnings("ignore")

from fundamentals import fetch_financials, fetch_ratios  # noqa: E402
from options import compute_gex_volume_confluence, compute_options_iv  # noqa: E402
from validators import validate_bundle  # noqa: E402
from valuation import compute_valuation  # noqa: E402
from volatility import compute_volatility_quant  # noqa: E402


def handle_full_quant_bundle(req: dict[str, Any]) -> dict[str, Any]:
    """Fetch volatility, 3-statement financials, ratios, valuation, and options IV in a single RPC."""
    ticker = str(req.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError("ticker is required")

    def _safe_call(fn, *args, **kwargs) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            return {"error": str(exc)}

    vol_req: dict[str, Any] = {
        "ticker": ticker,
        "lookback_days": req.get("lookback_days") or 365,
    }
    if req.get("bars") is not None:
        vol_req["bars"] = req["bars"]
    if req.get("spy_bars") is not None:
        vol_req["spy_bars"] = req["spy_bars"]
    if req.get("risk_free_rate_pct") is not None:
        vol_req["risk_free_rate_pct"] = req["risk_free_rate_pct"]

    fin_req = {
        "ticker": ticker,
        "statement": "all",
        "timeframe": req.get("timeframe") or "quarterly",
        "limit": req.get("limit") or 4,
    }

    vol_res = _safe_call(compute_volatility_quant, vol_req)
    beta_val = vol_res.get("beta_spy") if isinstance(vol_res, dict) else None
    beta_r2 = vol_res.get("r_squared_spy") if isinstance(vol_res, dict) else None
    if req.get("wacc_risk_free_rate_pct") is not None:
        wacc_rf: float | None = float(req["wacc_risk_free_rate_pct"])
    elif req.get("risk_free_rate_pct") is not None:
        wacc_rf = float(req["risk_free_rate_pct"])
    else:
        wacc_rf = None
    garch_val = vol_res.get("garch_vol_annualized_pct") if isinstance(vol_res, dict) else None
    peers = req.get("peers") if isinstance(req.get("peers"), list) else None
    fwd_capex = float(req["forward_capex_pct"]) if req.get("forward_capex_pct") is not None else None

    opt_res = _safe_call(compute_options_iv, ticker, garch_vol_pct=garch_val)
    conf_res: dict[str, Any] = {}
    if isinstance(vol_res, dict) and isinstance(opt_res, dict) and opt_res.get("available") and isinstance(opt_res.get("gex_profile"), dict):
        conf_res = compute_gex_volume_confluence(vol_res, opt_res)
        if conf_res:
            opt_res["gex_volume_confluence"] = conf_res

    bundle = {
        "ticker": ticker,
        "volatility": vol_res,
        "financials": _safe_call(fetch_financials, fin_req),
        "ratios": _safe_call(fetch_ratios, {"ticker": ticker}),
        "valuation": _safe_call(
            compute_valuation,
            ticker,
            peers=peers,
            risk_free_rate_pct=wacc_rf,
            beta=beta_val,
            beta_r2=beta_r2,
            forward_capex_pct=fwd_capex,
        ),
        "options_iv": opt_res,
    }
    if conf_res:
        bundle["gex_volume_confluence"] = conf_res
    bundle["data_quality_warnings"] = validate_bundle(bundle)
    return bundle


def handle_request(req: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a JSON request dict to the appropriate quant/fundamentals handler."""
    action = str(req.get("action", "")).strip().lower()
    if action == "ping":
        return {"status": "ok"}
    if action == "volatility_quant":
        return compute_volatility_quant(req)
    if action == "financials":
        return fetch_financials(req)
    if action == "ratios":
        return fetch_ratios(req)
    if action == "valuation":
        ticker = str(req.get("ticker", "")).strip().upper()
        peers = req.get("peers") if isinstance(req.get("peers"), list) else None
        rf = float(req["risk_free_rate_pct"]) if req.get("risk_free_rate_pct") is not None else None
        beta = float(req["beta"]) if req.get("beta") is not None else None
        extra_nd = float(req["extra_net_debt"]) if req.get("extra_net_debt") is not None else 0.0
        fwd_capex = float(req["forward_capex_pct"]) if req.get("forward_capex_pct") is not None else None
        return compute_valuation(
            ticker,
            peers=peers,
            risk_free_rate_pct=rf,
            beta=beta,
            extra_net_debt=extra_nd,
            forward_capex_pct=fwd_capex,
        )
    if action == "options_iv":
        ticker = str(req.get("ticker", "")).strip().upper()
        garch = float(req["garch_vol_pct"]) if req.get("garch_vol_pct") is not None else None
        return compute_options_iv(ticker, garch_vol_pct=garch)
    if action == "full_quant_bundle":
        return handle_full_quant_bundle(req)
    raise ValueError(f"unknown action: {action!r}")


def serve() -> int:
    """Run persistent NDJSON request loop over stdin/stdout until EOF."""
    real_stdout = sys.stdout
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            req_id = req.get("id")
            with contextlib.redirect_stdout(sys.stderr):
                result = handle_request(req)
            resp = {"id": req_id, "ok": True, "result": result}
        except Exception as exc:
            resp = {"id": req_id, "ok": False, "error": str(exc)}
        real_stdout.write(json.dumps(resp) + "\n")
        real_stdout.flush()
    return 0


def main() -> int:
    if "--serve" in sys.argv[1:]:
        return serve()
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        res = handle_request(req)
        sys.stdout.write(json.dumps(res) + "\n")
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"error": str(exc)}) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
