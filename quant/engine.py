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
from volatility import compute_volatility_quant  # noqa: E402


def handle_full_quant_bundle(req: dict[str, Any]) -> dict[str, Any]:
    """Fetch volatility, 3-statement financials, and ratios in a single RPC."""
    ticker = str(req.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError("ticker is required")

    def _safe_call(fn, arg: dict[str, Any]) -> dict[str, Any]:
        try:
            return fn(arg)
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

    return {
        "ticker": ticker,
        "volatility": _safe_call(compute_volatility_quant, vol_req),
        "financials": _safe_call(fetch_financials, fin_req),
        "ratios": _safe_call(fetch_ratios, {"ticker": ticker}),
    }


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
