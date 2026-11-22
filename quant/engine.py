#!/usr/bin/env python3
"""Thin CLI entrypoint for the local Python quant & fundamentals engine (stdin JSON -> stdout JSON)."""

from __future__ import annotations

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


def handle_request(req: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a JSON request dict to the appropriate quant/fundamentals handler."""
    action = str(req.get("action", "")).strip().lower()
    if action == "volatility_quant":
        return compute_volatility_quant(req)
    if action == "financials":
        return fetch_financials(req)
    if action == "ratios":
        return fetch_ratios(req)
    raise ValueError(f"unknown action: {action!r}")


def main() -> int:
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
