"""Fundamental financial statements and valuation/profitability ratios via yfinance."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import yfinance as yf


def fetch_financials(req: dict[str, Any]) -> dict[str, Any]:
    """Fetch income statement, balance sheet, or cash flow periods for ticker."""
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
    """Fetch valuation, profitability, liquidity, and leverage ratios from yfinance info."""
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
