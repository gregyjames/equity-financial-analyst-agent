"""Fundamental financial statements and valuation/profitability ratios via yfinance."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from data import get_yf_ticker, ttl_cache_get, ttl_cache_set

_CORE_LINE_ITEMS: dict[str, set[str]] = {
    "income_statement": {
        "Total Revenue",
        "Operating Revenue",
        "Cost Of Revenue",
        "Gross Profit",
        "Operating Expense",
        "Research And Development",
        "Selling General And Administration",
        "Operating Income",
        "Interest Expense",
        "Pretax Income",
        "Tax Provision",
        "Net Income",
        "Net Income Common Stockholders",
        "EBITDA",
        "Normalized EBITDA",
        "EBIT",
        "Diluted EPS",
        "Basic EPS",
        "Diluted Average Shares",
    },
    "balance_sheet": {
        "Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
        "Accounts Receivable",
        "Inventory",
        "Current Assets",
        "Net PPE",
        "Goodwill And Other Intangible Assets",
        "Total Assets",
        "Accounts Payable",
        "Current Debt",
        "Current Liabilities",
        "Long Term Debt",
        "Total Debt",
        "Net Debt",
        "Total Liabilities Net Minority Interest",
        "Stockholders Equity",
        "Total Equity Gross Minority Interest",
        "Retained Earnings",
        "Ordinary Shares Number",
        "Share Issued",
    },
    "cash_flow": {
        "Operating Cash Flow",
        "Depreciation And Amortization",
        "Stock Based Compensation",
        "Change In Working Capital",
        "Capital Expenditure",
        "Free Cash Flow",
        "Investing Cash Flow",
        "Financing Cash Flow",
        "Repurchase Of Capital Stock",
        "Common Stock Dividend Paid",
        "Cash Dividends Paid",
        "Issuance Of Debt",
        "Repayment Of Debt",
    },
}


def _extract_periods(df: pd.DataFrame | None, limit: int, core_only: set[str] | None = None) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    if core_only:
        matched_idx = [idx for idx in df.index if str(idx) in core_only]
        if matched_idx:
            df = df.loc[matched_idx]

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
    return periods


def fetch_financials(req: dict[str, Any]) -> dict[str, Any]:
    """Fetch income statement, balance sheet, cash flow, or all 3 (compact) for ticker (300s TTL cache)."""
    ticker = str(req.get("ticker", "")).strip().upper()
    statement = str(req.get("statement", "income_statement")).strip().lower()
    timeframe = str(req.get("timeframe", "quarterly")).strip().lower()
    limit = max(1, min(20, int(req.get("limit") or 4)))
    if not ticker:
        raise ValueError("ticker is required")

    cache_key = ("financials", ticker, statement, timeframe, limit)
    hit, cached = ttl_cache_get(cache_key)
    if hit:
        return cached

    t = get_yf_ticker(ticker)
    quarterly = timeframe == "quarterly"

    if statement == "all":
        inc_df = t.quarterly_income_stmt if quarterly else t.income_stmt
        bal_df = t.quarterly_balance_sheet if quarterly else t.balance_sheet
        cf_df = t.quarterly_cashflow if quarterly else t.cashflow
        out: dict[str, Any] = {
            "ticker": ticker,
            "statement": "all",
            "timeframe": timeframe,
            "source": "yfinance",
            "income_statement": _extract_periods(inc_df, limit, _CORE_LINE_ITEMS["income_statement"]),
            "balance_sheet": _extract_periods(bal_df, limit, _CORE_LINE_ITEMS["balance_sheet"]),
            "cash_flow": _extract_periods(cf_df, limit, _CORE_LINE_ITEMS["cash_flow"]),
        }
        ttl_cache_set(cache_key, out)
        return out

    if statement == "income_statement":
        df = t.quarterly_income_stmt if quarterly else t.income_stmt
    elif statement == "balance_sheet":
        df = t.quarterly_balance_sheet if quarterly else t.balance_sheet
    elif statement == "cash_flow":
        df = t.quarterly_cashflow if quarterly else t.cashflow
    else:
        raise ValueError(f"unsupported statement type: {statement}")

    out = {
        "ticker": ticker,
        "statement": statement,
        "timeframe": timeframe,
        "source": "yfinance",
        "periods": _extract_periods(df, limit),
    }
    if out["periods"]:
        ttl_cache_set(cache_key, out)
    return out


def fetch_ratios(req: dict[str, Any]) -> dict[str, Any]:
    """Fetch valuation, profitability, liquidity, and leverage ratios from yfinance info (300s TTL cache)."""
    ticker = str(req.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError("ticker is required")

    cache_key = ("ratios", ticker)
    hit, cached = ttl_cache_get(cache_key)
    if hit:
        return cached

    info = get_yf_ticker(ticker).info or {}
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

    out = {
        "ticker": ticker,
        "source": "yfinance",
        "ratios": ratios,
    }
    ttl_cache_set(cache_key, out)
    return out
