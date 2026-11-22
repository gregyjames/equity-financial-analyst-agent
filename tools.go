package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/massive-com/client-go/v3/rest"
	"github.com/massive-com/client-go/v3/rest/gen"
	"google.golang.org/genai"
	ix "google.golang.org/genai/interactions/models/interactions"
)

const maxToolResponseBytes = 60000

func toolDeclarations() []ix.Tool {
	return []ix.Tool{
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_current_time"),
			Description: genai.Ptr("Returns the current UTC time in RFC3339 format. Call this before resolving relative dates like YTD, last quarter, or recent news."),
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_ticker_overview"),
			Description: genai.Ptr("Retrieve company profile and reference details for a stock ticker, including name, market cap, shares outstanding, SIC/sector, and description."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL, MSFT).",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_stock_price_history"),
			Description: genai.Ptr("Retrieve historical OHLCV aggregate bars for a stock ticker over a date range."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"from": map[string]any{
						"type":        "string",
						"description": "Start date in YYYY-MM-DD format.",
					},
					"to": map[string]any{
						"type":        "string",
						"description": "End date in YYYY-MM-DD format.",
					},
					"timespan": map[string]any{
						"type":        "string",
						"enum":        []string{"minute", "hour", "day", "week", "month", "quarter", "year"},
						"description": "Size of the time window. Defaults to day.",
					},
					"multiplier": map[string]any{
						"type":        "integer",
						"description": "Size of the timespan multiplier. Defaults to 1.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Maximum number of bars to return (1-500). Defaults to 120.",
					},
					"sort": map[string]any{
						"type":        "string",
						"enum":        []string{"asc", "desc"},
						"description": "Sort order by timestamp. Defaults to asc.",
					},
				},
				"required": []string{"ticker", "from", "to"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_stock_snapshot"),
			Description: genai.Ptr("Retrieve the latest market snapshot (or previous day's closing bar on lower tiers) for a stock ticker."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_financials"),
			Description: genai.Ptr("Retrieve company financial statements (income statement, balance sheet, or cash flow statement) sorted most recent first."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"statement": map[string]any{
						"type":        "string",
						"enum":        []string{"income_statement", "balance_sheet", "cash_flow"},
						"description": "Financial statement type to retrieve.",
					},
					"timeframe": map[string]any{
						"type":        "string",
						"enum":        []string{"quarterly", "annual", "trailing_twelve_months"},
						"description": "Reporting period timeframe. Defaults to quarterly. Balance sheets support quarterly or annual.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Number of periods to return (1-20). Defaults to 4.",
					},
				},
				"required": []string{"ticker", "statement"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_financial_ratios"),
			Description: genai.Ptr("Retrieve pre-computed valuation, profitability, liquidity, and leverage ratios for a stock ticker."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Number of ratio records to return (1-20). Defaults to 4.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_stock_news"),
			Description: genai.Ptr("Retrieve recent news articles, summaries, and sentiment, optionally filtered by ticker."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Optional stock ticker symbol to filter news (e.g. AAPL).",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Number of articles to return (1-25). Defaults to 10.",
					},
				},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_related_tickers"),
			Description: genai.Ptr("Retrieve peer or related company tickers for comparative analysis."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_10k_sections"),
			Description: genai.Ptr("Retrieve clean plain-text extracts from annual 10-K SEC filings, such as Business and Risk Factors."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"section": map[string]any{
						"type":        "string",
						"enum":        []string{"business", "risk_factors"},
						"description": "Optional standardized 10-K section to retrieve.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Maximum number of section records to return (1-10). Defaults to 2.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_8k_filings"),
			Description: genai.Ptr("Retrieve material current event disclosures or plain-text items from SEC Form 8-K filings."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"mode": map[string]any{
						"type":        "string",
						"enum":        []string{"text", "disclosures"},
						"description": "Return parsed 8-K item text ('text') or categorized disclosure metadata ('disclosures'). Defaults to text.",
					},
					"filing_date_gte": map[string]any{
						"type":        "string",
						"description": "Optional minimum SEC filing date in YYYY-MM-DD format.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Maximum number of filings to return (1-25). Defaults to 3 for text or 10 for disclosures.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_insider_activity"),
			Description: genai.Ptr("Retrieve corporate insider buying/selling activity (daily aggregated summary or individual Form 4 transactions)."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"mode": map[string]any{
						"type":        "string",
						"enum":        []string{"activity", "form4"},
						"description": "Return daily aggregated insider activity ('activity') or individual Form 4 filings ('form4'). Defaults to activity.",
					},
					"transaction_code": map[string]any{
						"type":        "string",
						"description": "Optional SEC transaction code filter for form4 mode (e.g. P for purchase, S for sale, A for award, M for exercise).",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Maximum number of records to return (1-50). Defaults to 15.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_13f_holdings"),
			Description: genai.Ptr("Retrieve quarterly institutional holdings from SEC Form 13-F filings for a given institutional manager CIK."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"filer_cik": map[string]any{
						"type":        "string",
						"description": "Institutional investment manager's SEC Central Index Key (10-digit zero-padded, e.g. 0001067983 for Berkshire Hathaway).",
					},
					"filing_date_gte": map[string]any{
						"type":        "string",
						"description": "Optional minimum SEC filing date in YYYY-MM-DD format.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Maximum number of holdings records to return (1-100). Defaults to 20.",
					},
				},
				"required": []string{"filer_cik"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("analyze_price_volatility"),
			Description: genai.Ptr("Compute quantitative performance, annualized volatility (20D/60D/full), volatility regime, max drawdown, ATR-14, SMA 50/200 trend signal, volume ratio, and 95% daily VaR from historical daily bars."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"lookback_days": map[string]any{
						"type":        "integer",
						"description": "Calendar days of history to analyze (30-1095). Defaults to 365.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_technical_indicators"),
			Description: genai.Ptr("Retrieve server-computed technical indicators (SMA, EMA, RSI, or MACD) for a stock ticker."),
			Parameters: map[string]any{
				"type": "object",
