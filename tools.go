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
		// Disabled: HTTP 403 (tier-gated on current Massive plan) — uncomment when upgraded
		// ix.NewTool(ix.Function{
		// 	Name:        genai.Ptr("get_financials"),
		// 	Description: genai.Ptr("Retrieve company financial statements (income statement, balance sheet, or cash flow statement) sorted most recent first."),
		// 	Parameters: map[string]any{
		// 		"type": "object",
		// 		"properties": map[string]any{
		// 			"ticker": map[string]any{
		// 				"type":        "string",
		// 				"description": "Stock ticker symbol (e.g. AAPL).",
		// 			},
		// 			"statement": map[string]any{
		// 				"type":        "string",
		// 				"enum":        []string{"income_statement", "balance_sheet", "cash_flow"},
		// 				"description": "Financial statement type to retrieve.",
		// 			},
		// 			"timeframe": map[string]any{
		// 				"type":        "string",
		// 				"enum":        []string{"quarterly", "annual", "trailing_twelve_months"},
		// 				"description": "Reporting period timeframe. Defaults to quarterly. Balance sheets support quarterly or annual.",
		// 			},
		// 			"limit": map[string]any{
		// 				"type":        "integer",
		// 				"description": "Number of periods to return (1-20). Defaults to 4.",
		// 			},
		// 		},
		// 		"required": []string{"ticker", "statement"},
		// 	},
		// }),
		// Disabled: HTTP 403 (tier-gated on current Massive plan) — uncomment when upgraded
		// ix.NewTool(ix.Function{
		// 	Name:        genai.Ptr("get_financial_ratios"),
		// 	Description: genai.Ptr("Retrieve pre-computed valuation, profitability, liquidity, and leverage ratios for a stock ticker."),
		// 	Parameters: map[string]any{
		// 		"type": "object",
		// 		"properties": map[string]any{
		// 			"ticker": map[string]any{
		// 				"type":        "string",
		// 				"description": "Stock ticker symbol (e.g. AAPL).",
		// 			},
		// 			"limit": map[string]any{
		// 				"type":        "integer",
		// 				"description": "Number of ratio records to return (1-20). Defaults to 4.",
		// 			},
		// 		},
		// 		"required": []string{"ticker"},
		// 	},
		// }),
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
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"indicator": map[string]any{
						"type":        "string",
						"enum":        []string{"sma", "ema", "rsi", "macd"},
						"description": "Technical indicator to retrieve.",
					},
					"timespan": map[string]any{
						"type":        "string",
						"enum":        []string{"minute", "hour", "day", "week", "month"},
						"description": "Aggregate window size. Defaults to day.",
					},
					"window": map[string]any{
						"type":        "integer",
						"description": "Lookback window size (2-200). Defaults to 50 for SMA/EMA and 14 for RSI (ignored for MACD).",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Number of recent indicator points to return (1-50). Defaults to 10.",
					},
				},
				"required": []string{"ticker", "indicator"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_short_interest"),
			Description: genai.Ptr("Retrieve FINRA bi-weekly short interest & days-to-cover ('interest') or daily off-exchange short sale volume ('volume')."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"mode": map[string]any{
						"type":        "string",
						"enum":        []string{"interest", "volume"},
						"description": "Short data type: 'interest' (FINRA short interest & days to cover) or 'volume' (daily short sale volume). Defaults to interest.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Number of records to return (1-30). Defaults to 10.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_corporate_actions"),
			Description: genai.Ptr("Retrieve historical cash dividend distributions ('dividends') or stock split events ('splits') for a ticker."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"action": map[string]any{
						"type":        "string",
						"enum":        []string{"dividends", "splits"},
						"description": "Corporate action type to retrieve.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Number of records to return (1-30). Defaults to 10.",
					},
				},
				"required": []string{"ticker", "action"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_macro_context"),
			Description: genai.Ptr("Retrieve U.S. macroeconomic data from Federal Reserve sources: Treasury yields (1M-30Y curve) or realized inflation indicators."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"dataset": map[string]any{
						"type":        "string",
						"enum":        []string{"treasury_yields", "inflation"},
						"description": "Macro dataset to retrieve.",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Number of recent observations to return (1-20). Defaults to 5.",
					},
				},
				"required": []string{"dataset"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("recall_memory"),
			Description: genai.Ptr("Retrieve relevant past stock analysis episodes, semantic company/sector facts, and procedural lessons from persistent agent memory. The ticker parameter is optional; omit it or pass related_tickers + sector/industry query/tags to enable cross-company and sector-wide recall."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Optional stock ticker symbol to prioritize (e.g. AAPL). Omit for pure cross-company or sector recall.",
					},
					"related_tickers": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string"},
						"description": "Optional peer/competitor ticker symbols to recall cross-company memories for (e.g. [\"CRWV\", \"SMCI\"]).",
					},
					"query": map[string]any{
						"type":        "string",
						"description": "Keywords, industry, or sector topic to match against stored memories (e.g. 'neocloud ai_infrastructure gpu').",
					},
					"tags": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string"},
						"description": "Optional domain/sector tags to match (e.g. [\"neocloud\", \"capex\"]).",
					},
					"top_k": map[string]any{
						"type":        "integer",
						"description": "Maximum number of items per memory tier to return (1-20). Defaults to 5.",
					},
				},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("save_memory_fact"),
			Description: genai.Ptr("Persist a durable semantic fact (moat, risk, valuation, catalyst, or macro) into long-term agent memory."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"category": map[string]any{
						"type":        "string",
						"enum":        []string{"moat", "risk", "valuation", "catalyst", "macro"},
						"description": "Fact category.",
					},
					"content": map[string]any{
						"type":        "string",
						"description": "Concise, evidence-backed fact to store.",
					},
					"tags": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string"},
						"description": "Optional topic tags for associative retrieval.",
					},
					"importance": map[string]any{
						"type":        "number",
						"description": "Importance weight from 0.0 to 1.0. Defaults to 0.7.",
					},
				},
				"required": []string{"ticker", "category", "content"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("save_lesson"),
			Description: genai.Ptr("Persist a reusable procedural analytical rule or heuristic into long-term agent memory."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"scope": map[string]any{
						"type":        "string",
						"description": "Scope of the lesson ('global' or a specific ticker/sector). Defaults to 'global'.",
					},
					"rule": map[string]any{
						"type":        "string",
						"description": "Actionable analytical rule or heuristic.",
					},
					"rationale": map[string]any{
						"type":        "string",
						"description": "Why this rule matters based on evidence or past outcomes.",
					},
				},
				"required": []string{"rule"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:        genai.Ptr("get_calibration_stats"),
			Description: genai.Ptr("Retrieve historical thesis calibration statistics (hit rate, average return by rating, and memory counts) from evaluated past episodes."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Optional ticker symbol to filter calibration statistics.",
					},
				},
			},
		}),
	}
}

func executeTool(ctx context.Context, c *rest.Client, name string, args map[string]any) string {
	return executeToolWithMemory(ctx, c, nil, name, args)
}

func executeToolWithMemory(ctx context.Context, c *rest.Client, store *MemoryStore, name string, args map[string]any) string {
	if name == "get_current_time" {
		return time.Now().UTC().Format(time.RFC3339)
	}

	switch name {
	case "get_ticker_overview":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		resp, err := c.GetTickerWithResponse(ctx, ticker, &gen.GetTickerParams{})
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "get_stock_price_history":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		from := strings.TrimSpace(strArg(args, "from"))
		to := strings.TrimSpace(strArg(args, "to"))
		if ticker == "" || from == "" || to == "" {
			return jsonError("missing required parameters: ticker, from, and to are required")
		}
		timespan := strings.ToLower(strings.TrimSpace(strArg(args, "timespan")))
		if timespan == "" {
			timespan = "day"
		}
		multiplier := intArg(args, "multiplier", 1, 1, 1000)
		limit := intArg(args, "limit", 120, 1, 500)
		sortDir := strings.ToLower(strings.TrimSpace(strArg(args, "sort")))
		if sortDir != "desc" {
			sortDir = "asc"
		}
		resp, err := c.GetStocksAggregatesWithResponse(
			ctx,
			ticker,
			multiplier,
			gen.GetStocksAggregatesParamsTimespan(timespan),
			from,
			to,
			&gen.GetStocksAggregatesParams{
				Adjusted: rest.Ptr(true),
				Sort:     sortDir,
				Limit:    rest.Ptr(limit),
			},
		)
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "get_stock_snapshot":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		resp, err := c.GetStocksSnapshotTickerWithResponse(ctx, ticker)
		if err == nil && resp != nil && (resp.StatusCode() == 401 || resp.StatusCode() == 403) {
			prevResp, prevErr := c.GetPreviousStocksAggregatesWithResponse(
				ctx,
				ticker,
				&gen.GetPreviousStocksAggregatesParams{
					Adjusted: rest.Ptr(true),
				},
			)
			if prevErr != nil {
				return formatAPIResponse(0, nil, prevErr)
			}
			return formatAPIResponse(prevResp.StatusCode(), prevResp.Body, nil)
		}
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "get_financials":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		statement := strings.ToLower(strings.TrimSpace(strArg(args, "statement")))
		if ticker == "" || statement == "" {
			return jsonError("missing required parameters: ticker and statement are required")
		}
		timeframe := strings.ToLower(strings.TrimSpace(strArg(args, "timeframe")))
		if timeframe == "" {
			timeframe = "quarterly"
		}
		limit := intArg(args, "limit", 4, 1, 20)
		sortOrder := rest.Ptr("period_end.desc")

		switch statement {
		case "income_statement":
			resp, err := c.GetStocksFinancialsV1IncomeStatementsWithResponse(ctx, &gen.GetStocksFinancialsV1IncomeStatementsParams{
				Tickers:   rest.Ptr(ticker),
				Timeframe: rest.Ptr(timeframe),
				Limit:     rest.Ptr(limit),
				Sort:      sortOrder,
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

		case "balance_sheet":
			if timeframe != "quarterly" && timeframe != "annual" {
				timeframe = "quarterly"
			}
			resp, err := c.GetStocksFinancialsV1BalanceSheetsWithResponse(ctx, &gen.GetStocksFinancialsV1BalanceSheetsParams{
				Tickers:   rest.Ptr(ticker),
				Timeframe: rest.Ptr(timeframe),
				Limit:     rest.Ptr(limit),
				Sort:      sortOrder,
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

		case "cash_flow":
			resp, err := c.GetStocksFinancialsV1CashFlowStatementsWithResponse(ctx, &gen.GetStocksFinancialsV1CashFlowStatementsParams{
				Tickers:   rest.Ptr(ticker),
				Timeframe: rest.Ptr(timeframe),
				Limit:     rest.Ptr(limit),
				Sort:      sortOrder,
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

		default:
			return jsonError(fmt.Sprintf("invalid statement %q: expected income_statement, balance_sheet, or cash_flow", statement))
		}

	case "get_financial_ratios":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		limit := intArg(args, "limit", 4, 1, 20)
		resp, err := c.GetStocksFinancialsV1RatiosWithResponse(ctx, &gen.GetStocksFinancialsV1RatiosParams{
			Ticker: rest.Ptr(ticker),
			Limit:  rest.Ptr(limit),
		})
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "get_stock_news":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		var tickerPtr *string
		if ticker != "" {
			tickerPtr = rest.Ptr(ticker)
		}
		limit := intArg(args, "limit", 10, 1, 25)
		resp, err := c.ListNewsWithResponse(ctx, &gen.ListNewsParams{
			Ticker: tickerPtr,
			Limit:  rest.Ptr(limit),
			Order:  rest.Ptr(gen.ListNewsParamsOrder("desc")),
			Sort:   rest.Ptr(gen.ListNewsParamsSort("published_utc")),
		})
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "get_related_tickers":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		resp, err := c.GetRelatedCompaniesWithResponse(ctx, ticker)
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "get_10k_sections":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		section := strings.ToLower(strings.TrimSpace(strArg(args, "section")))
		var sectionPtr *gen.GetStocksFilings10KVXSectionsParamsSection
		switch section {
		case "":
		case string(gen.GetStocksFilings10KVXSectionsParamsSectionBusiness),
			string(gen.GetStocksFilings10KVXSectionsParamsSectionRiskFactors):
			s := gen.GetStocksFilings10KVXSectionsParamsSection(section)
			sectionPtr = &s
		default:
			return jsonError(fmt.Sprintf("invalid section %q: expected business or risk_factors", section))
		}
		limit := intArg(args, "limit", 2, 1, 10)
		resp, err := c.GetStocksFilings10KVXSectionsWithResponse(ctx, &gen.GetStocksFilings10KVXSectionsParams{
			Ticker:  rest.Ptr(ticker),
			Section: sectionPtr,
			Limit:   rest.Ptr(limit),
			Sort:    rest.Ptr("period_end.desc"),
		})
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "get_8k_filings":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		mode := strings.ToLower(strings.TrimSpace(strArg(args, "mode")))
		if mode == "" {
			mode = "text"
		}
		datePtr := strPtrIfNonEmpty(strArg(args, "filing_date_gte"))
		switch mode {
		case "text":
			limit := intArg(args, "limit", 3, 1, 25)
			resp, err := c.GetStocksFilings8KVXTextWithResponse(ctx, &gen.GetStocksFilings8KVXTextParams{
				Ticker:        rest.Ptr(ticker),
				FilingDateGte: datePtr,
				Limit:         rest.Ptr(limit),
				Sort:          rest.Ptr("filing_date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		case "disclosures":
			limit := intArg(args, "limit", 10, 1, 25)
			resp, err := c.GetStocksFilings8KVXDisclosuresWithResponse(ctx, &gen.GetStocksFilings8KVXDisclosuresParams{
				Tickers:       rest.Ptr(ticker),
				FilingDateGte: datePtr,
				Limit:         rest.Ptr(limit),
				Sort:          rest.Ptr("filing_date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		default:
			return jsonError(fmt.Sprintf("invalid mode %q: expected text or disclosures", mode))
		}

	case "get_insider_activity":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		mode := strings.ToLower(strings.TrimSpace(strArg(args, "mode")))
		if mode == "" {
			mode = "activity"
		}
		limit := intArg(args, "limit", 15, 1, 50)
		switch mode {
		case "activity":
			resp, err := c.GetStocksInsidersVXActivityWithResponse(ctx, &gen.GetStocksInsidersVXActivityParams{
				Tickers: rest.Ptr(ticker),
				Limit:   rest.Ptr(limit),
				Sort:    rest.Ptr("transaction_date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		case "form4":
			txCodePtr := strPtrIfNonEmpty(strings.ToUpper(strArg(args, "transaction_code")))
			resp, err := c.GetStocksFilingsVXForm4WithResponse(ctx, &gen.GetStocksFilingsVXForm4Params{
				Tickers:         rest.Ptr(ticker),
				TransactionCode: txCodePtr,
				Limit:           rest.Ptr(limit),
				Sort:            rest.Ptr("filing_date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		default:
			return jsonError(fmt.Sprintf("invalid mode %q: expected activity or form4", mode))
		}

	case "get_13f_holdings":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		filerCIK := normalizeCIK(strArg(args, "filer_cik"))
		if filerCIK == "" {
			return jsonError("missing required parameter: filer_cik")
		}
		datePtr := strPtrIfNonEmpty(strArg(args, "filing_date_gte"))
		limit := intArg(args, "limit", 20, 1, 100)
		resp, err := c.GetStocksFilingsVX13FWithResponse(ctx, &gen.GetStocksFilingsVX13FParams{
			FilerCik:      rest.Ptr(filerCIK),
			FilingDateGte: datePtr,
			Limit:         rest.Ptr(limit),
			Sort:          rest.Ptr("filing_date.desc"),
		})
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

	case "analyze_price_volatility":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		lookback := intArg(args, "lookback_days", 365, 30, 1095)
		return runPriceVolatilityAnalysis(ctx, c, ticker, lookback)

	case "get_technical_indicators":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		indicator := strings.ToLower(strings.TrimSpace(strArg(args, "indicator")))
		if ticker == "" || indicator == "" {
			return jsonError("missing required parameters: ticker and indicator are required")
		}
		timespan := strings.ToLower(strings.TrimSpace(strArg(args, "timespan")))
		if timespan == "" {
			timespan = "day"
		}
		limit := intArg(args, "limit", 10, 1, 50)
		adjusted := rest.Ptr(true)

		switch indicator {
		case "sma":
			window := intArg(args, "window", 50, 2, 200)
			ts := gen.GetStocksSMAParamsTimespan(timespan)
			ord := gen.GetStocksSMAParamsOrder("desc")
			st := gen.GetStocksSMAParamsSeriesType("close")
			resp, err := c.GetStocksSMAWithResponse(ctx, ticker, &gen.GetStocksSMAParams{
				Timespan:   &ts,
				Adjusted:   adjusted,
				Window:     rest.Ptr(window),
				SeriesType: &st,
				Order:      &ord,
				Limit:      rest.Ptr(limit),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

		case "ema":
			window := intArg(args, "window", 50, 2, 200)
			ts := gen.GetStocksEMAParamsTimespan(timespan)
			ord := gen.GetStocksEMAParamsOrder("desc")
			st := gen.GetStocksEMAParamsSeriesType("close")
			resp, err := c.GetStocksEMAWithResponse(ctx, ticker, &gen.GetStocksEMAParams{
				Timespan:   &ts,
				Adjusted:   adjusted,
				Window:     rest.Ptr(window),
				SeriesType: &st,
				Order:      &ord,
				Limit:      rest.Ptr(limit),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

		case "rsi":
			window := intArg(args, "window", 14, 2, 200)
			ts := gen.GetStocksRSIParamsTimespan(timespan)
			ord := gen.GetStocksRSIParamsOrder("desc")
			st := gen.GetStocksRSIParamsSeriesType("close")
			resp, err := c.GetStocksRSIWithResponse(ctx, ticker, &gen.GetStocksRSIParams{
				Timespan:   &ts,
				Adjusted:   adjusted,
				Window:     rest.Ptr(window),
				SeriesType: &st,
				Order:      &ord,
				Limit:      rest.Ptr(limit),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

		case "macd":
			ts := gen.GetStocksMACDParamsTimespan(timespan)
			ord := gen.GetStocksMACDParamsOrder("desc")
			st := gen.GetStocksMACDParamsSeriesType("close")
			resp, err := c.GetStocksMACDWithResponse(ctx, ticker, &gen.GetStocksMACDParams{
				Timespan:     &ts,
				Adjusted:     adjusted,
				ShortWindow:  rest.Ptr(12),
				LongWindow:   rest.Ptr(26),
				SignalWindow: rest.Ptr(9),
				SeriesType:   &st,
				Order:        &ord,
				Limit:        rest.Ptr(limit),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)

		default:
			return jsonError(fmt.Sprintf("invalid indicator %q: expected sma, ema, rsi, or macd", indicator))
		}

	case "get_short_interest":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		mode := strings.ToLower(strings.TrimSpace(strArg(args, "mode")))
		if mode == "" {
			mode = "interest"
		}
		limit := intArg(args, "limit", 10, 1, 30)
		switch mode {
		case "interest":
			resp, err := c.GetStocksV1ShortInterestWithResponse(ctx, &gen.GetStocksV1ShortInterestParams{
				Ticker: rest.Ptr(ticker),
				Limit:  rest.Ptr(limit),
				Sort:   rest.Ptr("settlement_date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		case "volume":
			resp, err := c.GetStocksV1ShortVolumeWithResponse(ctx, &gen.GetStocksV1ShortVolumeParams{
				Ticker: rest.Ptr(ticker),
				Limit:  rest.Ptr(limit),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		default:
			return jsonError(fmt.Sprintf("invalid mode %q: expected interest or volume", mode))
		}

	case "get_corporate_actions":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		action := strings.ToLower(strings.TrimSpace(strArg(args, "action")))
		if ticker == "" || action == "" {
			return jsonError("missing required parameters: ticker and action are required")
		}
		limit := intArg(args, "limit", 10, 1, 30)
		switch action {
		case "dividends":
			resp, err := c.GetStocksV1DividendsWithResponse(ctx, &gen.GetStocksV1DividendsParams{
				Ticker: rest.Ptr(ticker),
				Limit:  rest.Ptr(limit),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		case "splits":
			resp, err := c.GetStocksV1SplitsWithResponse(ctx, &gen.GetStocksV1SplitsParams{
				Ticker: rest.Ptr(ticker),
				Limit:  rest.Ptr(limit),
				Sort:   rest.Ptr("execution_date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		default:
			return jsonError(fmt.Sprintf("invalid action %q: expected dividends or splits", action))
		}

	case "get_macro_context":
		if c == nil {
			return jsonError("MASSIVE_API_KEY is not set")
		}
		dataset := strings.ToLower(strings.TrimSpace(strArg(args, "dataset")))
		if dataset == "" {
			return jsonError("missing required parameter: dataset")
		}
		limit := intArg(args, "limit", 5, 1, 20)
		switch dataset {
		case "treasury_yields":
			resp, err := c.GetFedV1TreasuryYieldsWithResponse(ctx, &gen.GetFedV1TreasuryYieldsParams{
				Limit: rest.Ptr(limit),
				Sort:  rest.Ptr("date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		case "inflation":
			resp, err := c.GetFedV1InflationWithResponse(ctx, &gen.GetFedV1InflationParams{
				Limit: rest.Ptr(limit),
				Sort:  rest.Ptr("date.desc"),
			})
			if err != nil {
				return formatAPIResponse(0, nil, err)
			}
			return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
		default:
			return jsonError(fmt.Sprintf("invalid dataset %q: expected treasury_yields or inflation", dataset))
		}

	case "recall_memory":
		if store == nil {
			return jsonError("memory store is disabled")
		}
		related := strSliceArg(args, "related_tickers")
		for i, t := range related {
			related[i] = normalizeTicker(t)
		}
		res := store.Recall(RecallQuery{
			Ticker:         normalizeTicker(strArg(args, "ticker")),
			RelatedTickers: related,
			Query:          strings.TrimSpace(strArg(args, "query")),
			Tags:           strSliceArg(args, "tags"),
			TopK:           intArg(args, "top_k", 5, 1, 20),
		})
		return marshalJSON(res)

	case "save_memory_fact":
		if store == nil {
			return jsonError("memory store is disabled")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		category := strings.ToLower(strings.TrimSpace(strArg(args, "category")))
		content := strings.TrimSpace(strArg(args, "content"))
		if ticker == "" || category == "" || content == "" {
			return jsonError("missing required parameters: ticker, category, and content are required")
		}
		importance := floatArg(args, "importance", 0.7, 0.0, 1.0)
		saved, err := store.UpsertFact(SemanticFact{
			Ticker:     ticker,
			Category:   category,
			Content:    content,
			Tags:       strSliceArg(args, "tags"),
			Confidence: 0.8,
			Importance: importance,
		})
		if err != nil {
			return jsonError(err.Error())
		}
		return marshalJSON(saved)

	case "save_lesson":
		if store == nil {
			return jsonError("memory store is disabled")
		}
		rule := strings.TrimSpace(strArg(args, "rule"))
		if rule == "" {
			return jsonError("missing required parameter: rule")
		}
		scope := strings.TrimSpace(strArg(args, "scope"))
		if scope == "" {
			scope = "global"
		}
		saved, err := store.AddLesson(ProceduralLesson{
			Scope:      scope,
			Rule:       rule,
			Rationale:  strings.TrimSpace(strArg(args, "rationale")),
			Confidence: 0.75,
		})
		if err != nil {
			return jsonError(err.Error())
		}
		return marshalJSON(saved)

	case "get_calibration_stats":
		if store == nil {
			return jsonError("memory store is disabled")
		}
		ticker := normalizeTicker(strArg(args, "ticker"))
		episodes := store.ListEpisodes(ticker)
		return marshalJSON(computeCalibrationSummary(ticker, episodes, store.Stats()))

	default:
		return jsonError("unknown tool: " + name)
	}
}

func normalizeTicker(s string) string {
	return strings.ToUpper(strings.TrimSpace(s))
}

func normalizeCIK(s string) string {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return ""
	}
	for _, r := range trimmed {
		if r < '0' || r > '9' {
			return trimmed
		}
	}
	if len(trimmed) < 10 {
		return strings.Repeat("0", 10-len(trimmed)) + trimmed
	}
	return trimmed
}

func strPtrIfNonEmpty(s string) *string {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return nil
	}
	return &trimmed
}

func strArg(args map[string]any, key string) string {
	if args == nil {
		return ""
	}
	v, ok := args[key]
	if !ok || v == nil {
		return ""
	}
	s, ok := v.(string)
	if !ok {
		return ""
	}
	return s
}

func intArg(args map[string]any, key string, def, minVal, maxVal int) int {
	if args == nil {
		return def
	}
	v, ok := args[key]
	if !ok || v == nil {
		return def
	}
	var n int
	switch val := v.(type) {
	case int:
		n = val
	case int64:
		n = int(val)
	case float64:
		n = int(val)
	default:
		return def
	}
	if n < minVal {
		return minVal
	}
	if n > maxVal {
		return maxVal
	}
	return n
}

func jsonError(msg string) string {
	b, _ := json.Marshal(map[string]string{"error": msg})
	return string(b)
}

func marshalJSON(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return jsonError(err.Error())
	}
	return string(b)
}

func strSliceArg(args map[string]any, key string) []string {
	if args == nil {
		return nil
	}
	v, ok := args[key]
	if !ok || v == nil {
		return nil
	}
	switch items := v.(type) {
	case []string:
		return items
	case []any:
		out := make([]string, 0, len(items))
		for _, item := range items {
			if s, ok := item.(string); ok && strings.TrimSpace(s) != "" {
				out = append(out, strings.TrimSpace(s))
			}
		}
		return out
	default:
		return nil
	}
}

func floatArg(args map[string]any, key string, def, minVal, maxVal float64) float64 {
	if args == nil {
		return def
	}
	v, ok := args[key]
	if !ok || v == nil {
		return def
	}
	var f float64
	switch val := v.(type) {
	case float64:
		f = val
	case int:
		f = float64(val)
	case int64:
		f = float64(val)
	default:
		return def
	}
	if f < minVal {
		return minVal
	}
	if f > maxVal {
		return maxVal
	}
	return f
}

func computeCalibrationSummary(ticker string, episodes []Episode, stats MemoryStats) map[string]any {
	byRating := make(map[string]*RatingStats)
	sumReturns := make(map[string]float64)
	evaluated := 0
	hits := 0
	misses := 0
	neutrals := 0

	for _, ep := range episodes {
		if ep.EvaluatedAt == nil || ep.ActualReturnPct == nil {
			continue
		}
		evaluated++
		rating := strings.ToUpper(strings.TrimSpace(ep.Rating))
		rs, ok := byRating[rating]
		if !ok {
			rs = &RatingStats{}
			byRating[rating] = rs
		}
		rs.Total++
		sumReturns[rating] += *ep.ActualReturnPct
		switch strings.ToLower(strings.TrimSpace(ep.OutcomeStatus)) {
		case "hit":
			rs.Hits++
			hits++
		case "miss":
			rs.Misses++
			misses++
		default:
			rs.Neutrals++
			neutrals++
		}
	}

	finalByRating := make(map[string]RatingStats, len(byRating))
	for rating, rs := range byRating {
		if rs.Total > 0 {
			rs.HitRate = float64(rs.Hits) / float64(rs.Total)
			rs.AvgReturn = sumReturns[rating] / float64(rs.Total)
		}
		finalByRating[rating] = *rs
	}

	overallHitRate := 0.0
	if evaluated > 0 {
		overallHitRate = float64(hits) / float64(evaluated)
	}

	return map[string]any{
		"ticker":             ticker,
		"total_episodes":     len(episodes),
		"evaluated_episodes": evaluated,
		"hits":               hits,
		"misses":             misses,
		"neutrals":           neutrals,
		"overall_hit_rate":   overallHitRate,
		"by_rating":          finalByRating,
		"memory_stats":       stats,
	}
}

func formatAPIResponse(statusCode int, body []byte, err error) string {
	if err != nil {
		return jsonError(err.Error())
	}
	text := string(body)
	if len(text) > maxToolResponseBytes {
		text = text[:maxToolResponseBytes] + "\n... [truncated due to size]"
	}
	if statusCode < 200 || statusCode >= 300 {
		b, _ := json.Marshal(map[string]any{
			"error":       fmt.Sprintf("HTTP %d", statusCode),
			"status_code": statusCode,
			"body":        text,
		})
		return string(b)
	}
	if text == "" {
		return "{}"
	}
	return text
}
