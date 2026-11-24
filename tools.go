package main

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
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
		ix.NewTool(ix.ToolSearch{}),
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
			Name:             genai.Ptr("get_stock_price_history"),
			ShortDescription: genai.Ptr("Historical OHLCV aggregate bars for a stock over a date range."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve historical OHLCV aggregate bars for a stock ticker over a date range."),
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
			Description: genai.Ptr("Retrieve company financial statements ('all' for a compact 3-statement snapshot in 1 call, or 'income_statement', 'balance_sheet', 'cash_flow') sorted most recent first, powered by Python yfinance."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"statement": map[string]any{
						"type":        "string",
						"enum":        []string{"all", "income_statement", "balance_sheet", "cash_flow"},
						"description": "Financial statement type to retrieve. Use 'all' (recommended) to fetch core income, balance sheet, and cash flow lines in one call.",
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
			Description: genai.Ptr("Retrieve valuation, profitability, liquidity, and leverage ratios for a stock ticker, powered by Python yfinance."),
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
			Name:             genai.Ptr("get_stock_news"),
			ShortDescription: genai.Ptr("Recent news headlines, summaries, and sentiment for a ticker."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve recent news articles, summaries, and sentiment, optionally filtered by ticker."),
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
			Name:             genai.Ptr("get_related_tickers"),
			ShortDescription: genai.Ptr("Peer and competitor ticker symbols for a company."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve peer or related company tickers for comparative analysis."),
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
			Name:             genai.Ptr("get_10k_sections"),
			ShortDescription: genai.Ptr("Plain-text Business and Risk Factors extracts from SEC 10-K filings."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve clean plain-text extracts from annual 10-K SEC filings, such as Business and Risk Factors."),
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
						"description": "Maximum number of section records to return (1-10). Defaults to 1.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:             genai.Ptr("get_8k_filings"),
			ShortDescription: genai.Ptr("Material event disclosures and text from SEC Form 8-K filings."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve material current event disclosures or plain-text items from SEC Form 8-K filings."),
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
			Name:             genai.Ptr("get_insider_activity"),
			ShortDescription: genai.Ptr("Corporate insider buying/selling summary and Form 4 transactions."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve corporate insider buying/selling activity (daily aggregated summary or individual Form 4 transactions)."),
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
			Name:             genai.Ptr("get_13f_holdings"),
			ShortDescription: genai.Ptr("Quarterly institutional manager holdings from SEC Form 13-F by CIK."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve quarterly institutional holdings from SEC Form 13-F filings for a given institutional manager CIK."),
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
			Description: genai.Ptr("Compute quantitative performance, annualized volatility (20D/60D/full), GARCH(1,1) conditional vol, absolute & HMM regimes, max drawdown, Wilder ATR-14, SMA 50/200, RSI/MACD/ADX, VaR/CVaR, Sharpe/Sortino/Calmar, CAPM Beta, and Volume Profile institutional levels (POC, VAH, VAL, HVN congestion zones, LVN air pockets, nearest support/resistance)."),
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
					"risk_free_rate_pct": map[string]any{
						"type":        "number",
						"description": "Optional annualized risk-free rate in % for Sharpe/Sortino (e.g. 4.25). If omitted, defaults to live 13-week T-bill yield (^IRX) from yfinance.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:             genai.Ptr("get_short_interest"),
			ShortDescription: genai.Ptr("FINRA short interest, days-to-cover, or daily short sale volume."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve FINRA bi-weekly short interest & days-to-cover ('interest') or daily off-exchange short sale volume ('volume')."),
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
			Name:             genai.Ptr("get_corporate_actions"),
			ShortDescription: genai.Ptr("Historical cash dividends or stock split events for a ticker."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve historical cash dividend distributions ('dividends') or stock split events ('splits') for a ticker."),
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
			Name:             genai.Ptr("get_valuation_analysis"),
			ShortDescription: genai.Ptr("WACC, Bear/Base/Bull DCF matrix, Reverse-DCF implied FCF CAGR, and peer multiples."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Compute institutional valuation analysis for a stock ticker: CAPM WACC, 5-year Bear/Base/Bull DCF sensitivity matrix, Reverse-DCF implied 5-year FCF CAGR (via Brent root-finding), and relative peer valuation multiples vs peer medians."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"peers": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string"},
						"description": "Optional peer/competitor ticker symbols (up to 5, e.g. [\"MSFT\", \"GOOGL\"]) for relative valuation multiples.",
					},
					"risk_free_rate_pct": map[string]any{
						"type":        "number",
						"description": "Optional annualized risk-free rate in % for CAPM WACC (e.g. 4.25). Defaults to live 10-Year Treasury yield (^TNX).",
					},
					"extra_net_debt": map[string]any{
						"type":        "number",
						"description": "Optional pro-forma incremental net debt in USD (e.g. 2300000000 for a $2.3B cash/debt acquisition disclosed in 8-K/news) to include in DCF and Reverse-DCF enterprise-to-equity bridge.",
					},
					"forward_capex_pct": map[string]any{
						"type":        "number",
						"description": "Optional forward Year-1 Capex-to-revenue ratio (e.g. 0.40 for 40%) for the two-stage Capex-cycle DCF when live management Capex guidance is materially above trailing TTM Capex intensity.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:             genai.Ptr("get_options_iv"),
			ShortDescription: genai.Ptr("Options chain ATM implied volatility, IV/GARCH ratio, put/call skew, and implied move."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Analyze the ~30-DTE options chain for a stock ticker: ATM Call/Put/Mid Implied Volatility (IV %), IV-to-GARCH ratio and regime (cheap_options / fair / rich_options), OTM Put/Call skew %, ATM straddle implied move ±%, and Put/Call open interest ratio."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL).",
					},
					"garch_vol_pct": map[string]any{
						"type":        "number",
						"description": "Optional annualized GARCH(1,1) volatility in % to compute IV-to-GARCH ratio and options richness regime.",
					},
				},
				"required": []string{"ticker"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:             genai.Ptr("get_macro_context"),
			ShortDescription: genai.Ptr("U.S. Treasury yield curve (1M-30Y) or Federal Reserve inflation data."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve U.S. macroeconomic data from Federal Reserve sources: Treasury yields (1M-30Y curve) or realized inflation indicators."),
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
			Name:             genai.Ptr("save_memory_fact"),
			ShortDescription: genai.Ptr("Save a durable company, moat, risk, valuation, catalyst, or macro fact to memory."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Persist a durable semantic fact (moat, risk, valuation, catalyst, or macro) into long-term agent memory."),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"ticker": map[string]any{
						"type":        "string",
						"description": "Stock ticker symbol (e.g. AAPL), or 'MACRO' / omit for macroeconomic facts.",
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
				"required": []string{"category", "content"},
			},
		}),
		ix.NewTool(ix.Function{
			Name:             genai.Ptr("save_lesson"),
			ShortDescription: genai.Ptr("Save a reusable procedural analytical rule or heuristic to memory."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Persist a reusable procedural analytical rule or heuristic into long-term agent memory."),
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
			Name:             genai.Ptr("get_calibration_stats"),
			ShortDescription: genai.Ptr("Historical hit rate, Brier score, and return calibration stats from past episodes."),
			DeferLoading:     genai.Ptr(true),
			Description:      genai.Ptr("Retrieve historical thesis calibration statistics (hit rate, average return by rating, and memory counts) from evaluated past episodes."),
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
		now := time.Now()
		loc, err := time.LoadLocation("America/New_York")
		if err != nil {
			loc = time.FixedZone("EST", -5*3600)
		}
		return fmt.Sprintf("%s | UTC: %s", now.In(loc).Format("2006-01-02 15:04 MST (America/New_York)"), now.UTC().Format(time.RFC3339))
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
		ticker := normalizeTicker(strArg(args, "ticker"))
		statement := strings.ToLower(strings.TrimSpace(strArg(args, "statement")))
		if ticker == "" || statement == "" {
			return jsonError("missing required parameters: ticker and statement are required")
		}
		timeframe := strings.ToLower(strings.TrimSpace(strArg(args, "timeframe")))
		if timeframe == "" {
			timeframe = "quarterly"
		}
		switch statement {
		case "all", "income_statement", "balance_sheet", "cash_flow":
		default:
			return jsonError(fmt.Sprintf("invalid statement %q: expected all, income_statement, balance_sheet, or cash_flow", statement))
		}
		limit := intArg(args, "limit", 4, 1, 20)
		out, err := runQuantPython(ctx, quantRequest{
			Action:    "financials",
			Ticker:    ticker,
			Statement: statement,
			Timeframe: timeframe,
			Limit:     limit,
		})
		if err != nil {
			return jsonError(fmt.Sprintf("%v (ensure quant/.venv is set up per README)", err))
		}
		return out

	case "get_financial_ratios":
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		out, err := runQuantPython(ctx, quantRequest{
			Action: "ratios",
			Ticker: ticker,
		})
		if err != nil {
			return jsonError(fmt.Sprintf("%v (ensure quant/.venv is set up per README)", err))
		}
		return out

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
		if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
			return formatAPIResponse(resp.StatusCode(), compactNewsResponse(resp.Body), nil)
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
		limit := intArg(args, "limit", 1, 1, 10)
		resp, err := c.GetStocksFilings10KVXSectionsWithResponse(ctx, &gen.GetStocksFilings10KVXSectionsParams{
			Ticker:  rest.Ptr(ticker),
			Section: sectionPtr,
			Limit:   rest.Ptr(limit),
			Sort:    rest.Ptr("period_end.desc"),
		})
		if err != nil {
			return formatAPIResponse(0, nil, err)
		}
		if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
			return formatAPIResponse(resp.StatusCode(), compact10KResponse(resp.Body), nil)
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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compact8KTextResponse(resp.Body), nil)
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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compact8KDisclosuresResponse(resp.Body), nil)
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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compactInsiderResponse(resp.Body), nil)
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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compactInsiderResponse(resp.Body), nil)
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
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		lookback := intArg(args, "lookback_days", 365, 30, 1095)
		rfPtr := optFloatArg(args, "risk_free_rate_pct", 0.0, 25.0)
		return runPriceVolatilityAnalysis(ctx, ticker, lookback, rfPtr)

	case "get_valuation_analysis":
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		peers := strSliceArg(args, "peers")
		for i, p := range peers {
			peers[i] = normalizeTicker(p)
		}
		rfPtr := optFloatArg(args, "risk_free_rate_pct", 0.0, 25.0)
		extraDebtPtr := optFloatArg(args, "extra_net_debt", -1e13, 1e13)
		forwardCapexPtr := optFloatArg(args, "forward_capex_pct", 0.05, 0.65)
		out, err := runQuantPython(ctx, quantRequest{
			Action:          "valuation",
			Ticker:          ticker,
			Peers:           peers,
			RiskFreeRatePct: rfPtr,
			ExtraNetDebt:    extraDebtPtr,
			ForwardCapexPct: forwardCapexPtr,
		})
		if err != nil {
			return jsonError(fmt.Sprintf("%v (ensure quant/.venv is set up per README)", err))
		}
		return out

	case "get_options_iv":
		ticker := normalizeTicker(strArg(args, "ticker"))
		if ticker == "" {
			return jsonError("missing required parameter: ticker")
		}
		garchPtr := optFloatArg(args, "garch_vol_pct", 0.0, 500.0)
		out, err := runQuantPython(ctx, quantRequest{
			Action:      "options_iv",
			Ticker:      ticker,
			GarchVolPct: garchPtr,
		})
		if err != nil {
			return jsonError(fmt.Sprintf("%v (ensure quant/.venv is set up per README)", err))
		}
		return out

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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compactShortInterestResponse(resp.Body), nil)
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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compactShortInterestResponse(resp.Body), nil)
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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compactCorporateActionsResponse(resp.Body), nil)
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
			if resp.StatusCode() >= 200 && resp.StatusCode() < 300 {
				return formatAPIResponse(resp.StatusCode(), compactCorporateActionsResponse(resp.Body), nil)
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
		if category == "" || content == "" || (ticker == "" && category != "macro") {
			return jsonError("missing required parameters: category, content, and ticker (unless category is macro) are required")
		}
		if ticker == "" && category == "macro" {
			ticker = "MACRO"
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
			Source:     "manual",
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
	if v := optFloatArg(args, key, minVal, maxVal); v != nil {
		return *v
	}
	return def
}

func optFloatArg(args map[string]any, key string, minVal, maxVal float64) *float64 {
	if args == nil {
		return nil
	}
	v, ok := args[key]
	if !ok || v == nil {
		return nil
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
		return nil
	}
	if f < minVal {
		f = minVal
	}
	if f > maxVal {
		f = maxVal
	}
	return &f
}

func computeCalibrationSummary(ticker string, episodes []Episode, stats MemoryStats) map[string]any {
	overallHitRate, brierScore, byRating, byConviction := ComputeCalibrationReportStats(episodes)
	evaluated := 0
	hits := 0
	misses := 0
	neutrals := 0
	for _, rs := range byRating {
		evaluated += rs.Total
		hits += rs.Hits
		misses += rs.Misses
		neutrals += rs.Neutrals
	}

	return map[string]any{
		"ticker":             ticker,
		"total_episodes":     len(episodes),
		"evaluated_episodes": evaluated,
		"hits":               hits,
		"misses":             misses,
		"neutrals":           neutrals,
		"overall_hit_rate":   overallHitRate,
		"brier_score":        brierScore,
		"by_rating":          byRating,
		"by_conviction":      byConviction,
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

const (
	maxNewsDescriptionChars = 280
	max10KSectionTextBytes  = 15000
	max8KTextBytes          = 8000
	maxTableCellChars       = 240
)

func compactNewsResponse(body []byte) []byte {
	var raw struct {
		Results []struct {
			PublishedUTC string `json:"published_utc"`
			Title        string `json:"title"`
			Description  string `json:"description"`
			Publisher    *struct {
				Name string `json:"name"`
			} `json:"publisher"`
			Insights []struct {
				Ticker             string `json:"ticker"`
				Sentiment          string `json:"sentiment"`
				SentimentReasoning string `json:"sentiment_reasoning,omitempty"`
			} `json:"insights"`
		} `json:"results"`
	}
	if err := json.Unmarshal(body, &raw); err != nil || raw.Results == nil {
		return body
	}

	type compactArticle struct {
		PublishedUTC string `json:"published_utc,omitempty"`
		Title        string `json:"title,omitempty"`
		Publisher    string `json:"publisher,omitempty"`
		Description  string `json:"description,omitempty"`
		Insights     any    `json:"insights,omitempty"`
	}
	items := make([]compactArticle, 0, len(raw.Results))
	for _, r := range raw.Results {
		desc := strings.TrimSpace(r.Description)
		if len(desc) > maxNewsDescriptionChars {
			desc = desc[:maxNewsDescriptionChars] + "..."
		}
		pub := ""
		if r.Publisher != nil {
			pub = r.Publisher.Name
		}
		var ins any
		if len(r.Insights) > 0 {
			ins = r.Insights
		}
		items = append(items, compactArticle{
			PublishedUTC: r.PublishedUTC,
			Title:        r.Title,
			Publisher:    pub,
			Description:  desc,
			Insights:     ins,
		})
	}
	out, err := json.Marshal(map[string]any{"results": items})
	if err != nil {
		return body
	}
	return out
}

func compact10KResponse(body []byte) []byte {
	var raw struct {
		Results []map[string]any `json:"results"`
	}
	if err := json.Unmarshal(body, &raw); err != nil || raw.Results == nil {
		return body
	}
	for _, item := range raw.Results {
		if text, ok := item["text"].(string); ok && len(text) > max10KSectionTextBytes {
			item["text"] = text[:max10KSectionTextBytes] + "\n... [truncated]"
		}
	}
	out, err := json.Marshal(map[string]any{"results": raw.Results})
	if err != nil {
		return body
	}
	return out
}

func compact8KTextResponse(body []byte) []byte {
	var raw struct {
		Results []map[string]any `json:"results"`
	}
	if err := json.Unmarshal(body, &raw); err != nil || raw.Results == nil {
		return body
	}
	for _, item := range raw.Results {
		delete(item, "request_id")
		delete(item, "next_url")
		if text, ok := item["text"].(string); ok && len(text) > max8KTextBytes {
			item["text"] = text[:max8KTextBytes] + "\n... [truncated]"
		}
	}
	out, err := json.Marshal(map[string]any{"results": raw.Results})
	if err != nil {
		return body
	}
	return out
}

func compact8KDisclosuresResponse(body []byte) []byte {
	return formatTabularMassiveResponse(body, []string{
		"filing_date", "period_end", "ticker", "form_type",
		"item_code", "item_title", "category", "description", "summary", "text",
	})
}

func compactInsiderResponse(body []byte) []byte {
	return formatTabularMassiveResponse(body, []string{
		"filing_date", "transaction_date", "ticker", "insider_name", "name",
		"reporting_owner_name", "title", "officer_title", "security_title",
		"transaction_code", "transaction_type", "acquisition_or_disposition",
		"shares", "transaction_shares", "price_per_share", "transaction_price_per_share",
		"total_value", "shares_owned_following_transaction",
	})
}

func compactShortInterestResponse(body []byte) []byte {
	return formatTabularMassiveResponse(body, []string{
		"settlement_date", "date", "ticker", "short_interest", "avg_daily_volume",
		"days_to_cover", "short_volume", "total_volume", "short_volume_ratio",
		"exempt_volume", "non_exempt_volume",
	})
}

func compactCorporateActionsResponse(body []byte) []byte {
	return formatTabularMassiveResponse(body, []string{
		"ex_dividend_date", "declaration_date", "record_date", "pay_date",
		"execution_date", "ticker", "cash_amount", "currency",
		"dividend_type", "frequency", "split_from", "split_to",
	})
}

var skippedTableMetaKeys = map[string]bool{
	"id":               true,
	"request_id":       true,
	"next_url":         true,
	"cik":              true,
	"accession_number": true,
	"filing_url":       true,
}

func formatTabularMassiveResponse(body []byte, preferredCols []string) []byte {
	var raw struct {
		Results []map[string]any `json:"results"`
	}
	if err := json.Unmarshal(body, &raw); err != nil || raw.Results == nil {
		return body
	}
	if len(raw.Results) == 0 {
		return []byte(`{"results":[]}`)
	}

	present := make(map[string]bool)
	for _, row := range raw.Results {
		for k, v := range row {
			if v != nil && fmt.Sprintf("%v", v) != "" {
				present[k] = true
			}
		}
	}

	var cols []string
	seen := make(map[string]bool)
	for _, col := range preferredCols {
		if present[col] {
			cols = append(cols, col)
			seen[col] = true
		}
	}

	var extra []string
	for k := range present {
		if !seen[k] && !skippedTableMetaKeys[k] {
			extra = append(extra, k)
		}
	}
	sort.Strings(extra)
	cols = append(cols, extra...)

	if len(cols) == 0 {
		return body
	}

	var sb strings.Builder
	sb.WriteString("| ")
	sb.WriteString(strings.Join(cols, " | "))
	sb.WriteString(" |\n|")
	for range cols {
		sb.WriteString(" --- |")
	}
	sb.WriteString("\n")

	for _, row := range raw.Results {
		sb.WriteString("| ")
		for i, col := range cols {
			if i > 0 {
				sb.WriteString(" | ")
			}
			sb.WriteString(formatTableCell(row[col]))
		}
		sb.WriteString(" |\n")
	}
	return []byte(strings.TrimSpace(sb.String()))
}

func formatTableCell(v any) string {
	if v == nil {
		return ""
	}
	var s string
	switch val := v.(type) {
	case string:
		s = val
	case float64, bool, int, int64:
		s = fmt.Sprintf("%v", val)
	default:
		if b, err := json.Marshal(val); err == nil {
			s = string(b)
		} else {
			s = fmt.Sprintf("%v", val)
		}
	}
	s = strings.Join(strings.Fields(s), " ")
	s = strings.ReplaceAll(s, "|", `\|`)
	if len(s) > maxTableCellChars {
		s = s[:maxTableCellChars] + "..."
	}
	return s
}
