package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestToolDeclarations(t *testing.T) {
	tools := toolDeclarations()
	expected := []string{
		"get_current_time",
		"get_ticker_overview",
		"get_stock_price_history",
		"get_stock_snapshot",
		"get_financials",
		"get_financial_ratios",
		"get_stock_news",
		"get_related_tickers",
		"get_10k_sections",
		"get_8k_filings",
		"get_insider_activity",
		"get_13f_holdings",
		"analyze_price_volatility",
		"get_short_interest",
		"get_corporate_actions",
		"get_valuation_analysis",
		"get_options_iv",
		"get_macro_context",
		"recall_memory",
		"save_memory_fact",
		"save_lesson",
		"get_calibration_stats",
	}
	if len(tools) != len(expected)+1 {
		t.Fatalf("expected %d tool entries (ToolSearch + %d functions), got %d", len(expected)+1, len(expected), len(tools))
	}

	got := make(map[string]bool, len(expected))
	hasToolSearch := false
	eagerCount := 0
	deferredCount := 0
	for _, tool := range tools {
		if tool.ToolSearch != nil {
			hasToolSearch = true
			continue
		}
		if tool.Function == nil || tool.Function.Name == nil {
			t.Fatal("tool missing Function or Name")
		}
		if tool.Function.Description == nil || strings.TrimSpace(*tool.Function.Description) == "" {
			t.Fatalf("tool %q missing Description", *tool.Function.Name)
		}
		if tool.Function.DeferLoading != nil && *tool.Function.DeferLoading {
			deferredCount++
			if tool.Function.ShortDescription == nil || strings.TrimSpace(*tool.Function.ShortDescription) == "" {
				t.Fatalf("deferred tool %q missing ShortDescription", *tool.Function.Name)
			}
		} else {
			eagerCount++
		}
		got[*tool.Function.Name] = true
	}
	if !hasToolSearch {
		t.Fatal("expected ToolSearch tool in toolDeclarations")
	}
	if eagerCount != 11 || deferredCount != 11 {
		t.Fatalf("expected 11 eager and 11 deferred tools, got eager=%d deferred=%d", eagerCount, deferredCount)
	}

	for _, name := range expected {
		if !got[name] {
			t.Errorf("missing expected tool declaration: %s", name)
		}
	}
}

func TestExecuteTool(t *testing.T) {
	ctx := context.Background()

	t.Run("get_current_time", func(t *testing.T) {
		out := executeTool(ctx, nil, "get_current_time", nil)
		if !strings.Contains(out, "(America/New_York)") {
			t.Fatalf("expected America/New_York timezone in %q", out)
		}
		parts := strings.SplitN(out, " | UTC: ", 2)
		if len(parts) != 2 {
			t.Fatalf("expected ' | UTC: ' separator in %q", out)
		}
		if _, err := time.Parse(time.RFC3339, parts[1]); err != nil {
			t.Fatalf("expected RFC3339 UTC timestamp in %q: %v", out, err)
		}
	})

	t.Run("unknown_tool", func(t *testing.T) {
		out := executeTool(ctx, nil, "does_not_exist", nil)
		var payload map[string]string
		if err := json.Unmarshal([]byte(out), &payload); err != nil {
			t.Fatalf("expected JSON error, got %q: %v", out, err)
		}
		if !strings.Contains(payload["error"], "unknown tool") {
			t.Fatalf("unexpected error: %v", payload)
		}
	})

	t.Run("nil_massive_client", func(t *testing.T) {
		for _, name := range []string{
			"get_ticker_overview",
			"get_stock_price_history",
			"get_stock_snapshot",
			"get_stock_news",
			"get_related_tickers",
			"get_10k_sections",
			"get_8k_filings",
			"get_insider_activity",
			"get_13f_holdings",
			"get_short_interest",
			"get_corporate_actions",
			"get_macro_context",
		} {
			out := executeTool(ctx, nil, name, map[string]any{"ticker": "AAPL"})
			var payload map[string]string
			if err := json.Unmarshal([]byte(out), &payload); err != nil {
				t.Fatalf("%s: expected JSON error, got %q: %v", name, out, err)
			}
			if payload["error"] != "MASSIVE_API_KEY is not set" {
				t.Fatalf("%s: expected MASSIVE_API_KEY error, got %q", name, payload["error"])
			}
		}
	})

	t.Run("nil_memory_store", func(t *testing.T) {
		for _, name := range []string{
			"recall_memory",
			"save_memory_fact",
			"save_lesson",
			"get_calibration_stats",
		} {
			out := executeToolWithMemory(ctx, nil, nil, name, map[string]any{"ticker": "AAPL"})
			var payload map[string]string
			if err := json.Unmarshal([]byte(out), &payload); err != nil {
				t.Fatalf("%s: expected JSON error, got %q: %v", name, out, err)
			}
			if payload["error"] != "memory store is disabled" {
				t.Fatalf("%s: expected memory disabled error, got %q", name, payload["error"])
			}
		}
	})
}

func TestIntArgBounds(t *testing.T) {
	if got := intArg(nil, "limit", 10, 1, 25); got != 10 {
		t.Fatalf("nil args: expected 10, got %d", got)
	}
	if got := intArg(map[string]any{"limit": float64(0)}, "limit", 10, 1, 25); got != 1 {
		t.Fatalf("below min: expected 1, got %d", got)
	}
	if got := intArg(map[string]any{"limit": float64(999)}, "limit", 10, 1, 25); got != 25 {
		t.Fatalf("above max: expected 25, got %d", got)
	}
	if got := intArg(map[string]any{"limit": float64(15)}, "limit", 10, 1, 25); got != 15 {
		t.Fatalf("in range: expected 15, got %d", got)
	}
	if got := intArg(map[string]any{"limit": "bad"}, "limit", 10, 1, 25); got != 10 {
		t.Fatalf("wrong type: expected default 10, got %d", got)
	}
}

func TestNormalizeCIK(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"   ", ""},
		{"1067983", "0001067983"},
		{"0001067983", "0001067983"},
		{" 320193 ", "0000320193"},
	}
	for _, tc := range cases {
		if got := normalizeCIK(tc.in); got != tc.want {
			t.Errorf("normalizeCIK(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestBuildAnalysisPrompt(t *testing.T) {
	got := buildAnalysisPrompt(" aapl ")
	for _, want := range []string{"AAPL", "moats", "volatility", "BUY, HOLD, or SELL"} {
		if !strings.Contains(got, want) {
			t.Errorf("buildAnalysisPrompt missing %q in %q", want, got)
		}
	}
}

func TestCompactNewsAnd10KResponses(t *testing.T) {
	longDesc := strings.Repeat("A", 500)
	newsRaw := `{"results":[{"published_utc":"2026-11-20T10:00:00Z","title":"Earnings Beat","description":"` + longDesc + `","image_url":"https://img.example/1.png","publisher":{"name":"Reuters","logo_url":"https://logo"}}],"next_url":"https://next"}`
	compactedNews := string(compactNewsResponse([]byte(newsRaw)))
	if strings.Contains(compactedNews, "image_url") || strings.Contains(compactedNews, "next_url") {
		t.Fatalf("expected compactNewsResponse to strip image_url and next_url, got %s", compactedNews)
	}
	if len(compactedNews) >= len(newsRaw) {
		t.Fatalf("expected compactNewsResponse to shrink payload (%d >= %d)", len(compactedNews), len(newsRaw))
	}

	long10K := strings.Repeat("B", 20000)
	tenKRaw := `{"results":[{"ticker":"AAPL","section":"business","text":"` + long10K + `"}]}`
	compacted10K := string(compact10KResponse([]byte(tenKRaw)))
	if !strings.Contains(compacted10K, "[truncated]") || len(compacted10K) >= len(tenKRaw) {
		t.Fatalf("expected compact10KResponse to cap section text at 15KB, len=%d", len(compacted10K))
	}
}

func TestCompactTabularMassiveAnd8KResponses(t *testing.T) {
	insiderRaw := `{"status":"OK","request_id":"req-123","next_url":"https://api.massive.com/next","results":[` +
		`{"id":"id-1","cik":"0000320193","filing_date":"2026-11-15","transaction_date":"2026-11-14","ticker":"AAPL","insider_name":"Tim Cook","title":"CEO","transaction_code":"S","shares":50000,"price_per_share":210.25,"total_value":10512500},` +
		`{"id":"id-2","cik":"0000320193","filing_date":"2026-11-10","transaction_date":"2026-11-09","ticker":"AAPL","insider_name":"Luca Maestri","title":"CFO","transaction_code":"S","shares":25000,"price_per_share":208.10,"total_value":5202500}` +
		`]}`
	insiderTable := string(compactInsiderResponse([]byte(insiderRaw)))
	if !strings.HasPrefix(insiderTable, "| filing_date | transaction_date | ticker | insider_name |") {
		t.Fatalf("expected Markdown table header for insider activity, got:\n%s", insiderTable)
	}
	if strings.Contains(insiderTable, "request_id") || strings.Contains(insiderTable, "next_url") || strings.Contains(insiderTable, "0000320193") {
		t.Fatalf("expected metadata stripped from insider table, got:\n%s", insiderTable)
	}
	if len(insiderTable) >= len(insiderRaw) {
		t.Fatalf("expected insider Markdown table to save bytes (%d >= %d)", len(insiderTable), len(insiderRaw))
	}

	shortRaw := `{"status":"OK","request_id":"req-456","next_url":"https://api.massive.com/next","results":[` +
		`{"settlement_date":"2026-11-15","ticker":"AAPL","short_interest":120500000,"avg_daily_volume":45000000,"days_to_cover":2.68},` +
		`{"settlement_date":"2026-10-31","ticker":"AAPL","short_interest":118000000,"avg_daily_volume":44000000,"days_to_cover":2.68}` +
		`]}`
	shortTable := string(compactShortInterestResponse([]byte(shortRaw)))
	if !strings.Contains(shortTable, "| settlement_date | ticker | short_interest | avg_daily_volume | days_to_cover |") {
		t.Fatalf("expected short interest Markdown table header, got:\n%s", shortTable)
	}
	if len(shortTable) >= len(shortRaw) {
		t.Fatalf("expected short interest table to save bytes (%d >= %d)", len(shortTable), len(shortRaw))
	}

	divRaw := `{"status":"OK","request_id":"req-789","next_url":"https://api.massive.com/next","results":[` +
		`{"id":"div-1","ex_dividend_date":"2026-11-08","pay_date":"2026-11-14","ticker":"AAPL","cash_amount":0.25,"currency":"USD","dividend_type":"CD","frequency":4}` +
		`]}`
	divTable := string(compactCorporateActionsResponse([]byte(divRaw)))
	if !strings.Contains(divTable, "| ex_dividend_date | pay_date | ticker | cash_amount |") {
		t.Fatalf("expected dividends Markdown table header, got:\n%s", divTable)
	}
	if len(divTable) >= len(divRaw) {
		t.Fatalf("expected dividends table to save bytes (%d >= %d)", len(divTable), len(divRaw))
	}

	disclosuresRaw := `{"status":"OK","request_id":"req-8k","results":[` +
		`{"accession_number":"0001","filing_date":"2026-11-01","ticker":"AAPL","item_code":"2.02","item_title":"Results of Operations","description":"Q4 earnings release | beat consensus"}` +
		`]}`
	disclosuresTable := string(compact8KDisclosuresResponse([]byte(disclosuresRaw)))
	if !strings.Contains(disclosuresTable, "| filing_date | ticker | item_code | item_title | description |") || !strings.Contains(disclosuresTable, `\| beat consensus`) {
		t.Fatalf("expected 8-K disclosures Markdown table with escaped pipe, got:\n%s", disclosuresTable)
	}

	long8K := strings.Repeat("C", 12000)
	eightKTextRaw := `{"request_id":"r1","next_url":"https://next","results":[{"ticker":"AAPL","filing_date":"2026-11-01","text":"` + long8K + `"}]}`
	compacted8KText := string(compact8KTextResponse([]byte(eightKTextRaw)))
	if !strings.Contains(compacted8KText, "[truncated]") || len(compacted8KText) >= len(eightKTextRaw) {
		t.Fatalf("expected compact8KTextResponse to cap text at 8KB, len=%d", len(compacted8KText))
	}

	// Verify graceful fallback on non-JSON
	malformed := []byte("not-json")
	if string(compactInsiderResponse(malformed)) != "not-json" {
		t.Fatalf("expected malformed JSON to return unchanged")
	}
}
