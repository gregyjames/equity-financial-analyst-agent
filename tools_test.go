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
	if eagerCount != 7 || deferredCount != 13 {
		t.Fatalf("expected 7 eager and 13 deferred tools, got eager=%d deferred=%d", eagerCount, deferredCount)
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
		if _, err := time.Parse(time.RFC3339, out); err != nil {
			t.Fatalf("expected RFC3339 timestamp, got %q: %v", out, err)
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
