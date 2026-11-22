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
		"get_technical_indicators",
		"get_short_interest",
		"get_corporate_actions",
		"get_macro_context",
		"recall_memory",
		"save_memory_fact",
		"save_lesson",
		"get_calibration_stats",
	}
	if len(tools) != len(expected) {
		t.Fatalf("expected %d tools, got %d", len(expected), len(tools))
	}

	got := make(map[string]bool, len(tools))
	for _, tool := range tools {
		if tool.Function == nil || tool.Function.Name == nil {
			t.Fatal("tool missing Function or Name")
		}
		if tool.Function.Description == nil || strings.TrimSpace(*tool.Function.Description) == "" {
			t.Fatalf("tool %q missing Description", *tool.Function.Name)
		}
		got[*tool.Function.Name] = true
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
			"get_financials",
			"get_financial_ratios",
			"get_stock_news",
			"get_related_tickers",
			"get_10k_sections",
			"get_8k_filings",
			"get_insider_activity",
			"get_13f_holdings",
			"analyze_price_volatility",
			"get_technical_indicators",
			"get_short_interest",
			"get_corporate_actions",
			"get_macro_context",
		} {
			out := executeTool(ctx, nil, name, map[string]any{"ticker": "AAPL"})
			var payload map[string]string
			if err := json.Unmarshal([]byte(out), &payload); err != nil {
				t.Fatalf("%s: expected JSON error, got %q: %v", name, out, err)
			}
