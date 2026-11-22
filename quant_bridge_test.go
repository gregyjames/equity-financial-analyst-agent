package main

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func makeQuantTestBars(n int, startPrice float64) []priceBar {
	bars := make([]priceBar, 0, n)
	price := startPrice
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	for i := 0; i < n; i++ {
		delta := 0.002 + 0.01*math.Sin(float64(i)*0.3)
		price *= (1.0 + delta)
		bars = append(bars, priceBar{
			Date:   start.AddDate(0, 0, i).Format("2006-01-02"),
			Open:   price * 0.995,
			High:   price * 1.01,
			Low:    price * 0.99,
			Close:  price,
			Volume: float64(1_000_000 + (i%10)*50_000),
		})
	}
	return bars
}

func TestFindQuantPython_EnvOverride(t *testing.T) {
	// Ensure quant/engine.py exists or skip if running from a different directory
	if _, err := os.Stat(filepath.Join("quant", "engine.py")); err != nil {
		t.Skip("quant/engine.py not present yet")
	}
	t.Setenv("QUANT_PYTHON", "/usr/bin/python3")
	py, script, ok := findQuantPython()
	if !ok {
		t.Fatal("expected findQuantPython to succeed with QUANT_PYTHON override")
	}
	if py != "/usr/bin/python3" {
		t.Errorf("expected /usr/bin/python3, got %q", py)
	}
	if script != filepath.Join("quant", "engine.py") {
		t.Errorf("unexpected script path: %q", script)
	}
}

func TestRunQuantPython_OfflineSyntheticBars(t *testing.T) {
	if !quantAvailable() {
		t.Skip("quant/.venv not available")
	}
	bars := makeQuantTestBars(220, 100.0)
	out, err := runQuantPython(context.Background(), quantRequest{
		Action:       "volatility_quant",
		Ticker:       "AAPL",
		LookbackDays: 365,
		Bars:         bars,
	})
	if err != nil {
		t.Fatalf("runQuantPython failed: %v", err)
	}

	var parsed map[string]any
	if err := json.Unmarshal([]byte(out), &parsed); err != nil {
		t.Fatalf("invalid JSON from quant engine: %v (%s)", err, out)
	}
	if parsed["engine"] != "python-quant" {
		t.Errorf("expected engine=python-quant, got %v", parsed["engine"])
	}
	for _, key := range []string{
		"latest_close",
		"atr_14",
		"sma_50",
		"sma_200",
		"var_95_daily_pct",
		"cvar_95_daily_pct",
		"garch_vol_annualized_pct",
		"hmm_regime",
	} {
		if _, ok := parsed[key]; !ok {
			t.Errorf("missing expected key %q in python quant output: %s", key, out)
		}
	}
}

func TestRunPriceVolatilityAnalysis_FallsBackToGoWhenPythonMissing(t *testing.T) {
	// Point QUANT_PYTHON to a nonexistent binary in a temp dir check?
	// runPriceVolatilityAnalysis with nil Massive client and disabled Python returns MASSIVE_API_KEY error.
	t.Setenv("QUANT_PYTHON", "/nonexistent/python")
	out := runPriceVolatilityAnalysis(context.Background(), nil, "AAPL", 365)
	if !strings.Contains(out, "error") {
		t.Fatalf("expected error JSON when both Massive and Python fail/nil, got %q", out)
	}
}
