package main

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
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

func TestRunPriceVolatilityAnalysis_ErrorsWhenPythonMissing(t *testing.T) {
	t.Setenv("QUANT_PYTHON", "/nonexistent/python")
	defer closeQuantPool()
	out := runPriceVolatilityAnalysis(context.Background(), "AAPL", 365, nil)
	var payload map[string]string
	if err := json.Unmarshal([]byte(out), &payload); err != nil {
		t.Fatalf("expected JSON error, got %q: %v", out, err)
	}
	if !strings.Contains(payload["error"], "quant") {
		t.Fatalf("expected clear quant setup error, got %q", payload["error"])
	}
}

func TestQuantPool_ConcurrentGoroutines(t *testing.T) {
	if !quantAvailable() {
		t.Skip("quant/.venv not available")
	}
	t.Setenv("QUANT_WORKERS", "2")
	defer closeQuantPool()

	bars := makeQuantTestBars(220, 100.0)
	const n = 4
	var wg sync.WaitGroup
	errs := make(chan error, n)

	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, err := runQuantPython(context.Background(), quantRequest{
				Action:       "volatility_quant",
				Ticker:       "AAPL",
				LookbackDays: 365,
				Bars:         bars,
			})
			if err != nil {
				errs <- err
				return
			}
			var parsed map[string]any
			if err := json.Unmarshal([]byte(out), &parsed); err != nil {
				errs <- err
				return
			}
			if parsed["engine"] != "python-quant" {
				errs <- err
			}
		}()
	}
	wg.Wait()
	close(errs)

	for err := range errs {
		if err != nil {
			t.Fatalf("concurrent quant pool call failed: %v", err)
		}
	}
}

func TestQuantPool_CleanShutdownAndErrorRecovery(t *testing.T) {
	if !quantAvailable() {
		t.Skip("quant/.venv not available")
	}
	t.Setenv("QUANT_WORKERS", "1")
	defer closeQuantPool()

	// App-level error must keep the worker alive for subsequent calls.
	_, err := runQuantPython(context.Background(), quantRequest{
		Action: "unknown_action",
		Ticker: "AAPL",
	})
	if err == nil {
		t.Fatal("expected error for unknown_action")
	}

	out, err := runQuantPython(context.Background(), quantRequest{
		Action: "ping",
	})
	if err != nil {
		t.Fatalf("expected worker to stay alive after app error, got: %v", err)
	}
	if !strings.Contains(out, "ok") {
		t.Fatalf("expected ping ok response, got %q", out)
	}

	closeQuantPool()
	if globalQuantP != nil {
		t.Fatal("expected globalQuantP to be nil after closeQuantPool")
	}
}

func TestRunQuantPython_RiskFreeRatePassthrough(t *testing.T) {
	if !quantAvailable() {
		t.Skip("quant/.venv not available")
	}
	defer closeQuantPool()

	bars := makeQuantTestBars(220, 100.0)
	rf := 4.25
	out, err := runQuantPython(context.Background(), quantRequest{
		Action:          "volatility_quant",
		Ticker:          "AAPL",
		LookbackDays:    365,
		RiskFreeRatePct: &rf,
		Bars:            bars,
	})
	if err != nil {
		t.Fatalf("runQuantPython with risk_free_rate_pct failed: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(out), &parsed); err != nil {
		t.Fatalf("invalid JSON: %v", err)
	}
	if parsed["risk_free_rate_pct"] != 4.25 {
		t.Fatalf("expected risk_free_rate_pct=4.25, got %v", parsed["risk_free_rate_pct"])
	}
}

func TestRunQuantBundle_SingleRPC(t *testing.T) {
	if !quantAvailable() {
		t.Skip("quant/.venv not available")
	}
	defer closeQuantPool()

	bars := makeQuantTestBars(220, 100.0)
	rf := 4.25
	out, err := runQuantPython(context.Background(), quantRequest{
		Action:          "full_quant_bundle",
		Ticker:          "AAPL",
		LookbackDays:    365,
		Timeframe:       "quarterly",
		Limit:           4,
		RiskFreeRatePct: &rf,
		Bars:            bars,
	})
	if err != nil {
		t.Fatalf("full_quant_bundle RPC failed: %v", err)
	}
	var bundle quantBundleResult
	if err := json.Unmarshal([]byte(out), &bundle); err != nil {
		t.Fatalf("unmarshal quantBundleResult: %v (%s)", err, out)
	}
	if bundle.Ticker != "AAPL" {
		t.Errorf("expected bundle.Ticker=AAPL, got %q", bundle.Ticker)
	}
	if len(bundle.Volatility) == 0 || len(bundle.Financials) == 0 || len(bundle.Ratios) == 0 || len(bundle.Valuation) == 0 || len(bundle.OptionsIV) == 0 {
		t.Fatalf("expected non-empty volatility, financials, ratios, valuation, and options_iv sections in bundle, got %s", out)
	}
	var volMap map[string]any
	if err := json.Unmarshal(bundle.Volatility, &volMap); err != nil {
		t.Fatalf("unmarshal bundle.Volatility: %v", err)
	}
	if volMap["engine"] != "python-quant" {
		t.Errorf("expected volatility.engine=python-quant, got %v", volMap["engine"])
	}
}
