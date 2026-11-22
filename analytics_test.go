package main

import (
	"fmt"
	"math"
	"testing"
	"time"
)

func TestComputeVolatilityMetrics_InsufficientBars(t *testing.T) {
	_, err := computeVolatilityMetrics("AAPL", []priceBar{{Date: "2026-01-02", Close: 100}})
	if err == nil {
		t.Fatal("expected error when fewer than 2 bars are provided")
	}
}

func TestComputeVolatilityMetrics_SyntheticSeries(t *testing.T) {
	// Build 60 trading days: first 30 rise smoothly, next 15 drop (creating a clear drawdown),
	// final 15 recover partially.
	start := time.Date(2026, 1, 2, 0, 0, 0, 0, time.UTC)
	bars := make([]priceBar, 0, 60)
	price := 100.0
	for i := range 60 {
		switch {
		case i == 0:
			price = 100.0
		case i < 30:
			price *= 1.01
		case i < 45:
			price *= 0.98
		default:
			price *= 1.005
		}
		d := start.AddDate(0, 0, i).Format("2006-01-02")
		bars = append(bars, priceBar{
			Date:   d,
			Open:   price * 0.995,
			High:   price * 1.01,
			Low:    price * 0.99,
			Close:  price,
			Volume: 1_000_000 + float64(i*10_000),
		})
	}

	rep, err := computeVolatilityMetrics("TEST", bars)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if rep.Ticker != "TEST" || rep.BarsAnalyzed != 60 {
		t.Fatalf("unexpected header: %+v", rep)
	}
	if rep.ReturnsPct.OneWeek == nil || rep.ReturnsPct.OneMonth == nil {
		t.Fatal("expected 1W and 1M returns to be populated for 60 bars")
	}
	if rep.ReturnsPct.ThreeMonth != nil {
		t.Fatal("expected 3M return to be nil for 60 bars (< 63)")
	}
	if rep.AnnualizedVol20DPct == nil || *rep.AnnualizedVol20DPct <= 0 {
		t.Fatalf("expected positive 20D annualized vol, got %v", rep.AnnualizedVol20DPct)
	}
	if rep.AnnualizedVol60DPct != nil {
		t.Fatalf("expected nil 60D vol for 59 returns, got %v", *rep.AnnualizedVol60DPct)
	}
	if rep.ATR14 == nil || *rep.ATR14 <= 0 || rep.ATR14Pct == nil {
		t.Fatalf("expected positive ATR14, got %v / %v", rep.ATR14, rep.ATR14Pct)
	}
	if rep.SMA50 == nil || rep.SMA200 != nil {
		t.Fatalf("expected SMA50 populated and SMA200 nil, got %v / %v", rep.SMA50, rep.SMA200)
	}
	if rep.TrendSignal != "insufficient_history" {
		t.Fatalf("expected insufficient_history without SMA200, got %q", rep.TrendSignal)
	}
	if rep.MaxDrawdownPct >= 0 {
		t.Fatalf("expected negative max drawdown, got %v", rep.MaxDrawdownPct)
	}
	if rep.MaxDrawdownPeakDate != bars[29].Date {
		t.Errorf("expected peak date %s, got %s", bars[29].Date, rep.MaxDrawdownPeakDate)
	}
	if rep.MaxDrawdownTroughDate != bars[44].Date {
		t.Errorf("expected trough date %s, got %s", bars[44].Date, rep.MaxDrawdownTroughDate)
	}
	// 29 up days + 15 recovery up days = 44 positive days out of 59 returns
	wantPos := math.Round(44.0/59.0*100*100) / 100
	if math.Abs(rep.PositiveDaysPct-wantPos) > 0.02 {
		t.Errorf("PositiveDaysPct = %.2f, want %.2f", rep.PositiveDaysPct, wantPos)
	}
	if rep.VolatilityRegime == "" {
		t.Error("expected non-empty VolatilityRegime")
	}
}

func TestClassifyVolatilityRegime(t *testing.T) {
	cases := []struct {
		vol  float64
		want string
	}{
		{12.5, "low"},
		{25.0, "moderate"},
		{42.0, "high"},
		{65.0, "extreme"},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("%.1f", tc.vol), func(t *testing.T) {
			if got := classifyVolatilityRegime(tc.vol); got != tc.want {
				t.Errorf("classifyVolatilityRegime(%v) = %q, want %q", tc.vol, got, tc.want)
			}
		})
	}
}

func TestClassifyTrendAndLongHistory(t *testing.T) {
	if got := classifyTrend(100, nil, floatPtr(90)); got != "insufficient_history" {
		t.Errorf("expected insufficient_history, got %q", got)
	}
	if got := classifyTrend(120, floatPtr(110), floatPtr(100)); got != "bullish_above_50_200" {
		t.Errorf("expected bullish_above_50_200, got %q", got)
	}
	if got := classifyTrend(105, floatPtr(110), floatPtr(100)); got != "golden_cross_pullback" {
		t.Errorf("expected golden_cross_pullback, got %q", got)
	}
	if got := classifyTrend(85, floatPtr(90), floatPtr(100)); got != "bearish_below_50_200" {
		t.Errorf("expected bearish_below_50_200, got %q", got)
	}
	if got := classifyTrend(105, floatPtr(95), floatPtr(100)); got != "mixed" {
		t.Errorf("expected mixed, got %q", got)
	}

	// >= 253 bars to exercise SMA200, 1Y return, and periodLow when bars[0].Low == 0.
	start := time.Date(2025, 1, 2, 0, 0, 0, 0, time.UTC)
	bars := make([]priceBar, 0, 260)
	price := 100.0
	for i := range 260 {
		price *= 1.001
		low := price * 0.99
		if i == 0 {
			low = 0 // Verify zero low on first bar does not stick periodLow at 0.
		}
		bars = append(bars, priceBar{
			Date:   start.AddDate(0, 0, i).Format("2006-01-02"),
			Open:   price * 0.995,
			High:   price * 1.01,
			Low:    low,
			Close:  price,
			Volume: 1_000_000,
		})
	}

	rep, err := computeVolatilityMetrics("LONG", bars)
	if err != nil {
		t.Fatalf("computeVolatilityMetrics 260 bars failed: %v", err)
	}
	if rep.PeriodLow <= 0 {
		t.Fatalf("expected positive PeriodLow even when bars[0].Low==0, got %v", rep.PeriodLow)
	}
	if rep.SMA200 == nil || *rep.SMA200 <= 0 {
		t.Fatalf("expected SMA200 populated for 260 bars, got %v", rep.SMA200)
	}
	if rep.ReturnsPct.OneYear == nil || *rep.ReturnsPct.OneYear <= 0 {
		t.Fatalf("expected positive 1Y return for 260 bars, got %v", rep.ReturnsPct.OneYear)
	}
	if rep.TrendSignal != "bullish_above_50_200" {
		t.Fatalf("expected bullish_above_50_200, got %q", rep.TrendSignal)
	}
}
