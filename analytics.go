package main

import (
	"context"
	"fmt"
	"math"
)

type volumeProfileSummary struct {
	POC               float64   `json:"poc"`
	VAH               float64   `json:"vah"`
	VAL               float64   `json:"val"`
	PricePosition     string    `json:"price_position"`
	NearestSupport    *float64  `json:"nearest_support,omitempty"`
	NearestResistance *float64  `json:"nearest_resistance,omitempty"`
	HVNLevels         []float64 `json:"hvn_levels,omitempty"`
	LVNLevels         []float64 `json:"lvn_levels,omitempty"`
}

type volatilityReport struct {
	Ticker                string                `json:"ticker"`
	LatestClose           float64               `json:"latest_close"`
	AnnualizedVol20DPct   *float64              `json:"annualized_vol_20d_pct,omitempty"`
	AnnualizedVol60DPct   *float64              `json:"annualized_vol_60d_pct,omitempty"`
	AnnualizedVolFullPct  *float64              `json:"annualized_vol_full_pct,omitempty"`
	VolatilityRegime      string                `json:"volatility_regime"`
	MaxDrawdownPct        float64               `json:"max_drawdown_pct"`
	TrendSignal           string                `json:"trend_signal"`
	GarchVolAnnualizedPct *float64              `json:"garch_vol_annualized_pct,omitempty"`
	HMMRegime             string                `json:"hmm_regime,omitempty"`
	VolumeProfile         *volumeProfileSummary `json:"volume_profile,omitempty"`
	BenchmarkTicker       string                `json:"benchmark_ticker,omitempty"`
	BenchmarkClose        *float64              `json:"benchmark_close,omitempty"`
}

func runPriceVolatilityAnalysis(ctx context.Context, ticker string, lookbackDays int, riskFreeRatePct *float64) string {
	out, err := runQuantPython(ctx, quantRequest{
		Action:          "volatility_quant",
		Ticker:          ticker,
		LookbackDays:    lookbackDays,
		RiskFreeRatePct: riskFreeRatePct,
	})
	if err != nil {
		return jsonError(fmt.Sprintf("%v (ensure quant/.venv is set up per README)", err))
	}
	return out
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}

func floatPtr(v float64) *float64 {
	return &v
}
