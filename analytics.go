package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/massive-com/client-go/v3/rest"
	"github.com/massive-com/client-go/v3/rest/gen"
)

type priceBar struct {
	Date   string
	Open   float64
	High   float64
	Low    float64
	Close  float64
	Volume float64
}

type periodReturns struct {
	OneWeek    *float64 `json:"one_week_pct,omitempty"`
	OneMonth   *float64 `json:"one_month_pct,omitempty"`
	ThreeMonth *float64 `json:"three_month_pct,omitempty"`
	SixMonth   *float64 `json:"six_month_pct,omitempty"`
	OneYear    *float64 `json:"one_year_pct,omitempty"`
}

type volatilityReport struct {
	Ticker                string        `json:"ticker"`
	BarsAnalyzed          int           `json:"bars_analyzed"`
	StartDate             string        `json:"start_date"`
	EndDate               string        `json:"end_date"`
	LatestClose           float64       `json:"latest_close"`
	ReturnsPct            periodReturns `json:"returns_pct"`
	AnnualizedVol20DPct   *float64      `json:"annualized_vol_20d_pct,omitempty"`
	AnnualizedVol60DPct   *float64      `json:"annualized_vol_60d_pct,omitempty"`
	AnnualizedVolFullPct  *float64      `json:"annualized_vol_full_pct,omitempty"`
	VolatilityRegime      string        `json:"volatility_regime"`
	PeriodHigh            float64       `json:"period_high"`
	PeriodLow             float64       `json:"period_low"`
	PctFromHigh           float64       `json:"pct_from_high"`
	PctFromLow            float64       `json:"pct_from_low"`
	MaxDrawdownPct        float64       `json:"max_drawdown_pct"`
	MaxDrawdownPeakDate   string        `json:"max_drawdown_peak_date"`
	MaxDrawdownTroughDate string        `json:"max_drawdown_trough_date"`
	CurrentDrawdownPct    float64       `json:"current_drawdown_pct"`
	ATR14                 *float64      `json:"atr_14,omitempty"`
	ATR14Pct              *float64      `json:"atr_14_pct,omitempty"`
	SMA50                 *float64      `json:"sma_50,omitempty"`
	SMA200                *float64      `json:"sma_200,omitempty"`
	PriceVsSMA50Pct       *float64      `json:"price_vs_sma50_pct,omitempty"`
	PriceVsSMA200Pct      *float64      `json:"price_vs_sma200_pct,omitempty"`
	TrendSignal           string        `json:"trend_signal"`
	AvgVolume20D          *float64      `json:"avg_volume_20d,omitempty"`
	AvgVolume60D          *float64      `json:"avg_volume_60d,omitempty"`
	VolumeRatio20To60     *float64      `json:"volume_ratio_20_to_60,omitempty"`
	BestDayPct            float64       `json:"best_day_pct"`
	WorstDayPct           float64       `json:"worst_day_pct"`
	VaR95DailyPct         float64       `json:"var_95_daily_pct"`
	PositiveDaysPct       float64       `json:"positive_days_pct"`
	GarchVolAnnualizedPct *float64      `json:"garch_vol_annualized_pct,omitempty"`
	HMMRegime             string        `json:"hmm_regime,omitempty"`
}

func runPriceVolatilityAnalysis(ctx context.Context, c *rest.Client, ticker string, lookbackDays int) string {
	// Prefer the Python quant sidecar (yfinance + TA-Lib + arch GARCH(1,1) + hmmlearn HMM).
	if quantAvailable() {
		if out, err := runQuantPython(ctx, quantRequest{
			Action:       "volatility_quant",
			Ticker:       ticker,
			LookbackDays: lookbackDays,
		}); err == nil {
			return out
		}
	}

	if c == nil {
		return jsonError("MASSIVE_API_KEY is not set and Python quant sidecar is unavailable")
	}

	now := time.Now().UTC()
	from := now.AddDate(0, 0, -lookbackDays).Format("2006-01-02")
	to := now.Format("2006-01-02")

	resp, err := c.GetStocksAggregatesWithResponse(
		ctx,
		ticker,
		1,
		gen.GetStocksAggregatesParamsTimespan("day"),
		from,
		to,
		&gen.GetStocksAggregatesParams{
			Adjusted: rest.Ptr(true),
			Sort:     "asc",
			Limit:    rest.Ptr(1000),
		},
	)
	if err != nil {
		return formatAPIResponse(0, nil, err)
	}
	if resp.StatusCode() < 200 || resp.StatusCode() >= 300 || resp.JSON200 == nil || resp.JSON200.Results == nil {
		return formatAPIResponse(resp.StatusCode(), resp.Body, nil)
	}

	raw := *resp.JSON200.Results
	bars := make([]priceBar, 0, len(raw))
	for _, b := range raw {
		bars = append(bars, priceBar{
			Date:   time.UnixMilli(int64(b.Timestamp)).UTC().Format("2006-01-02"),
			Open:   b.O,
			High:   b.H,
			Low:    b.L,
			Close:  b.C,
			Volume: b.V,
		})
	}

	report, err := computeVolatilityMetrics(ticker, bars)
	if err != nil {
		return jsonError(err.Error())
	}
	out, err := json.Marshal(report)
	if err != nil {
		return jsonError(err.Error())
	}
	return string(out)
}

func computeVolatilityMetrics(ticker string, bars []priceBar) (*volatilityReport, error) {
	if len(bars) < 2 {
		return nil, fmt.Errorf("insufficient price bars for %s: got %d, need at least 2", ticker, len(bars))
	}

	n := len(bars)
	latest := bars[n-1]
	if latest.Close <= 0 {
		return nil, fmt.Errorf("invalid latest close price for %s: %v", ticker, latest.Close)
	}

	simpleRets := make([]float64, 0, n-1)
	logRets := make([]float64, 0, n-1)
	posDays := 0
	bestDay := math.Inf(-1)
	worstDay := math.Inf(1)

	for i := 1; i < n; i++ {
		prev := bars[i-1].Close
		curr := bars[i].Close
		if prev <= 0 || curr <= 0 {
			continue
		}
		sr := (curr - prev) / prev
		lr := math.Log(curr / prev)
		simpleRets = append(simpleRets, sr)
		logRets = append(logRets, lr)
		if sr > 0 {
			posDays++
		}
		if sr > bestDay {
			bestDay = sr
		}
		if sr < worstDay {
			worstDay = sr
		}
	}
	if len(simpleRets) == 0 {
		return nil, fmt.Errorf("no valid daily returns for %s", ticker)
	}

	periodHigh := bars[0].High
	periodLow := 0.0
	runningPeak := bars[0].Close
	runningPeakDate := bars[0].Date
	maxDD := 0.0
	maxDDPeakDate := bars[0].Date
	maxDDTroughDate := bars[0].Date

	for _, b := range bars {
		if b.High > periodHigh {
			periodHigh = b.High
		}
		if b.Low > 0 && (periodLow == 0 || b.Low < periodLow) {
			periodLow = b.Low
		}
		if b.Close > runningPeak {
			runningPeak = b.Close
			runningPeakDate = b.Date
		}
		if runningPeak > 0 {
			dd := (b.Close - runningPeak) / runningPeak * 100
			if dd < maxDD {
				maxDD = dd
				maxDDPeakDate = runningPeakDate
				maxDDTroughDate = b.Date
			}
		}
	}

	currentDD := 0.0
	if runningPeak > 0 {
		currentDD = (latest.Close - runningPeak) / runningPeak * 100
	}

	pctFromHigh := 0.0
	if periodHigh > 0 {
		pctFromHigh = (latest.Close - periodHigh) / periodHigh * 100
	}
	pctFromLow := 0.0
	if periodLow > 0 {
		pctFromLow = (latest.Close - periodLow) / periodLow * 100
	}

	sortedRets := append([]float64(nil), simpleRets...)
	sort.Float64s(sortedRets)
	varIdx := int(math.Floor(0.05 * float64(len(sortedRets))))
	if varIdx >= len(sortedRets) {
		varIdx = len(sortedRets) - 1
	}
	var95 := sortedRets[varIdx] * 100

	volFull := annualizedVolPtr(logRets)
	var vol20, vol60 *float64
	if len(logRets) >= 20 {
		vol20 = annualizedVolPtr(logRets[len(logRets)-20:])
	}
	if len(logRets) >= 60 {
		vol60 = annualizedVolPtr(logRets[len(logRets)-60:])
	}

	regimeVol := 0.0
	if vol20 != nil {
		regimeVol = *vol20
	} else if volFull != nil {
		regimeVol = *volFull
	}
	regime := classifyVolatilityRegime(regimeVol)

	var atr14, atr14Pct *float64
	if n >= 15 {
		sumTR := 0.0
		for i := n - 14; i < n; i++ {
			prevClose := bars[i-1].Close
			tr := math.Max(bars[i].High-bars[i].Low,
				math.Max(math.Abs(bars[i].High-prevClose), math.Abs(bars[i].Low-prevClose)))
			sumTR += tr
		}
		v := sumTR / 14.0
		atr14 = floatPtr(round2(v))
		atr14Pct = floatPtr(round2(v / latest.Close * 100))
	}

	var sma50, sma200, vsSMA50, vsSMA200 *float64
	if n >= 50 {
		v := meanClose(bars[n-50:])
		sma50 = floatPtr(round2(v))
		vsSMA50 = floatPtr(round2((latest.Close - v) / v * 100))
	}
	if n >= 200 {
		v := meanClose(bars[n-200:])
		sma200 = floatPtr(round2(v))
		vsSMA200 = floatPtr(round2((latest.Close - v) / v * 100))
	}

	trend := classifyTrend(latest.Close, sma50, sma200)

	var avgVol20, avgVol60, volRatio *float64
	if n >= 20 {
		v20 := meanVolume(bars[n-20:])
		avgVol20 = floatPtr(round2(v20))
		if n >= 60 {
			v60 := meanVolume(bars[n-60:])
			avgVol60 = floatPtr(round2(v60))
			if v60 > 0 {
				volRatio = floatPtr(round2(v20 / v60))
			}
		}
	}

	return &volatilityReport{
		Ticker:       ticker,
		BarsAnalyzed: n,
		StartDate:    bars[0].Date,
		EndDate:      latest.Date,
		LatestClose:  round2(latest.Close),
		ReturnsPct: periodReturns{
			OneWeek:    lookbackReturnPct(bars, 5),
			OneMonth:   lookbackReturnPct(bars, 21),
			ThreeMonth: lookbackReturnPct(bars, 63),
			SixMonth:   lookbackReturnPct(bars, 126),
			OneYear:    lookbackReturnPct(bars, 252),
		},
		AnnualizedVol20DPct:   vol20,
		AnnualizedVol60DPct:   vol60,
		AnnualizedVolFullPct:  volFull,
		VolatilityRegime:      regime,
		PeriodHigh:            round2(periodHigh),
		PeriodLow:             round2(periodLow),
		PctFromHigh:           round2(pctFromHigh),
		PctFromLow:            round2(pctFromLow),
		MaxDrawdownPct:        round2(maxDD),
		MaxDrawdownPeakDate:   maxDDPeakDate,
		MaxDrawdownTroughDate: maxDDTroughDate,
		CurrentDrawdownPct:    round2(currentDD),
		ATR14:                 atr14,
		ATR14Pct:              atr14Pct,
		SMA50:                 sma50,
		SMA200:                sma200,
		PriceVsSMA50Pct:       vsSMA50,
		PriceVsSMA200Pct:      vsSMA200,
		TrendSignal:           trend,
		AvgVolume20D:          avgVol20,
		AvgVolume60D:          avgVol60,
		VolumeRatio20To60:     volRatio,
		BestDayPct:            round2(bestDay * 100),
		WorstDayPct:           round2(worstDay * 100),
		VaR95DailyPct:         round2(var95),
		PositiveDaysPct:       round2(float64(posDays) / float64(len(simpleRets)) * 100),
	}, nil
}

func lookbackReturnPct(bars []priceBar, tradingDays int) *float64 {
	if len(bars) <= tradingDays {
		return nil
	}
	base := bars[len(bars)-1-tradingDays].Close
	latest := bars[len(bars)-1].Close
	if base <= 0 {
		return nil
	}
	return floatPtr(round2((latest - base) / base * 100))
}

func annualizedVolPtr(logRets []float64) *float64 {
	if len(logRets) < 2 {
		return nil
	}
	mean := 0.0
	for _, r := range logRets {
		mean += r
	}
	mean /= float64(len(logRets))

	sumSq := 0.0
	for _, r := range logRets {
		d := r - mean
		sumSq += d * d
	}
	stdDev := math.Sqrt(sumSq / float64(len(logRets)-1))
	return floatPtr(round2(stdDev * math.Sqrt(252) * 100))
}

func classifyVolatilityRegime(annVolPct float64) string {
	switch {
	case annVolPct < 20:
		return "low"
	case annVolPct < 35:
		return "moderate"
	case annVolPct < 55:
		return "high"
	default:
		return "extreme"
	}
}

func classifyTrend(latest float64, sma50, sma200 *float64) string {
	if sma50 == nil || sma200 == nil {
		return "insufficient_history"
	}
	switch {
	case latest > *sma50 && *sma50 > *sma200:
		return "bullish_above_50_200"
	case latest < *sma50 && *sma50 > *sma200 && latest > *sma200:
		return "golden_cross_pullback"
	case latest < *sma50 && *sma50 < *sma200:
		return "bearish_below_50_200"
	default:
		return "mixed"
	}
}

func meanClose(bars []priceBar) float64 {
	sum := 0.0
	for _, b := range bars {
		sum += b.Close
	}
	return sum / float64(len(bars))
}

func meanVolume(bars []priceBar) float64 {
	sum := 0.0
	for _, b := range bars {
		sum += b.Volume
	}
	return sum / float64(len(bars))
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}

func floatPtr(v float64) *float64 {
	return &v
}
