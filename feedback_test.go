package main

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"
)

const validSampleReport = `# AAPL Equity Research Report

## 1. Executive Summary & Verdict
- Rating: **BUY**
- Conviction: **High** | Suggested Horizon: 12-18 Months
- Current Price: $228.50 | Market Cap: $3.48T
- Apple's services flywheel and ecosystem lock-in drive durable double-digit FCF margins.
- Custom silicon transition continues to expand hardware gross margins above 46%.
- Capital return program ($110B buyback authorization) supports EPS compounding.

## 2. Performance Analysis
- Returns: 1W +1.4%, 1M +4.2%, 3M +8.7%, 6M +15.1%, 1Y +22.4%.
- Price trades +6.2% above 50D SMA ($215.10) and +14.8% above 200D SMA ($199.04).
- LTM revenue of $391B with 26.4% net margin and $108B free cash flow.

## 3. Competitive Moat Analysis
- Moat Rating: **Wide** | Moat Trend: **Stable**
- Switching Costs: iOS/macOS ecosystem integration keeps retention above 92%.
- Intangible Assets: Premier global consumer brand and proprietary A-series/M-series silicon IP.

## 4. Volatility Profile & Navigation Playbook
- 20D annualized volatility: 21.4% (moderate regime); 60D: 23.1%; Max Drawdown: -14.2%.
- ATR-14: $4.12 (1.80%); 95% daily VaR: -2.15%; RSI-14: 58.4.
- Execution: Scale in via 3 tranches; size positions at 1.0x base weight; place alert at $212.00 (2x ATR below 50D SMA).

## 5. Risk Matrix & Plan of Action
- Regulatory / App Store Antitrust: **Severity: High** | Early Warning: EU DMA fines > 2% revenue | Mitigation: Monitor services take-rate disclosures.
- China Demand / Supply Chain: **Severity: Medium** | Early Warning: Greater China YoY revenue < -10% | Mitigation: Trim 25% if India diversification stalls.

## 6. Actionable Decision Plan & Scenarios
- Bull ($270): Services > 16% YoY growth and AI upgrade cycle accelerates.
- Base ($245): Steady 6% revenue growth and 46% gross margin.
- Bear ($185): China share loss and antitrust fee compression.
- **Buy / Add Triggers**: Pullbacks to 50D SMA near $215.00 with RSI < 45.
- **Trim / Sell / Thesis-Invalidation Triggers**: Gross margin falling below 42% for two consecutive quarters.
- **Upcoming Catalysts**: WWDC developer announcements and Q3 earnings release.

*Disclaimer: Informational purposes only; not personalized financial advice.*
`

func TestRubricEvaluatePassAndFail(t *testing.T) {
	passRes := EvaluateReportRubric(validSampleReport)
	if !passRes.Passed {
		t.Fatalf("expected valid report to pass rubric, got gaps: %v (%s)", passRes.MissingItems, passRes.Summary)
	}
	if passRes.Score != 100 {
		t.Fatalf("expected score 100, got %d", passRes.Score)
	}

	emptyRes := EvaluateReportRubric("   ")
	if emptyRes.Passed || emptyRes.Score != 0 {
		t.Fatalf("expected empty report to fail with score 0, got passed=%v score=%d", emptyRes.Passed, emptyRes.Score)
	}

	incompleteReport := `# AAPL Report
## 1. Executive Summary & Verdict
Rating: **BUY**
Current Price: $220.00

## 2. Performance Analysis
TBD

## 3. Competitive Moat Analysis
Strong brand.
`
	failRes := EvaluateReportRubric(incompleteReport)
	if failRes.Passed {
		t.Fatalf("expected incomplete report to fail rubric")
	}
	if failRes.Score >= 100 {
		t.Fatalf("expected score < 100 for incomplete report, got %d", failRes.Score)
	}
	joined := strings.Join(failRes.MissingItems, " | ")
	if !strings.Contains(joined, "Placeholder") {
		t.Fatalf("expected placeholder gap in missing items, got: %v", failRes.MissingItems)
	}
	if !strings.Contains(joined, "Volatility Profile") {
		t.Fatalf("expected missing Volatility Profile in missing items, got: %v", failRes.MissingItems)
	}

	boldColonReport := strings.Replace(validSampleReport, "- Moat Rating: **Wide** | Moat Trend: **Stable**", "**Moat Rating:** Wide | **Moat Trend:** Stable", 1)
	boldColonRes := EvaluateReportRubric(boldColonReport)
	if !boldColonRes.Passed || boldColonRes.Score != 100 {
		t.Fatalf("expected bold-colon Moat Rating format to pass rubric, got score=%d missing=%v", boldColonRes.Score, boldColonRes.MissingItems)
	}

	doubleBoldReport := strings.Replace(validSampleReport, "- Moat Rating: **Wide** | Moat Trend: **Stable**", "**Competitive Moat Rating:** **Wide** (**Moat Trend:** **Stable**)", 1)
	doubleBoldRes := EvaluateReportRubric(doubleBoldReport)
	if !doubleBoldRes.Passed || doubleBoldRes.Score != 100 {
		t.Fatalf("expected double-bold Moat Rating format to pass rubric, got score=%d missing=%v", doubleBoldRes.Score, doubleBoldRes.MissingItems)
	}

	subHeadingReport := strings.Replace(validSampleReport, "## 4. Volatility Profile & Navigation Playbook", "## 4. Volatility Profile & Navigation Playbook\n\n### Quantitative Volatility Metrics", 1)
	subHeadingReport = strings.Replace(subHeadingReport, "## 6. Actionable Decision Plan & Scenarios", "## 6. Actionable Decision Plan & Scenarios\n\n### 12-18 Month Scenario Matrix", 1)
	subRes := EvaluateReportRubric(subHeadingReport)
	if !subRes.Passed || subRes.Score != 100 {
		t.Fatalf("expected sections with immediate ### subheadings to pass rubric, got score=%d missing=%v", subRes.Score, subRes.MissingItems)
	}
}

func TestExtractThesisSnapshot(t *testing.T) {
	snap := ExtractThesisSnapshot("aapl", validSampleReport)
	if snap.Ticker != "AAPL" {
		t.Fatalf("expected ticker AAPL, got %q", snap.Ticker)
	}
	if snap.Rating != "BUY" {
		t.Fatalf("expected rating BUY, got %q", snap.Rating)
	}
	if snap.Conviction != "High" {
		t.Fatalf("expected conviction High, got %q", snap.Conviction)
	}
	if snap.Price != 228.50 {
		t.Fatalf("expected price 228.50, got %.2f", snap.Price)
	}
	if snap.ThesisSummary == "" {
		t.Fatalf("expected non-empty thesis summary")
	}
	if len(snap.Catalysts) == 0 {
		t.Fatalf("expected extracted catalysts, got none")
	}
	if len(snap.RiskTriggers) == 0 {
		t.Fatalf("expected extracted risk triggers, got none")
	}
}

func TestOutcomeScoringAndCalibrationMath(t *testing.T) {
	cases := []struct {
		rating string
		ret    float64
		want   string
	}{
		{"BUY", 5.5, "hit"},
		{"BUY", 1.0, "neutral"},
		{"BUY", -3.2, "miss"},
		{"SELL", -4.0, "hit"},
		{"SELL", 0.5, "neutral"},
		{"SELL", 3.1, "miss"},
		{"HOLD", 2.0, "hit"},
		{"HOLD", -7.5, "neutral"},
		{"HOLD", 12.0, "miss"},
	}
	for _, tc := range cases {
		got := ScoreOutcome(tc.rating, tc.ret)
		if got != tc.want {
			t.Errorf("ScoreOutcome(%q, %.2f) = %q, want %q", tc.rating, tc.ret, got, tc.want)
		}
	}

	ret1 := 8.0
	ret2 := -6.0
	ret3 := -4.0
	episodes := []Episode{
		{ID: "1", Ticker: "AAPL", Rating: "BUY", ActualReturnPct: &ret1, OutcomeStatus: "hit"},
		{ID: "2", Ticker: "MSFT", Rating: "BUY", ActualReturnPct: &ret2, OutcomeStatus: "miss"},
		{ID: "3", Ticker: "TSLA", Rating: "SELL", ActualReturnPct: &ret3, OutcomeStatus: "hit"},
		{ID: "4", Ticker: "NVDA", Rating: "BUY"}, // unevaluated, ignored
	}

	overall, byRating := ComputeCalibrationStats(episodes)
	if overall != 0.67 {
		t.Fatalf("expected overall hit rate 0.67, got %.2f", overall)
	}
	buyStats := byRating["BUY"]
	if buyStats.Total != 2 || buyStats.Hits != 1 || buyStats.Misses != 1 || buyStats.HitRate != 0.50 || buyStats.AvgReturn != 1.00 {
		t.Fatalf("unexpected BUY stats: %+v", buyStats)
	}
	sellStats := byRating["SELL"]
	if sellStats.Total != 1 || sellStats.Hits != 1 || sellStats.HitRate != 1.00 || sellStats.AvgReturn != -4.00 {
		t.Fatalf("unexpected SELL stats: %+v", sellStats)
	}
}

func TestFeedbackCritiqueJSONAndLessonDistillation(t *testing.T) {
	rubric := EvaluateReportRubric(validSampleReport)
	raw := "```json\n{\"pass\": true, \"score\": 94, \"revision_instructions\": \"\", \"lessons\": [\"Always verify 50D SMA support before sizing.\"]}\n```"
	crit, err := parseCritiqueJSON(raw, rubric)
	if err != nil {
		t.Fatalf("unexpected parseCritiqueJSON error: %v", err)
	}
	if !crit.Pass || crit.Score != 94 || len(crit.Lessons) != 1 {
		t.Fatalf("unexpected CritiqueResult: %+v", crit)
	}

	// If deterministic rubric failed, parseCritiqueJSON must force Pass=false even if LLM said true.
	failRubric := EvaluateReportRubric("short draft")
	forcedFail, err := parseCritiqueJSON(`{"pass": true, "score": 80, "revision_instructions": ""}`, failRubric)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if forcedFail.Pass {
		t.Fatalf("expected Pass=false when deterministic rubric failed")
	}

	// Test ReviewPastOutcomes end-to-end with MemoryStore and mock price fetcher.
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	oldTime := time.Now().UTC().Add(-14 * 24 * time.Hour)
	_, err = store.RecordEpisode(Episode{
		Ticker:          "AAPL",
		Timestamp:       oldTime,
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 200.00,
		ThesisSummary:   "Strong services growth",
	})
	if err != nil {
		t.Fatalf("RecordEpisode failed: %v", err)
	}
	_, err = store.RecordEpisode(Episode{
		Ticker:          "XYZ",
		Timestamp:       oldTime,
		Rating:          "BUY",
		Conviction:      "Medium",
		PriceAtAnalysis: 100.00,
		ThesisSummary:   "Turnaround bet",
	})
	if err != nil {
		t.Fatalf("RecordEpisode failed: %v", err)
	}

	mockFetch := func(ctx context.Context, ticker string) (float64, error) {
		switch ticker {
		case "AAPL":
			return 220.00, nil // +10% -> hit
		case "XYZ":
			return 88.00, nil // -12% -> miss + lesson distilled
		default:
			return 0, fmt.Errorf("unknown ticker %s", ticker)
		}
	}

	cal, err := reviewPastOutcomesWithFetcher(context.Background(), store, 7*24*time.Hour, time.Now().UTC(), mockFetch)
	if err != nil {
		t.Fatalf("reviewPastOutcomesWithFetcher failed: %v", err)
	}
	if cal.EvaluatedCount != 2 || cal.SkippedCount != 0 {
		t.Fatalf("expected 2 evaluated, 0 skipped; got %d evaluated, %d skipped", cal.EvaluatedCount, cal.SkippedCount)
	}
	if cal.LessonsAdded < 1 {
		t.Fatalf("expected at least 1 distilled lesson for -12%% BUY miss, got %d", cal.LessonsAdded)
	}
	if len(store.ListLessons("XYZ")) == 0 {
		t.Fatalf("expected lesson persisted in MemoryStore for XYZ")
	}
	if !strings.Contains(cal.Summary, "Calibration Summary:") {
		t.Fatalf("expected formatted calibration summary, got: %s", cal.Summary)
	}
}

func TestExtractThesisSnapshot_CRWVAndNBISFormats(t *testing.T) {
	crwvReport := `# CoreWeave (CRWV) Institutional Equity Research Report

## 1. Executive Summary & Verdict
* **Clear Rating:** **SELL**
* **Conviction:** High | **Suggested Horizon:** Tactical Unwind / Avoid (6–18 Months)
* **Current Price:** $39.51 | **Market Capitalization:** $21.97 Billion
` + "```" + `
COREWEAVE (CRWV) SUMMARY METRICS
┌──────────────────────────────┬────────────────────────┐
│ Metric                       │ Value                  │
└──────────────────────────────┴────────────────────────┘
` + "```" + `
- CoreWeave is a leveraged neocloud GPU infrastructure provider facing severe interest coverage strain ($846M quarterly interest vs $207M operating income).
- Heavy hyperscaler customer concentration (54% of revenue) creates refinancing and capex rollover risk.
`
	crwvSnap := ExtractThesisSnapshot("crwv", crwvReport)
	if crwvSnap.Rating != "SELL" {
		t.Fatalf("CRWV rating = %q, want SELL", crwvSnap.Rating)
	}
	if crwvSnap.Conviction != "High" {
		t.Fatalf("CRWV conviction = %q, want High", crwvSnap.Conviction)
	}
	if crwvSnap.Price != 39.51 {
		t.Fatalf("CRWV price = %.2f, want 39.51", crwvSnap.Price)
	}
	if strings.Contains(crwvSnap.ThesisSummary, "┌") || strings.Contains(crwvSnap.ThesisSummary, "Clear Rating:") {
		t.Fatalf("CRWV summary should skip ASCII tables and metadata headers, got: %q", crwvSnap.ThesisSummary)
	}
	if !strings.Contains(crwvSnap.ThesisSummary, "neocloud") {
		t.Fatalf("CRWV summary should contain core thesis text, got: %q", crwvSnap.ThesisSummary)
	}
	if crwvSnap.Sector == "" || len(crwvSnap.Tags) == 0 {
		t.Fatalf("CRWV expected non-empty sector and tags, got sector=%q tags=%v", crwvSnap.Sector, crwvSnap.Tags)
	}

	nbisReport := `# Nebius Group (NBIS) Equity Research Report

## 1. Executive Summary & Verdict
* **Rating:** **BUY**
* **Conviction:** Medium-High (Asymmetric Contrarian Dislocation)
* **Suggested Horizon:** 18–36 Months (Aligned with Datacenter Payback & 2027 ARR Ramp)
* **Current Share Price:** $81.31
* **Market Capitalization:** $23.82 Billion
---
- Nebius is an AI infrastructure neocloud scaling bare-metal GPU clusters with a net-cash balance sheet and lower debt service drag.
`
	nbisSnap := ExtractThesisSnapshot("nbis", nbisReport)
	if nbisSnap.Rating != "BUY" {
		t.Fatalf("NBIS rating = %q, want BUY", nbisSnap.Rating)
	}
	if nbisSnap.Conviction != "Medium-High" {
		t.Fatalf("NBIS conviction = %q, want Medium-High", nbisSnap.Conviction)
	}
	if nbisSnap.Price != 81.31 {
		t.Fatalf("NBIS price = %.2f, want 81.31", nbisSnap.Price)
	}
	if strings.Contains(nbisSnap.ThesisSummary, "---") || strings.Contains(nbisSnap.ThesisSummary, "Current Share Price:") {
		t.Fatalf("NBIS summary should skip horizontal rules and metadata headers, got: %q", nbisSnap.ThesisSummary)
	}
	if !strings.Contains(nbisSnap.ThesisSummary, "neocloud") {
		t.Fatalf("NBIS summary should contain core thesis text, got: %q", nbisSnap.ThesisSummary)
	}
	if nbisSnap.Sector == "" || len(nbisSnap.Tags) == 0 {
		t.Fatalf("NBIS expected non-empty sector and tags, got sector=%q tags=%v", nbisSnap.Sector, nbisSnap.Tags)
	}
}

func TestCritiqueSystemInstruction_CoversSixPointAudit(t *testing.T) {
	for _, want := range []string{
		"Inline Component Sum & Ratio Audit",
		"Cross-Table Multiple & TTM Window Reconciliation",
		"Spot / TTM_EPS == Peer Table Trailing P/E",
		"EV / TTM_Rev == Peer Table EV/Sales",
		"Options Quote & Collar Sanity",
		"bid <= mid <= ask",
		"natural_net_cost >= mid_net_cost",
		"fcf_conv",
		"offsets <25% of the long put cost",
		"Peer Relevance & Sub-Industry Coherence",
		"Live Guidance & Trigger Calibration",
		"Adversarial Risk & Conviction Discipline",
	} {
		if !strings.Contains(critiqueSystemInstruction, want) {
			t.Errorf("critiqueSystemInstruction missing %q", want)
		}
	}
}

func TestRubricWithEvidenceLedgerAndCritiqueMismatches(t *testing.T) {
	// Price matches within 5% -> passes.
	okLedger := EvidenceLedger{
		LatestPrice:      230.00,
		AnnualizedVolPct: 22.0,
		Entries:          []string{"get_stock_snapshot(AAPL): price=230.00"},
	}
	resOK := EvaluateReportRubricWithEvidence(validSampleReport, okLedger)
	if !resOK.Passed {
		t.Fatalf("expected report to pass with matching price ledger, got: %v", resOK.MissingItems)
	}

	// Price deviates >5% -> fails Price Anchor Check.
	badLedger := EvidenceLedger{
		LatestPrice: 180.00,
	}
	resBad := EvaluateReportRubricWithEvidence(validSampleReport, badLedger)
	if resBad.Passed {
		t.Fatalf("expected report to fail Price Anchor Check when price deviates >5%%")
	}
	if !strings.Contains(strings.Join(resBad.MissingItems, " | "), "Price Anchor Check") {
		t.Fatalf("expected Price Anchor Check in MissingItems, got: %v", resBad.MissingItems)
	}

	// Critique JSON with evidence_mismatches must force Pass=false even if LLM said pass=true.
	raw := `{"pass": true, "score": 88, "evidence_mismatches": ["Report states $228.50 vs ledger $180.00"], "adversarial_risks": ["High valuation multiple"], "revision_instructions": ""}`
	crit, err := parseCritiqueJSON(raw, resOK)
	if err != nil {
		t.Fatalf("parseCritiqueJSON failed: %v", err)
	}
	if crit.Pass {
		t.Fatalf("expected Pass=false when evidence_mismatches is non-empty")
	}
	if len(crit.EvidenceMismatches) != 1 || len(crit.AdversarialRisks) != 1 {
		t.Fatalf("expected parsed evidence_mismatches and adversarial_risks, got %+v", crit)
	}

	// Prompt builder includes Evidence Ledger.
	prompt := buildCritiquePromptWithEvidence("AAPL", "draft", resOK, "", okLedger)
	if !strings.Contains(prompt, "Evidence Ledger") || !strings.Contains(prompt, "$230.00") {
		t.Fatalf("expected Evidence Ledger in critique prompt, got: %s", prompt)
	}
}

func TestOutcomeAlphaVolScaledAndBrierCalibration(t *testing.T) {
	// BUY: +4% stock vs +10% SPY => -6% excess alpha => miss (even though raw return was positive!).
	status, excess := ScoreOutcomeAlpha("BUY", 4.0, 10.0, 20.0, 30.0)
	if status != "miss" || excess != -6.0 {
		t.Fatalf("ScoreOutcomeAlpha(BUY, +4%% vs +10%% SPY) = (%q, %.2f), want (miss, -6.00)", status, excess)
	}

	// High-vol stock (80% ann vol over 63 days -> threshold = 0.5 * 80 * sqrt(63/252) = 20%):
	// +8% excess is within noise threshold -> neutral, not hit.
	statusVol, _ := ScoreOutcomeAlpha("BUY", 10.0, 2.0, 80.0, 63.0)
	if statusVol != "neutral" {
		t.Fatalf("expected neutral for +8%% excess on 80%% vol stock over 63d, got %q", statusVol)
	}

	// Brier score & ByConviction test.
	retHit := 12.0
	retMiss := -8.0
	episodes := []Episode{
		{ID: "1", Ticker: "AAPL", Rating: "BUY", Conviction: "High", ActualReturnPct: &retHit, OutcomeStatus: "hit"},
		{ID: "2", Ticker: "CRWV", Rating: "SELL", Conviction: "Medium-High", ActualReturnPct: &retMiss, OutcomeStatus: "miss"},
	}
	overall, brier, _, byConv := ComputeCalibrationReportStats(episodes)
	if overall != 0.5 {
		t.Fatalf("expected overall hit rate 0.5, got %.2f", overall)
	}
	// High hit: (0.85 - 1)^2 = 0.0225; Medium-High miss: (0.75 - 0)^2 = 0.5625; avg = 0.2925.
	if brier != 0.2925 {
		t.Fatalf("expected BrierScore 0.2925, got %.4f", brier)
	}
	if byConv["High"].Hits != 1 || byConv["Medium-High"].Misses != 1 {
		t.Fatalf("unexpected ByConviction stats: %+v", byConv)
	}

	// End-to-end ReviewPastOutcomes with SPY benchmark, alpha scoring, and RecordLessonOutcome.
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}
	lesson, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Always check SPY relative strength.",
		Source:     "critique",
		Confidence: 0.40,
	})
	if err != nil {
		t.Fatalf("AddLesson failed: %v", err)
	}

	oldTime := time.Now().UTC().Add(-30 * 24 * time.Hour)
	_, err = store.RecordEpisode(Episode{
		Ticker:           "NVDA",
		Timestamp:        oldTime,
		Rating:           "BUY",
		Conviction:       "High",
		PriceAtAnalysis:  100.00,
		BenchmarkTicker:  "SPY",
		BenchmarkPriceAt: 500.00,
		AnnualizedVolAt:  30.0,
		AppliedLessonIDs: []string{lesson.ID},
	})
	if err != nil {
		t.Fatalf("RecordEpisode failed: %v", err)
	}

	mockFetch := func(ctx context.Context, ticker string) (float64, error) {
		switch ticker {
		case "NVDA":
			return 120.00, nil // +20%
		case "SPY":
			return 525.00, nil // +5% => +15% excess alpha => hit
		default:
			return 0, fmt.Errorf("unknown %s", ticker)
		}
	}

	cal, err := reviewPastOutcomesWithFetcher(context.Background(), store, 7*24*time.Hour, time.Now().UTC(), mockFetch)
	if err != nil {
		t.Fatalf("reviewPastOutcomesWithFetcher failed: %v", err)
	}
	if cal.EvaluatedCount != 1 || len(cal.Evaluations) != 1 {
		t.Fatalf("expected 1 evaluation, got %d", cal.EvaluatedCount)
	}
	ev := cal.Evaluations[0]
	if ev.OutcomeStatus != "hit" || ev.ExcessReturnPct == nil || *ev.ExcessReturnPct != 15.0 {
		t.Fatalf("expected hit with +15.0%% excess alpha, got %+v", ev)
	}
	// Verify RecordLessonOutcome incremented HelpfulCount on the applied lesson.
	lessons := store.ListLessons("global")
	if len(lessons) != 1 || lessons[0].HelpfulCount != 1 {
		t.Fatalf("expected HelpfulCount=1 on applied lesson, got %+v", lessons)
	}
}

func TestFeedbackParseCausalPostMortemJSON(t *testing.T) {
	ep := Episode{ID: "ep_1", Ticker: "CRWV", Rating: "BUY"}
	raw := "```json\n{\"failure_mode\": \"macro_beta\", \"rule\": \"Scale down leveraged neoclouds when 10Y yields spike.\", \"rationale\": \"Rate spike compressed multiples.\", \"scope\": \"Sector: Neocloud\"}\n```"
	fixedNow := time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)
	lesson := parseCausalPostMortemJSON(raw, ep, fixedNow)
	if lesson == nil {
		t.Fatalf("expected non-nil ProceduralLesson")
	}
	if lesson.Source != "outcome" || lesson.Scope != "sector:neocloud" || !strings.Contains(lesson.Rationale, "macro_beta") || !lesson.CreatedAt.Equal(fixedNow) {
		t.Fatalf("unexpected parsed causal post-mortem lesson: %+v", lesson)
	}
	if got := normalizeLessonScope("neocloud", "CRWV"); got != "sector:neocloud" {
		t.Fatalf("expected bare sector 'neocloud' to normalize to 'sector:neocloud', got %q", got)
	}
}

func TestDistillOutcomeLesson_UsesExcessAlpha(t *testing.T) {
	ep := Episode{ID: "ep_alpha", Ticker: "AAPL", Rating: "BUY", PriceAtAnalysis: 200.0}
	// Raw return is +3.0% (positive!), but excess alpha is -9.0% vs SPY (+12%).
	excess := -9.0
	fixedNow := time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)
	lesson := distillOutcomeLesson(ep, 3.0, &excess, "miss", fixedNow)
	if lesson == nil {
		t.Fatal("expected outcome lesson to be distilled for -9.0% excess alpha miss")
	}
	if !strings.Contains(lesson.Rule, "-9.00% excess alpha") || !lesson.CreatedAt.Equal(fixedNow) {
		t.Fatalf("unexpected excess alpha lesson: %+v", lesson)
	}
}

func TestExtractThesisSnapshot_SkipsMarketCapMagnitudesAndExtractsHeadingTicker(t *testing.T) {
	report := "# Apple Inc. (AAPL) Equity Research\n## 1. Executive Summary & Verdict\n- Rating: BUY\n- Conviction: High\n- Market Cap: $3.48T | Revenue: $391B\n- Share Value: $215.40\n"
	snap := ExtractThesisSnapshot("", report)
	if snap.Ticker != "AAPL" {
		t.Errorf("expected ticker AAPL from heading, got %q", snap.Ticker)
	}
	if snap.Price != 215.40 {
		t.Errorf("expected price 215.40 (skipping $3.48T and $391B), got %.2f", snap.Price)
	}
}

func TestReviewPastOutcomes_MultiHorizonCheckpointsAndConsolidation(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}

	// Seed an episode 10 days old (already evaluated at day 2, now due for 7d checkpoint)
	ep, err := store.RecordEpisode(Episode{
		Ticker:           "AAPL",
		Timestamp:        time.Now().UTC().Add(-10 * 24 * time.Hour),
		Rating:           "BUY",
		Conviction:       "High",
		PriceAtAnalysis:  200.0,
		BenchmarkTicker:  "SPY",
		BenchmarkPriceAt: 500.0,
		AnnualizedVolAt:  20.0,
	})
	if err != nil {
		t.Fatalf("RecordEpisode: %v", err)
	}
	if err := store.UpdateEpisodeOutcome(ep.ID, time.Now().UTC().Add(-8*24*time.Hour), 205.0, 2.5, "hit"); err != nil {
		t.Fatalf("UpdateEpisodeOutcome: %v", err)
	}

	// Seed opposing polarity lessons to verify ConsolidateLessons runs during ReviewPastOutcomes
	if _, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Always buy high-beta neocloud breakouts before earnings.",
		Confidence: 0.45,
		Source:     "outcome",
	}); err != nil {
		t.Fatalf("AddLesson 1: %v", err)
	}
	if _, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Avoid buying high-beta neocloud breakouts before earnings.",
		Confidence: 0.85,
		Source:     "outcome",
	}); err != nil {
		t.Fatalf("AddLesson 2: %v", err)
	}

	fetcher := func(ctx context.Context, ticker string) (float64, error) {
		if ticker == "SPY" {
			return 510.0, nil // +2%
		}
		return 220.0, nil // +10% (+8% alpha)
	}

	report, err := reviewPastOutcomesWithFetcher(context.Background(), store, 24*time.Hour, time.Now().UTC(), fetcher)
	if err != nil {
		t.Fatalf("reviewPastOutcomesWithFetcher: %v", err)
	}
	if report.CheckpointsRecorded < 1 {
		t.Fatalf("expected at least 1 multi-horizon checkpoint (7d) recorded, got %+v", report)
	}
	updated := store.ListEpisodes("AAPL")
	if len(updated) != 1 || len(updated[0].Checkpoints) == 0 {
		t.Fatalf("expected 7d checkpoint persisted on episode, got %+v", updated)
	}
	if _, ok := updated[0].Checkpoints["7d"]; !ok {
		t.Fatalf("expected '7d' checkpoint key, got %+v", updated[0].Checkpoints)
	}
	if report.LessonsMerged+report.LessonsDeprecated < 1 {
		t.Fatalf("expected sleep-time consolidation to merge/deprecate overlapping lessons, got merged=%d deprecated=%d",
			report.LessonsMerged, report.LessonsDeprecated)
	}
}
