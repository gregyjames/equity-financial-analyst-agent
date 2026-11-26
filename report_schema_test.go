package main

import (
	"strings"
	"testing"
)

func sampleValidEquityReport() *EquityReport {
	return &EquityReport{
		Header: ReportHeader{
			Ticker:             "GOOGL",
			CompanyName:        "Alphabet Inc.",
			Exchange:           "NASDAQ",
			Sector:             "Technology",
			CurrentPrice:       279.05,
			MarketCapUSD:       3.47e12,
			EnterpriseValueUSD: 3.42e12,
		},
		ExecutiveSummary: ExecutiveSummary{
			Rating:        "HOLD",
			Conviction:    "Medium",
			Horizon:       "12-18 Months",
			MoatRating:    "Wide",
			MoatTrend:     "Stable",
			ThesisBullets: []string{"Cloud backlog surged to $560.8B.", "Capex supercycle pressures near-term FCF.", "Valuation is balanced vs hyperscale peers."},
		},
		FinancialPerformance: FinancialPerformance{
			PriceReturns: PriceReturns{
				Return1W: "-2.1%", Return1M: "-5.4%", Return3M: "+3.2%", Return6M: "+8.4%", Return1Y: "+18.6%",
				SMA50: 285.10, SMA200: 260.40, High52W: 340.00, Low52W: 215.00,
			},
			QuarterlyCurrency: "USD",
			TTMSummary: TTMSummary{
				RevenueB: 400.0, GrossMarginPct: 58.2, OperatingIncomeB: 125.0, OperatingMarginPct: 31.25,
				NetIncomeB: 100.0, DilutedEPS: 8.10, OCFB: 150.0, CapexB: 120.0, GAAPFCFB: 102.9, SBCB: 16.3, SBCAdjFCFB: 86.6,
			},
			BalanceSheet: BalanceSheetSummary{
				CashAndEquivB: 25.0, MarketableSecuritiesB: 65.0, TotalCashB: 90.0, TotalDebtB: 40.0, LeaseAdjustmentB: 5.0, NetCashB: 50.0,
			},
			CapitalAllocation: CapitalAllocation{
				InitialATMB: 40.0, RealizedATMB: 12.37, CashFlowCommonIssuanceB: 12.37,
				NonATMCommonIssuanceB: 25.0, PreferredIssuanceB: 15.0, TotalRealizedEquityB: 52.37,
				TTMBuybacksB: 5.5, NetDilutionB: 46.87, TTMDebtIssuanceB: 20.0,
			},
		},
		ValuationAndPeers: ValuationAndPeers{
			WACC: WACCSummary{WACCPct: 9.8, Beta5YBlume: 1.05, Rf10YTreasuryPct: 4.92},
			DCF: DCFSummary{
				BaseValue: 137.0, TwoStageCapexBase: 259.14, ReverseDCFCAGR5YPct: 21.5,
				ZeroTGStressAnchor: 113.72, TG15Value: 125.0, TG25Value: 137.0,
			},
			TargetMultiples: TargetMultiples{
				TrailingPE: 14.58, TrailingPEDistorted: true, ForwardPE: 18.24, NormEVEBITDA: 18.17, EVSales: 8.80, PriceToBook: 6.50, ROEPct: 35.0, ROEDistorted: true,
			},
			Peers: []PeerRow{
				{Ticker: "MSFT", TrailingPE: 31.0, ForwardPE: 26.9, EVEBITDA: 20.0, EVSales: 11.5, PriceToBook: 10.2, GrossMarginPct: 69.5, OperatingMarginPct: 44.6, ROEPct: 34.2, IsAligned: true},
			},
			AlignedPeerMedians: AlignedPeerMedians{TrailingPE: 31.0, ForwardPE: 26.9, EVEBITDA: 20.0, EVSales: 11.5, PriceToBook: 10.2, ROEPct: 34.2},
		},
		SegmentAndMoat: SegmentAndMoat{
			LatestQuarterLabel: "Q3 2026", CurrencyLabel: "USD", ConsolidatedRevM: 127577, ConsolidatedOIM: 40576,
			Segments: []SegmentRow{
				{Name: "Google Services", RevenueM: 96302, YoYGrowthPct: "+10.63%", OperatingIncomeM: 39157, OperatingMarginPct: 40.66, BacklogOrRPO: "N/A"},
				{Name: "Google Cloud", RevenueM: 30709, YoYGrowthPct: "+102.61%", OperatingIncomeM: 11121, OperatingMarginPct: 36.21, BacklogOrRPO: "$560.8B"},
			},
			UnallocatedOIM: -9702,
			MoatPillars: []NamedText{
				{Name: "Network Effects", Text: "Search and YouTube scale."},
				{Name: "Switching Costs", Text: "Google Cloud enterprise workloads."},
			},
		},
		VolatilityAndOptions: VolatilityAndOptions{
			Vol20DPct: 36.8, Vol60DPct: 34.0, Vol1YPct: 30.5, GARCHVolPct: 36.9, VolRegime: "Elevated", HMMState: "Stressed",
			MaxDrawdownPct: -22.5, ATR14: 11.4, ATR14Pct: 4.08, VaR95Pct: -3.2, CVaR95Pct: -4.5,
			Sharpe: 0.45, Sortino: 0.62, Calmar: 0.80, Rf3MTBillPct: 4.37, Beta1YSPY: 1.28, RSI14: 44.0, MACDNote: "Bearish",
			ATMIVPct: 39.16, IVToGARCH: 1.06, IVRegime: "Fair", OTMPutCallSkewPP: 5.43, ImpliedMovePct: 8.72,
			StrategySummary: "Wide Collar",
			RecommendedCollar: &CollarSpec{
				Expiry: "2026-12-24", PutStrike: 250, PutBid: 3.20, PutMid: 3.42, PutAsk: 3.60,
				CallStrike: 305, CallBid: 2.75, CallMid: 3.30, CallAsk: 3.50,
			},
			VolumeProfile: VolumeProfileGuide{VAL: 294.80, POC: 341.56, VAH: 359.54, SupportLevels: "$264.22", ResistanceLevels: "$316.38", DailyStopLevel: 261.80, DailyStopATRMultiple: 1.50},
		},
		RiskMatrix: []RiskItem{
			{Risk: "Capex Overrun", Severity: "High", EarlyWarningTrigger: "Q4 Capex > $75B", Mitigation: "Trim 25%"},
			{Risk: "Cloud Margin Drop", Severity: "Medium", EarlyWarningTrigger: "Cloud OM < 32%", Mitigation: "Re-underwrite"},
			{Risk: "Antitrust", Severity: "High", EarlyWarningTrigger: "Breakup order", Mitigation: "Downgrade to SELL"},
		},
		ActionPlan: ActionPlan{
			BullScenario:             ScenarioCase{TargetRange: "$335-$355", ImpliedReturn: "+20%", ValuationBasis: "22x-23x Fwd P/E", Drivers: "Cloud > 75%"},
			BaseScenario:             ScenarioCase{TargetRange: "$270-$295", ImpliedReturn: "+2%", ValuationBasis: "18.2x Fwd P/E", Drivers: "In-line Capex"},
			BearScenario:             ScenarioCase{TargetRange: "$215-$225", ImpliedReturn: "-21%", ValuationBasis: "14.5x Fwd P/E", Drivers: "FY27 Capex > $250B"},
			BuyTriggers:              []string{"Pullback to $250-$260"},
			SellInvalidationTriggers: []string{"Daily close below $261.80"},
			UpcomingCatalysts:        []string{"Q4 2026 Earnings"},
		},
	}
}

func TestValidateAndNormalizeReport_ValidAndAutoComputed(t *testing.T) {
	r := sampleValidEquityReport()
	price := 279.05
	mcap := 3.43e12
	ledger := EvidenceLedger{LatestPrice: price, MarketCap: mcap}

	errs := ValidateAndNormalizeReport(r, ledger)
	if len(errs) != 0 {
		t.Fatalf("expected 0 validation errors, got: %v", errs)
	}
	if r.Header.MarketCapUSD != 3.47e12 {
		t.Fatalf("expected MarketCapUSD kept at 3.47e12 when within 5%% of ledger, got %.2e", r.Header.MarketCapUSD)
	}
	if r.FinancialPerformance.TTMSummary.GAAPFCFConversionPct != 102.9 {
		t.Fatalf("expected auto-computed GAAPFCFConversionPct=102.9, got %.1f", r.FinancialPerformance.TTMSummary.GAAPFCFConversionPct)
	}
	if r.FinancialPerformance.CapitalAllocation.RemainingATMB != 27.63 {
		t.Fatalf("expected auto-computed RemainingATMB=27.63, got %.2f", r.FinancialPerformance.CapitalAllocation.RemainingATMB)
	}
	if r.VolatilityAndOptions.RecommendedCollar.MidNetCost != 0.12 {
		t.Fatalf("expected MidNetCost=0.12, got %.2f", r.VolatilityAndOptions.RecommendedCollar.MidNetCost)
	}
	if r.FinancialPerformance.BalanceSheet.NetDebtB != -50.0 {
		t.Fatalf("expected NetDebtB=-50.0, got %.2f", r.FinancialPerformance.BalanceSheet.NetDebtB)
	}

	md := RenderReportMarkdown(r)
	rubric := EvaluateReportRubricWithEvidence(md, ledger)
	if !rubric.Passed || rubric.Score != 100 {
		t.Fatalf("rendered markdown failed rubric: score=%d missing=%v", rubric.Score, rubric.MissingItems)
	}
	for _, want := range []string{"$3.47T", "$96,302M", "-$9,702M"} {
		if !strings.Contains(md, want) {
			t.Errorf("expected formatted %q in rendered markdown", want)
		}
	}
	r.FinancialPerformance.TTMSummary.SBCAdjFCFB = -10.66
	r.VolatilityAndOptions.Vol1YPct = 0
	md2 := RenderReportMarkdown(r)
	if strings.Contains(md2, "$-10.66B") || !strings.Contains(md2, "-$10.66B") {
		t.Errorf("expected -$10.66B without $-10.66B")
	}
	if !strings.Contains(md2, "1Y **—**") {
		t.Errorf("expected zero Vol1YPct to render as —")
	}
}

func TestValidateAndNormalizeReport_SchemaHardeningFixes(t *testing.T) {
	r := sampleValidEquityReport()
	// (a) Zero PutAsk / CallBid renders mid-only without $0.00 ask or $0.00 natural.
	r.VolatilityAndOptions.RecommendedCollar.PutAsk = 0
	r.VolatilityAndOptions.RecommendedCollar.CallBid = 0
	// (b) CapEx guidance in Commitments is stripped.
	r.FinancialPerformance.Commitments = CommitmentsBreakdown{
		HeadlineTotalB: 200.0,
		Components:     []NamedAmountB{{Name: "Implied Q4 CapEx", AmountB: 68.0}},
	}
	// (c) Duplicate Perpetuity Stress Anchor prefix and duplicate Net Cash LiquidityNote are cleaned.
	r.FinancialPerformance.BalanceSheet.LiquidityNote = "Net Cash of +$50.00B; Pure-Cash Net Debt"
	r.ActionPlan.PerpetuityStressAnchorNote = "Theoretical Perpetuity Stress Anchor (Quarantined): $113.72 at 0% TG."
	// (d) Prose market cap mismatch ($3.20T vs $3.47T) triggers validation error.
	r.ExecutiveSummary.ThesisBullets = []string{"At $3.20 Trillion market cap, valuation is stretched."}

	price := 279.05
	errs := ValidateAndNormalizeReport(r, EvidenceLedger{LatestPrice: price, MarketCap: 3.47e12})
	if len(errs) == 0 || !strings.Contains(strings.Join(errs, "\n"), "prose market cap ($3.20T) diverges >1.5%") {
		t.Fatalf("expected prose market cap divergence error, got: %v", errs)
	}
	if len(r.FinancialPerformance.Commitments.Components) != 0 {
		t.Fatalf("expected CapEx guidance stripped from Commitments, got: %+v", r.FinancialPerformance.Commitments)
	}
	if r.VolatilityAndOptions.RecommendedCollar.NaturalNetCost != 0 {
		t.Fatalf("expected NaturalNetCost=0 when PutAsk/CallBid=0, got %.2f", r.VolatilityAndOptions.RecommendedCollar.NaturalNetCost)
	}

	md := RenderReportMarkdown(r)
	for _, banned := range []string{"$0.00 ask", "$0.00 bid", "$0.00 natural", "(Net Cash of +$50.00B", "Quarantined):* Theoretical Perpetuity"} {
		if strings.Contains(md, banned) {
			t.Errorf("unexpected %q in rendered markdown", banned)
		}
	}
	if !strings.Contains(md, "*Theoretical Perpetuity Stress Anchor (Quarantined):* $113.72 at 0% TG.") {
		t.Errorf("expected deduplicated perpetuity stress anchor footnote")
	}

	// (e) GEX x Volume Profile Confluence table rendering.
	r.VolatilityAndOptions.GEXProfile = &GEXProfileSummary{
		TotalNetGEXM:     -142.50,
		GammaRegime:      "negative_gamma",
		GammaFlip:        285.00,
		CallWall:         315.00,
		PutWall:          250.00,
		ExpiriesNote:     "front 3 expiries",
		RegimeConfluence: "Double Air-Pocket (Negative Gamma + Thin Volume Support)",
	}
	r.VolatilityAndOptions.ConfluenceZones = []ConfluenceZone{
		{LevelType: "Institutional Support Floor", Price: 250.00, VolumeFeature: "Below VAL", GEXFeature: "Put Wall", Interpretation: "High-conviction collar floor"},
	}
	mdGEX := RenderReportMarkdown(r)
	if !strings.Contains(mdGEX, "Standard OI-based Dealer GEX estimate") {
		t.Errorf("expected OI convention footnote")
	}
	if !strings.Contains(mdGEX, "Net GEX **-$142.50M / 1% move**") {
		t.Errorf("expected -$142.50M GEX formatting, got:\n%s", mdGEX)
	}
	if formatCollarCost(-0.32, "mid-to-mid") != "+$0.32 mid-to-mid net credit" {
		t.Errorf("unexpected formatCollarCost(-0.32): %s", formatCollarCost(-0.32, "mid-to-mid"))
	}

	// (f) HMM prob == 20D vol overwrite, double-negative credit, and sparse QuarterlyRows errors.
	bad := sampleValidEquityReport()
	bad.VolatilityAndOptions.Vol20DPct = 60.73
	bad.VolatilityAndOptions.HMMState = "Stressed (60.73% probability)"
	bad.VolatilityAndOptions.PlaybookNarrative = "Collar yields -$0.32 net credit."
	bad.FinancialPerformance.QuarterlyRows = []QuarterlyFinancialRow{
		{Period: "Q1 2026", RevenueB: 0},
		{Period: "Q2 2026", RevenueB: 0},
		{Period: "Q3 2026", RevenueB: 127.58},
	}
	badErrs := strings.Join(ValidateAndNormalizeReport(bad, EvidenceLedger{}), "\n")
	for _, want := range []string{
		"repeats volatility 60.73%",
		"double-negative or inverted-sign collar credit/debit wording",
		"quarterly_rows has 2 rows with revenue_b=0",
	} {
		if !strings.Contains(badErrs, want) {
			t.Errorf("expected error %q, got:\n%s", want, badErrs)
		}
	}
}

func TestValidateAndNormalizeReport_PipelineHardeningSixFixes(t *testing.T) {
	// 1. EV reconciliation within 1.5% including preferred equity.
	rEV := sampleValidEquityReport()
	rEV.Header.MarketCapUSD = 3.36e12
	rEV.Header.EnterpriseValueUSD = 3.33e12 // ~2.1% above $3.26T reconciled EV
	rEV.FinancialPerformance.BalanceSheet = BalanceSheetSummary{
		CashAndEquivB: 56.33, MarketableSecuritiesB: 208.76, TotalCashB: 265.10,
		TotalDebtB: 141.92, LeaseAdjustmentB: 8.41, PreferredEquityB: 18.02, NetCashB: 114.77,
	}
	errsEV := strings.Join(ValidateAndNormalizeReport(rEV, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.36e12}), "\n")
	if !strings.Contains(errsEV, "diverges >1.5% from market_cap + net_debt + preferred") {
		t.Errorf("expected EV reconciliation error, got:\n%s", errsEV)
	}
	rEV.Header.EnterpriseValueUSD = 3.263e12
	if errsOK := ValidateAndNormalizeReport(rEV, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.36e12}); len(errsOK) != 0 {
		t.Errorf("expected 0 errors with reconciled EV, got: %v", errsOK)
	}

	// 2. HMM state deterministic normalization from ledger.
	rHMM := sampleValidEquityReport()
	rHMM.VolatilityAndOptions.Vol20DPct = 60.73
	rHMM.VolatilityAndOptions.HMMState = "Stressed (60.73% probability)"
	prob := 97.42
	if errsHMM := ValidateAndNormalizeReport(rHMM, EvidenceLedger{
		LatestPrice: 279.05, MarketCap: 3.47e12, HMMRegime: "stressed", HMMRegimeProbPct: &prob,
	}); len(errsHMM) != 0 {
		t.Errorf("expected 0 errors after deterministic HMM normalization, got: %v", errsHMM)
	}
	if rHMM.VolatilityAndOptions.HMMState != "Stressed (97.42% probability)" {
		t.Errorf("expected normalized HMMState 'Stressed (97.42%% probability)', got %q", rHMM.VolatilityAndOptions.HMMState)
	}

	// 3. Collar sign contradiction in StrategySummary.
	rCol := sampleValidEquityReport()
	rCol.VolatilityAndOptions.StrategySummary = "Collar yields $-0.32 mid-to-mid net debit."
	errsCol := strings.Join(ValidateAndNormalizeReport(rCol, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.47e12}), "\n")
	if !strings.Contains(errsCol, "double-negative or inverted-sign collar credit/debit wording") {
		t.Errorf("expected collar sign error in StrategySummary, got:\n%s", errsCol)
	}

	// 4. Scenario target math drift (spot $273.10 / 17.85x = $15.30 EPS -> 20.5x-22x = $314-$337, not $325-$350).
	rScen := sampleValidEquityReport()
	rScen.Header.CurrentPrice = 273.10
	rScen.ValuationAndPeers.TargetMultiples.ForwardPE = 17.85
	rScen.ActionPlan.BullScenario = ScenarioCase{TargetRange: "$325 - $350", ImpliedReturn: "+19.0% to +28.2%", ValuationBasis: "20.5x–22.0x Forward P/E"}
	rScen.ActionPlan.BaseScenario = ScenarioCase{TargetRange: "$255 - $285", ImpliedReturn: "-6.6% to +4.4%", ValuationBasis: "17.5x–18.5x Forward P/E"}
	errsScen := strings.Join(ValidateAndNormalizeReport(rScen, EvidenceLedger{LatestPrice: 273.10, MarketCap: 3.47e12}), "\n")
	if !strings.Contains(errsScen, "Bull Case target_range") || !strings.Contains(errsScen, "Base Case target_range") {
		t.Errorf("expected Bull and Base scenario target math drift errors, got:\n%s", errsScen)
	}
	rScen.ActionPlan.BullScenario.ValuationBasis = "20.5x–22.0x Forward P/E (FY27E EPS of $15.85)"
	rScen.ActionPlan.BaseScenario.ValuationBasis = "17.5x–18.5x Forward P/E (EPS of $15.00)"
	if errsScenOK := ValidateAndNormalizeReport(rScen, EvidenceLedger{LatestPrice: 273.10, MarketCap: 3.47e12}); len(errsScenOK) != 0 {
		t.Errorf("expected 0 errors when explicit EPS basis is stated, got: %v", errsScenOK)
	}

	// 5. Sparse quarterly column pruning (<50% populated columns dropped from Markdown) + validation completeness.
	rQ := sampleValidEquityReport()
	rQ.FinancialPerformance.QuarterlyRows = []QuarterlyFinancialRow{
		{Period: "Q4 2025", OperatingIncomeB: 35.93, OCFB: 52.41, CapexB: 27.86, RepurchasesB: 5.50},
		{Period: "Q1 2026", OperatingIncomeB: 39.70, OCFB: 45.79, CapexB: 35.67, RepurchasesB: 0},
		{Period: "Q2 2026", OperatingIncomeB: 40.77, OCFB: 39.07, CapexB: 44.92, RepurchasesB: 0},
		{Period: "Q3 2026", RevenueB: 127.58, OperatingIncomeB: 40.58, OCFB: 42.29, CapexB: 51.36, RepurchasesB: 0},
	}
	errsQ := strings.Join(ValidateAndNormalizeReport(rQ, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.47e12}), "\n")
	for _, want := range []string{"revenue_b=0", "gross_margin_pct=0", "net_income_b=0", "diluted_eps=0"} {
		if !strings.Contains(errsQ, want) {
			t.Errorf("expected quarterly completeness error %q, got:\n%s", want, errsQ)
		}
	}
	mdQ := RenderReportMarkdown(rQ)
	if !strings.Contains(mdQ, "| Period | Operating Income | OCF | Capex | FCF | Buybacks |") {
		t.Errorf("expected <50%% populated columns pruned and auto-computed FCF in Markdown, got:\n%s", mdQ)
	}

	// 6. Bullet-to-prose redundancy check.
	rRed := sampleValidEquityReport()
	rRed.FinancialPerformance.Narrative = "Returns were -5.4% 1M, +3.2% 3M, +8.4% 6M, +18.6% 1Y with 50D SMA $285.10 and 200D SMA $260.40 on $400.00B revenue."
	rRed.VolatilityAndOptions.PlaybookNarrative = "20D vol is 36.80%, 60D is 34.00%, 1Y is 30.50%, GARCH is 36.90%, VaR is -3.20%, CVaR is -4.50%."
	errsRed := strings.Join(ValidateAndNormalizeReport(rRed, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.47e12}), "\n")
	if !strings.Contains(errsRed, "financial_performance.narrative repeats") || !strings.Contains(errsRed, "volatility_and_options.playbook_narrative repeats") {
		t.Errorf("expected bullet-to-prose redundancy errors for Section 2 and Section 4, got:\n%s", errsRed)
	}

	// 7. TailRiskMethod renders cleanly as (GARCH-t FHS) and raw snake_case token is blocked in prose.
	rFHS := sampleValidEquityReport()
	rFHS.VolatilityAndOptions.TailRiskMethod = "garch_t_fhs"
	rFHS.VolatilityAndOptions.GARCHModelType = "gjr_garch_111"
	rFHS.VolatilityAndOptions.VaR95_5DPct = -7.85
	rFHS.VolatilityAndOptions.CVaR95_5DPct = -10.40
	rFHS.VolatilityAndOptions.FHSDiagnosticsNote = "Ljung-Box residual checks passed; EVT 99% tail calibrated."
	if errsFHS := ValidateAndNormalizeReport(rFHS, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.47e12}); len(errsFHS) != 0 {
		t.Errorf("expected 0 errors for GJR-GARCH FHS report, got: %v", errsFHS)
	}
	mdFHS := RenderReportMarkdown(rFHS)
	for _, want := range []string{
		"GJR-GARCH(1,1,1) **36.90%**",
		"5D 95% VaR **-7.85%** | 5D CVaR **-10.40%**",
		"(GARCH-t FHS)",
		"Ljung-Box residual checks passed; EVT 99% tail calibrated.",
	} {
		if !strings.Contains(mdFHS, want) {
			t.Errorf("expected %q in rendered Markdown, got:\n%s", want, mdFHS)
		}
	}
	for _, banned := range []string{"garch_t_fhs", "gjr_garch_111", "garch_11", "ewma_vt_fallback", "ewma_fhs_fallback"} {
		if strings.Contains(mdFHS, banned) {
			t.Errorf("raw snake_case token %q leaked into rendered Markdown", banned)
		}
	}

	// 8. EWMA-VT fallback model & method render cleanly with zero raw snake_case leaks.
	rEWMA := sampleValidEquityReport()
	rEWMA.VolatilityAndOptions.GARCHModelType = "ewma_vt_fallback"
	rEWMA.VolatilityAndOptions.TailRiskMethod = "ewma_fhs_fallback"
	if errsEWMA := ValidateAndNormalizeReport(rEWMA, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.47e12}); len(errsEWMA) != 0 {
		t.Errorf("expected 0 errors for EWMA-VT fallback report, got: %v", errsEWMA)
	}
	mdEWMA := RenderReportMarkdown(rEWMA)
	if !strings.Contains(mdEWMA, "EWMA-VT **36.90%**") || !strings.Contains(mdEWMA, "(EWMA-VT FHS)") {
		t.Errorf("expected EWMA-VT and (EWMA-VT FHS) in Markdown, got:\n%s", mdEWMA)
	}
	if strings.Contains(mdEWMA, "ewma_vt_fallback") || strings.Contains(mdEWMA, "ewma_fhs_fallback") {
		t.Errorf("raw EWMA snake_case tokens leaked into rendered Markdown")
	}

	// 9. proseLeakBlocklist catches new GARCH/EWMA snake_case tokens in narrative and diagnostics note.
	for _, token := range []string{"gjr_garch_111", "garch_11", "ewma_vt_fallback", "ewma_fhs_fallback"} {
		rLeak := sampleValidEquityReport()
		rLeak.VolatilityAndOptions.FHSDiagnosticsNote = "Model fell back to " + token
		errsLeak := strings.Join(ValidateAndNormalizeReport(rLeak, EvidenceLedger{LatestPrice: 279.05, MarketCap: 3.47e12}), "\n")
		if !strings.Contains(errsLeak, "prose leak detected") || !strings.Contains(errsLeak, token) {
			t.Errorf("expected proseLeakBlocklist error for %q, got:\n%s", token, errsLeak)
		}
	}
}

func TestValidateAndNormalizeReport_CatchesAllInvariants(t *testing.T) {
	r := sampleValidEquityReport()
	r.FinancialPerformance.Commitments = CommitmentsBreakdown{
		HeadlineTotalB: 518.0,
		Components:     []NamedAmountB{{Name: "Supply", AmountB: 390.0}, {Name: "Infra", AmountB: 102.0}},
	}
	r.SegmentAndMoat.UnallocatedOIM = -1000.0 // breaks 40576M consolidated OI
	r.FinancialPerformance.CapitalAllocation.RealizedATMB = 0
	r.VolatilityAndOptions.RecommendedCollar = &CollarSpec{
		Expiry: "2026-12-24", PutStrike: 320, PutBid: 1.80, PutMid: 1.89, PutAsk: 1.85, // inverted ask < mid
		CallStrike: 380, CallBid: 0.08, CallMid: 0.10, CallAsk: 0.12, // <25% offset
	}
	r.ValuationAndPeers.DCF = DCFSummary{BaseValue: 100.0}
	r.ExecutiveSummary.Conviction = "High" // >50% DCF disconnect + Base target +2%
	r.FinancialPerformance.Narrative = "nearest_support triggered Phase 2"

	price := 279.05
	errs := ValidateAndNormalizeReport(r, EvidenceLedger{LatestPrice: price})
	joined := strings.Join(errs, "\n")
	for _, want := range []string{
		"commitments components sum",
		"segment OI sum + unallocated",
		"ATM cash-flow floor violated",
		"collar put quotes inverted",
		"offsets <25% of put",
		"conviction must be Medium or Low",
		"prose leak detected",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("expected error containing %q, got:\n%s", want, joined)
		}
	}
}
