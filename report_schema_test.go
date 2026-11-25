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
			EnterpriseValueUSD: 3.52e12,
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
			BullScenario:             ScenarioCase{TargetRange: "$335-$355", ImpliedReturn: "+20%", ValuationBasis: "21x Fwd P/E", Drivers: "Cloud > 75%"},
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
	for _, want := range []string{
		"### Dealer GEX & Volume Profile Confluence",
		"Negative Gamma (Trend-Amplifying)",
		"Call Wall: **$315.00** | Put Wall: **$250.00**",
		"Double Air-Pocket",
		"| Institutional Support Floor | $250.00 | Below VAL | Put Wall | High-conviction collar floor |",
		"Standard OI-based Dealer GEX estimate",
	} {
		if !strings.Contains(mdGEX, want) {
			t.Errorf("expected %q in GEX rendered markdown", want)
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
