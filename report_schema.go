package main

import (
	"fmt"
	"math"
	"strings"
	"time"
)

// EquityReport is the structured JSON contract produced by Phase 2 synthesis
// before deterministic Go validation, normalization, and Markdown rendering.
type EquityReport struct {
	Header               ReportHeader         `json:"header"`
	ExecutiveSummary     ExecutiveSummary     `json:"executive_summary"`
	FinancialPerformance FinancialPerformance `json:"financial_performance"`
	ValuationAndPeers    ValuationAndPeers    `json:"valuation_and_peers"`
	SegmentAndMoat       SegmentAndMoat       `json:"segment_and_moat"`
	VolatilityAndOptions VolatilityAndOptions `json:"volatility_and_options"`
	RiskMatrix           []RiskItem           `json:"risk_matrix"`
	ActionPlan           ActionPlan           `json:"action_plan"`
}

type ReportHeader struct {
	Ticker             string  `json:"ticker"`
	CompanyName        string  `json:"company_name"`
	Exchange           string  `json:"exchange"`
	Sector             string  `json:"sector"`
	ReportDateET       string  `json:"report_date_et"`
	CurrentPrice       float64 `json:"current_price"`
	MarketCapUSD       float64 `json:"market_cap_usd"`
	EnterpriseValueUSD float64 `json:"enterprise_value_usd"`
	CurrencyNote       string  `json:"currency_note"`
}

type ExecutiveSummary struct {
	Rating        string   `json:"rating"`
	Conviction    string   `json:"conviction"`
	Horizon       string   `json:"horizon"`
	MoatRating    string   `json:"moat_rating"`
	MoatTrend     string   `json:"moat_trend"`
	ThesisBullets []string `json:"thesis_bullets"`
}

type FinancialPerformance struct {
	PriceReturns      PriceReturns            `json:"price_returns"`
	QuarterlyCurrency string                  `json:"quarterly_currency"`
	QuarterlyRows     []QuarterlyFinancialRow `json:"quarterly_rows"`
	TTMSummary        TTMSummary              `json:"ttm_summary"`
	BalanceSheet      BalanceSheetSummary     `json:"balance_sheet"`
	CapitalAllocation CapitalAllocation       `json:"capital_allocation"`
	Commitments       CommitmentsBreakdown    `json:"commitments"`
	Narrative         string                  `json:"narrative"`
}

type PriceReturns struct {
	Return1W string  `json:"return_1w"`
	Return1M string  `json:"return_1m"`
	Return3M string  `json:"return_3m"`
	Return6M string  `json:"return_6m"`
	Return1Y string  `json:"return_1y"`
	SMA50    float64 `json:"sma_50"`
	SMA200   float64 `json:"sma_200"`
	High52W  float64 `json:"high_52w"`
	Low52W   float64 `json:"low_52w"`
}

type QuarterlyFinancialRow struct {
	Period             string  `json:"period"`
	RevenueB           float64 `json:"revenue_b"`
	GrossMarginPct     float64 `json:"gross_margin_pct"`
	OperatingIncomeB   float64 `json:"operating_income_b"`
	OperatingMarginPct float64 `json:"operating_margin_pct"`
	NetIncomeB         float64 `json:"net_income_b"`
	DilutedEPS         float64 `json:"diluted_eps"`
	OCFB               float64 `json:"ocf_b"`
	CapexB             float64 `json:"capex_b"`
	FCFB               float64 `json:"fcf_b"`
	RepurchasesB       float64 `json:"repurchases_b"`
}

type TTMSummary struct {
	RevenueB               float64 `json:"revenue_b"`
	GrossMarginPct         float64 `json:"gross_margin_pct"`
	OperatingIncomeB       float64 `json:"operating_income_b"`
	OperatingMarginPct     float64 `json:"operating_margin_pct"`
	PretaxMarginPct        float64 `json:"pretax_margin_pct"`
	NetIncomeB             float64 `json:"net_income_b"`
	DilutedEPS             float64 `json:"diluted_eps"`
	OCFB                   float64 `json:"ocf_b"`
	CapexB                 float64 `json:"capex_b"`
	GAAPFCFB               float64 `json:"gaap_fcf_b"`
	SBCB                   float64 `json:"sbc_b"`
	SBCAdjFCFB             float64 `json:"sbc_adj_fcf_b"`
	GAAPFCFConversionPct   float64 `json:"gaap_fcf_conversion_pct"`
	SBCAdjFCFConversionPct float64 `json:"sbc_adj_fcf_conversion_pct"`
	NonOpSwingsNote        string  `json:"non_op_swings_note"`
}

type BalanceSheetSummary struct {
	CashAndEquivB         float64 `json:"cash_and_equiv_b"`
	MarketableSecuritiesB float64 `json:"marketable_securities_b"`
	TotalCashB            float64 `json:"total_cash_b"`
	TotalDebtB            float64 `json:"total_debt_b"`
	LeaseAdjustmentB      float64 `json:"lease_adjustment_b"`
	NetCashB              float64 `json:"net_cash_b"`
	NetDebtB              float64 `json:"net_debt_b"`
	PureCashNetDebtB      float64 `json:"pure_cash_net_debt_b"`
	LiquidityNote         string  `json:"liquidity_note"`
}

type CapitalAllocation struct {
	InitialATMB               float64 `json:"initial_atm_b"`
	RealizedATMB              float64 `json:"realized_atm_b"`
	RemainingATMB             float64 `json:"remaining_atm_b"`
	CashFlowCommonIssuanceB   float64 `json:"cash_flow_common_issuance_b"`
	NonATMCommonIssuanceB     float64 `json:"non_atm_common_issuance_b"`
	PreferredIssuanceB        float64 `json:"preferred_issuance_b"`
	TotalRealizedEquityB      float64 `json:"total_realized_equity_b"`
	TTMBuybacksB              float64 `json:"ttm_buybacks_b"`
	NetDilutionB              float64 `json:"net_dilution_b"`
	TTMDebtIssuanceB          float64 `json:"ttm_debt_issuance_b"`
	SpecialDividendPerShare   float64 `json:"special_dividend_per_share"`
	SpecialDividendExDate     string  `json:"special_dividend_ex_date"`
	SpecialDividendTotalB     float64 `json:"special_dividend_total_b"`
	CapitalStructureNarrative string  `json:"capital_structure_narrative"`
}

type NamedAmountB struct {
	Name    string  `json:"name"`
	AmountB float64 `json:"amount_b"`
}

type CommitmentsBreakdown struct {
	HeadlineTotalB     float64        `json:"headline_total_b"`
	Components         []NamedAmountB `json:"components"`
	OverlapExplanation string         `json:"overlap_explanation"`
}

type ValuationAndPeers struct {
	IsFinancialSector  bool               `json:"is_financial_sector"`
	WACC               WACCSummary        `json:"wacc"`
	DCF                DCFSummary         `json:"dcf"`
	TargetMultiples    TargetMultiples    `json:"target_multiples"`
	Peers              []PeerRow          `json:"peers"`
	AlignedPeerMedians AlignedPeerMedians `json:"aligned_peer_medians"`
	Narrative          string             `json:"narrative"`
}

type WACCSummary struct {
	WACCPct          float64 `json:"wacc_pct"`
	Beta5YBlume      float64 `json:"beta_5y_blume"`
	Rf10YTreasuryPct float64 `json:"rf_10y_treasury_pct"`
}

type DCFSummary struct {
	BaseValue                  float64 `json:"base_value"`
	TwoStageCapexBase          float64 `json:"two_stage_capex_base"`
	Fade10YBase                float64 `json:"fade_10y_base"`
	ReverseDCFCAGR5YPct        float64 `json:"reverse_dcf_cagr_5y_pct"`
	ReverseDCFCAGR10YPct       float64 `json:"reverse_dcf_cagr_10y_pct"`
	ZeroTGStressAnchor         float64 `json:"zero_tg_stress_anchor"`
	TG15Value                  float64 `json:"tg_15_value"`
	TG25Value                  float64 `json:"tg_25_value"`
	PostDividendAdjustmentNote string  `json:"post_dividend_adjustment_note"`
	AssumptionsNote            string  `json:"assumptions_note"`
}

type TargetMultiples struct {
	TrailingPE          float64 `json:"trailing_pe"`
	TrailingPEDistorted bool    `json:"trailing_pe_distorted"`
	ForwardPE           float64 `json:"forward_pe"`
	EVEBITDA            float64 `json:"ev_ebitda"`
	NormEVEBITDA        float64 `json:"norm_ev_ebitda"`
	EVSales             float64 `json:"ev_sales"`
	PriceToSales        float64 `json:"price_to_sales"`
	PriceToBook         float64 `json:"price_to_book"`
	PriceToTBV          float64 `json:"price_to_tbv"`
	ROEPct              float64 `json:"roe_pct"`
	ROEDistorted        bool    `json:"roe_distorted"`
	DistortionFootnote  string  `json:"distortion_footnote"`
}

type PeerRow struct {
	Ticker             string  `json:"ticker"`
	TrailingPE         float64 `json:"trailing_pe"`
	ForwardPE          float64 `json:"forward_pe"`
	EVEBITDA           float64 `json:"ev_ebitda"`
	EVSales            float64 `json:"ev_sales"`
	PriceToBook        float64 `json:"price_to_book"`
	GrossMarginPct     float64 `json:"gross_margin_pct"`
	OperatingMarginPct float64 `json:"operating_margin_pct"`
	ROEPct             float64 `json:"roe_pct"`
	IsAligned          bool    `json:"is_aligned"`
	IsDistorted        bool    `json:"is_distorted"`
}

type AlignedPeerMedians struct {
	TrailingPE           float64 `json:"trailing_pe"`
	ForwardPE            float64 `json:"forward_pe"`
	EVEBITDA             float64 `json:"ev_ebitda"`
	EVSales              float64 `json:"ev_sales"`
	PriceToBook          float64 `json:"price_to_book"`
	ROEPct               float64 `json:"roe_pct"`
	ExcludedOutliersNote string  `json:"excluded_outliers_note"`
}

type SegmentAndMoat struct {
	LatestQuarterLabel string       `json:"latest_quarter_label"`
	CurrencyLabel      string       `json:"currency_label"`
	ConsolidatedRevM   float64      `json:"consolidated_rev_m"`
	ConsolidatedOIM    float64      `json:"consolidated_oi_m"`
	Segments           []SegmentRow `json:"segments"`
	UnallocatedOIM     float64      `json:"unallocated_oi_m"`
	MoatPillars        []NamedText  `json:"moat_pillars"`
	GuidanceSummary    string       `json:"guidance_summary"`
}

type SegmentRow struct {
	Name               string  `json:"name"`
	RevenueM           float64 `json:"revenue_m"`
	YoYGrowthPct       string  `json:"yoy_growth_pct"`
	OperatingIncomeM   float64 `json:"operating_income_m"`
	OperatingMarginPct float64 `json:"operating_margin_pct"`
	BacklogOrRPO       string  `json:"backlog_or_rpo"`
}

type NamedText struct {
	Name string `json:"name"`
	Text string `json:"text"`
}

type VolatilityAndOptions struct {
	Vol20DPct         float64            `json:"vol_20d_pct"`
	Vol60DPct         float64            `json:"vol_60d_pct"`
	Vol1YPct          float64            `json:"vol_1y_pct"`
	GARCHVolPct       float64            `json:"garch_vol_pct"`
	VolRegime         string             `json:"vol_regime"`
	HMMState          string             `json:"hmm_state"`
	MaxDrawdownPct    float64            `json:"max_drawdown_pct"`
	ATR14             float64            `json:"atr_14"`
	ATR14Pct          float64            `json:"atr_14_pct"`
	VaR95Pct          float64            `json:"var_95_pct"`
	CVaR95Pct         float64            `json:"cvar_95_pct"`
	Sharpe            float64            `json:"sharpe"`
	Sortino           float64            `json:"sortino"`
	Calmar            float64            `json:"calmar"`
	Rf3MTBillPct      float64            `json:"rf_3m_tbill_pct"`
	Beta1YSPY         float64            `json:"beta_1y_spy"`
	RSI14             float64            `json:"rsi_14"`
	MACDNote          string             `json:"macd_note"`
	ShortInterestNote string             `json:"short_interest_note"`
	ATMIVPct          float64            `json:"atm_iv_pct"`
	IVToGARCH         float64            `json:"iv_to_garch"`
	IVRegime          string             `json:"iv_regime"`
	OTMPutCallSkewPP  float64            `json:"otm_put_call_skew_pp"`
	ImpliedMovePct    float64            `json:"implied_move_pct"`
	StrategySummary   string             `json:"strategy_summary"`
	RecommendedCollar *CollarSpec        `json:"recommended_collar"`
	OutrightPut       *PutSpec           `json:"outright_put"`
	VolumeProfile     VolumeProfileGuide `json:"volume_profile"`
	PlaybookNarrative string             `json:"playbook_narrative"`
}

type CollarSpec struct {
	Expiry            string  `json:"expiry"`
	PutStrike         float64 `json:"put_strike"`
	PutBid            float64 `json:"put_bid"`
	PutMid            float64 `json:"put_mid"`
	PutAsk            float64 `json:"put_ask"`
	CallStrike        float64 `json:"call_strike"`
	CallBid           float64 `json:"call_bid"`
	CallMid           float64 `json:"call_mid"`
	CallAsk           float64 `json:"call_ask"`
	MidNetCost        float64 `json:"mid_net_cost"`
	NaturalNetCost    float64 `json:"natural_net_cost"`
	OCCAdjustmentNote string  `json:"occ_adjustment_note"`
}

type PutSpec struct {
	Expiry string  `json:"expiry"`
	Strike float64 `json:"strike"`
	Bid    float64 `json:"bid"`
	Mid    float64 `json:"mid"`
	Ask    float64 `json:"ask"`
}

type VolumeProfileGuide struct {
	VAL                  float64 `json:"val"`
	POC                  float64 `json:"poc"`
	VAH                  float64 `json:"vah"`
	SupportLevels        string  `json:"support_levels"`
	ResistanceLevels     string  `json:"resistance_levels"`
	DailyStopLevel       float64 `json:"daily_stop_level"`
	DailyStopATRMultiple float64 `json:"daily_stop_atr_multiple"`
}

type RiskItem struct {
	Risk                string `json:"risk"`
	Severity            string `json:"severity"`
	EarlyWarningTrigger string `json:"early_warning_trigger"`
	Mitigation          string `json:"mitigation"`
}

type ActionPlan struct {
	BullScenario               ScenarioCase `json:"bull_scenario"`
	BaseScenario               ScenarioCase `json:"base_scenario"`
	BearScenario               ScenarioCase `json:"bear_scenario"`
	PerpetuityStressAnchorNote string       `json:"perpetuity_stress_anchor_note"`
	BuyTriggers                []string     `json:"buy_triggers"`
	SellInvalidationTriggers   []string     `json:"sell_invalidation_triggers"`
	UpcomingCatalysts          []string     `json:"upcoming_catalysts"`
}

type ScenarioCase struct {
	TargetRange    string `json:"target_range"`
	ImpliedReturn  string `json:"implied_return"`
	ValuationBasis string `json:"valuation_basis"`
	Drivers        string `json:"drivers"`
}

var proseLeakBlocklist = []string{
	"nearest_support",
	"bearish_below_50_200",
	"dcf_zero_terminal_value",
	"rich_options",
	"cash_secured_put_or_wide_collar",
	"Phase 1",
	"Phase 2",
	"Evidence Ledger",
	"context deadline exceeded",
	"Net Cash of -$",
}

// ValidateAndNormalizeReport deterministically populates computed fields and enforces
// institutional arithmetic, options, DCF, ATM, and hygiene invariants.
func ValidateAndNormalizeReport(r *EquityReport, ledger EvidenceLedger) []string {
	if r == nil {
		return []string{"report is nil"}
	}

	// Deterministic injections and auto-computations.
	r.Header.ReportDateET = marketDateString(time.Now())
	if ledger.MarketCap > 0 {
		r.Header.MarketCapUSD = ledger.MarketCap
	}
	if r.FinancialPerformance.TTMSummary.NetIncomeB > 0 {
		ttm := &r.FinancialPerformance.TTMSummary
		if ttm.GAAPFCFB != 0 {
			ttm.GAAPFCFConversionPct = math.Round((ttm.GAAPFCFB/ttm.NetIncomeB)*1000) / 10
		}
		if ttm.SBCAdjFCFB != 0 {
			ttm.SBCAdjFCFConversionPct = math.Round((ttm.SBCAdjFCFB/ttm.NetIncomeB)*1000) / 10
		}
	}
	capAlloc := &r.FinancialPerformance.CapitalAllocation
	if capAlloc.InitialATMB > 0 && capAlloc.RealizedATMB >= 0 {
		capAlloc.RemainingATMB = math.Round((capAlloc.InitialATMB-capAlloc.RealizedATMB)*100) / 100
	}
	if c := r.VolatilityAndOptions.RecommendedCollar; c != nil {
		c.MidNetCost = math.Round((c.PutMid-c.CallMid)*100) / 100
		if c.PutAsk > 0 && c.CallBid >= 0 {
			c.NaturalNetCost = math.Round((c.PutAsk-c.CallBid)*100) / 100
		}
	}
	bs := &r.FinancialPerformance.BalanceSheet
	if bs.NetCashB > 0 {
		bs.NetDebtB = -bs.NetCashB
	} else if bs.NetDebtB > 0 {
		bs.NetCashB = -bs.NetDebtB
	}

	var errs []string

	// 1. Price within 5% of ledger.LatestPrice.
	if ledger.LatestPrice > 0 {
		if r.Header.CurrentPrice <= 0 {
			errs = append(errs, fmt.Sprintf("header.current_price must be > 0 (expected ~$%.2f)", ledger.LatestPrice))
		} else if math.Abs(r.Header.CurrentPrice-ledger.LatestPrice)/ledger.LatestPrice > 0.05 {
			errs = append(errs, fmt.Sprintf("header.current_price ($%.2f) diverges >5%% from live spot ($%.2f)", r.Header.CurrentPrice, ledger.LatestPrice))
		}
	}

	// 2. Commitments component sum check.
	comm := r.FinancialPerformance.Commitments
	if len(comm.Components) > 0 && comm.HeadlineTotalB > 0 {
		sum := 0.0
		for _, comp := range comm.Components {
			sum += comp.AmountB
		}
		if math.Abs(sum-comm.HeadlineTotalB) > 1.0 && strings.TrimSpace(comm.OverlapExplanation) == "" {
			errs = append(errs, fmt.Sprintf("commitments components sum ($%.2fB) != headline_total_b ($%.2fB) without overlap_explanation", sum, comm.HeadlineTotalB))
		}
	}

	// 3. Segment OI reconciliation check.
	seg := r.SegmentAndMoat
	if len(seg.Segments) > 0 && seg.ConsolidatedOIM != 0 {
		sumOI := seg.UnallocatedOIM
		for _, row := range seg.Segments {
			sumOI += row.OperatingIncomeM
		}
		if math.Abs(sumOI-seg.ConsolidatedOIM)/math.Abs(seg.ConsolidatedOIM) > 0.03 {
			errs = append(errs, fmt.Sprintf("segment OI sum + unallocated (%.2fM) != consolidated_oi_m (%.2fM)", sumOI, seg.ConsolidatedOIM))
		}
	}

	// 4. ATM Cash-Flow Floor rule.
	if capAlloc.InitialATMB > 0 && capAlloc.CashFlowCommonIssuanceB > 0 && capAlloc.RealizedATMB == 0 {
		errs = append(errs, fmt.Sprintf("ATM cash-flow floor violated: initial_atm_b=%.2fB and cash_flow_common_issuance_b=%.2fB > 0, but realized_atm_b=0", capAlloc.InitialATMB, capAlloc.CashFlowCommonIssuanceB))
	}

	// 5. Collar quote sanity and 25% minimum call offset.
	if c := r.VolatilityAndOptions.RecommendedCollar; c != nil {
		if c.PutBid > c.PutMid+1e-6 || (c.PutAsk > 0 && c.PutMid > c.PutAsk+1e-6) {
			errs = append(errs, fmt.Sprintf("collar put quotes inverted: bid=%.2f mid=%.2f ask=%.2f", c.PutBid, c.PutMid, c.PutAsk))
		}
		if c.CallBid > c.CallMid+1e-6 || (c.CallAsk > 0 && c.CallMid > c.CallAsk+1e-6) {
			errs = append(errs, fmt.Sprintf("collar call quotes inverted: bid=%.2f mid=%.2f ask=%.2f", c.CallBid, c.CallMid, c.CallAsk))
		}
		if c.PutAsk > 0 && c.NaturalNetCost < c.MidNetCost-0.01 {
			errs = append(errs, fmt.Sprintf("collar natural_net_cost ($%.2f) < mid_net_cost ($%.2f)", c.NaturalNetCost, c.MidNetCost))
		}
		if c.PutMid > 0 && (c.CallMid/c.PutMid < 0.25 || c.CallMid < 0.25) {
			errs = append(errs, fmt.Sprintf("collar call ($%.2f) offsets <25%% of put ($%.2f) or <$0.25; suppress collar and recommend outright put", c.CallMid, c.PutMid))
		}
	}

	// 6. >50% DCF conviction cap.
	spot := r.Header.CurrentPrice
	if spot > 0 {
		primaryDCF := r.ValuationAndPeers.DCF.BaseValue
		if r.ValuationAndPeers.DCF.Fade10YBase > 0 {
			primaryDCF = r.ValuationAndPeers.DCF.Fade10YBase
		}
		if r.ValuationAndPeers.DCF.TwoStageCapexBase > 0 {
			primaryDCF = r.ValuationAndPeers.DCF.TwoStageCapexBase
		}
		if primaryDCF > 0 && (spot-primaryDCF)/spot > 0.50 {
			if strings.EqualFold(strings.TrimSpace(r.ExecutiveSummary.Conviction), "High") &&
				scenarioImpliesNearOrAboveSpot(r.ActionPlan.BaseScenario.ImpliedReturn) {
				errs = append(errs, fmt.Sprintf("primary DCF ($%.2f) implies >50%% downside vs spot ($%.2f) while Base target is near/above spot; conviction must be Medium or Low, not High", primaryDCF, spot))
			}
		}
	}

	// 7. Prose leak blocklist across all narrative strings.
	allText := strings.Join([]string{
		strings.Join(r.ExecutiveSummary.ThesisBullets, "\n"),
		r.FinancialPerformance.Narrative,
		r.FinancialPerformance.CapitalAllocation.CapitalStructureNarrative,
		r.ValuationAndPeers.Narrative,
		r.SegmentAndMoat.GuidanceSummary,
		r.VolatilityAndOptions.PlaybookNarrative,
		r.ActionPlan.BaseScenario.Drivers,
		r.ActionPlan.BullScenario.Drivers,
		r.ActionPlan.BearScenario.Drivers,
	}, "\n")
	for _, banned := range proseLeakBlocklist {
		if strings.Contains(allText, banned) {
			errs = append(errs, fmt.Sprintf("prose leak detected: banned internal token %q", banned))
		}
	}

	// 8. Required completeness & Financial Services mode.
	moat := strings.TrimSpace(r.ExecutiveSummary.MoatRating)
	if moat != "Wide" && moat != "Narrow" && moat != "None" {
		errs = append(errs, fmt.Sprintf("moat_rating %q must be Wide, Narrow, or None", r.ExecutiveSummary.MoatRating))
	}
	if strings.TrimSpace(r.ActionPlan.BullScenario.TargetRange) == "" ||
		strings.TrimSpace(r.ActionPlan.BaseScenario.TargetRange) == "" ||
		strings.TrimSpace(r.ActionPlan.BearScenario.TargetRange) == "" {
		errs = append(errs, "action_plan must include Bull, Base, and Bear target_range")
	}
	if len(r.RiskMatrix) < 3 {
		errs = append(errs, fmt.Sprintf("risk_matrix must have at least 3 items, got %d", len(r.RiskMatrix)))
	}
	if r.ValuationAndPeers.IsFinancialSector {
		tm := r.ValuationAndPeers.TargetMultiples
		if tm.EVEBITDA != 0 || tm.NormEVEBITDA != 0 || tm.EVSales != 0 {
			errs = append(errs, "financial sector mode must suppress target EV/EBITDA and EV/Sales (must be 0)")
		}
	}

	return errs
}

func scenarioImpliesNearOrAboveSpot(ret string) bool {
	s := strings.TrimSpace(ret)
	if s == "" {
		return true
	}
	if strings.Contains(s, "+") {
		return true
	}
	return !strings.Contains(s, "-") || strings.Contains(s, "-0.") || strings.Contains(s, "-1.") ||
		strings.Contains(s, "-2.") || strings.Contains(s, "-3.") || strings.Contains(s, "-4.")
}

// RenderReportMarkdown deterministically renders a validated EquityReport into institutional Markdown.
func RenderReportMarkdown(r *EquityReport) string {
	var b strings.Builder
	h := r.Header
	es := r.ExecutiveSummary
	fp := r.FinancialPerformance
	vp := r.ValuationAndPeers
	sm := r.SegmentAndMoat
	vo := r.VolatilityAndOptions

	fmt.Fprintf(&b, "# Institutional Equity Research Report: %s (%s)\n\n", h.CompanyName, h.Ticker)
	fmt.Fprintf(&b, "**Report Date:** %s  \n", h.ReportDateET)
	fmt.Fprintf(&b, "**Sector / Industry:** %s | **Exchange:** %s  \n", h.Sector, h.Exchange)
	if h.CurrencyNote != "" {
		fmt.Fprintf(&b, "**Currency Basis:** %s  \n", h.CurrencyNote)
	}
	b.WriteString("\n---\n\n")

	// Section 1
	b.WriteString("## 1. Executive Summary & Verdict\n\n")
	fmt.Fprintf(&b, "* **Rating:** **%s** | **Conviction:** **%s** | **Suggested Horizon:** **%s**\n", es.Rating, es.Conviction, es.Horizon)
	fmt.Fprintf(&b, "* **Current Price:** **$%.2f** | **Market Capitalization:** **%s**", h.CurrentPrice, formatUSDCompact(h.MarketCapUSD))
	if !vp.IsFinancialSector && h.EnterpriseValueUSD > 0 {
		fmt.Fprintf(&b, " | **Enterprise Value:** **%s**", formatUSDCompact(h.EnterpriseValueUSD))
	}
	b.WriteString("\n")
	fmt.Fprintf(&b, "* **Moat Rating:** **%s** | **Moat Trend:** **%s**\n\n", es.MoatRating, es.MoatTrend)
	b.WriteString("### Core Investment Thesis\n")
	for _, bullet := range es.ThesisBullets {
		fmt.Fprintf(&b, "* %s\n", strings.TrimSpace(bullet))
	}
	b.WriteString("\n---\n\n")

	// Section 2
	b.WriteString("## 2. Performance Analysis\n\n")
	pr := fp.PriceReturns
	fmt.Fprintf(&b, "* **Returns:** 1W %s | 1M %s | 3M %s | 6M %s | 1Y %s\n", pr.Return1W, pr.Return1M, pr.Return3M, pr.Return6M, pr.Return1Y)
	fmt.Fprintf(&b, "* **Trend Benchmarks:** 50D SMA $%.2f | 200D SMA $%.2f | 52W Range $%.2f – $%.2f\n\n", pr.SMA50, pr.SMA200, pr.Low52W, pr.High52W)

	if len(fp.QuarterlyRows) > 0 {
		curr := fp.QuarterlyCurrency
		if curr == "" {
			curr = "USD"
		}
		fmt.Fprintf(&b, "### Quarterly Financial Trajectory (%s Billions)\n", curr)
		b.WriteString("| Period | Revenue | Gross Margin | Operating Income | Op Margin | Net Income | Diluted EPS | OCF | Capex | FCF | Buybacks |\n")
		b.WriteString("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
		for _, q := range fp.QuarterlyRows {
			fmt.Fprintf(&b, "| %s | %.2f | %.2f%% | %.2f | %.2f%% | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
				q.Period, q.RevenueB, q.GrossMarginPct, q.OperatingIncomeB, q.OperatingMarginPct,
				q.NetIncomeB, q.DilutedEPS, q.OCFB, q.CapexB, q.FCFB, q.RepurchasesB)
		}
		b.WriteString("\n")
	}

	ttm := fp.TTMSummary
	fmt.Fprintf(&b, "* **TTM GAAP Summary:** Revenue **$%.2fB** | Gross Margin **%.2f%%** | Operating Margin **%.2f%%** | Net Income **$%.2fB** | Diluted EPS **$%.2f**\n",
		ttm.RevenueB, ttm.GrossMarginPct, ttm.OperatingMarginPct, ttm.NetIncomeB, ttm.DilutedEPS)
	fmt.Fprintf(&b, "* **Cash Flow & SBC Reconciliation:** OCF **$%.2fB** | Capex **$%.2fB** | GAAP FCF **$%.2fB** (**%.1f%%** GAAP Net Income conversion) | SBC **$%.2fB** | SBC-Adjusted FCF **$%.2fB** (**%.1f%%** conversion)\n",
		ttm.OCFB, ttm.CapexB, ttm.GAAPFCFB, ttm.GAAPFCFConversionPct, ttm.SBCB, ttm.SBCAdjFCFB, ttm.SBCAdjFCFConversionPct)
	if ttm.NonOpSwingsNote != "" {
		fmt.Fprintf(&b, "* **Non-Operating Swings:** %s\n", ttm.NonOpSwingsNote)
	}

	bs := fp.BalanceSheet
	if !vp.IsFinancialSector {
		if bs.NetCashB > 0 {
			fmt.Fprintf(&b, "* **Balance Sheet & Liquidity:** Total Cash **$%.2fB** (Cash & Equiv $%.2fB + Marketable Securities $%.2fB) vs. Debt **$%.2fB** (Lease Adj. $%.2fB) -> **Net Cash of +$%.2fB (Net Debt: -$%.2fB)**",
				bs.TotalCashB, bs.CashAndEquivB, bs.MarketableSecuritiesB, bs.TotalDebtB, bs.LeaseAdjustmentB, bs.NetCashB, bs.NetCashB)
		} else {
			fmt.Fprintf(&b, "* **Balance Sheet & Liquidity:** Total Cash **$%.2fB** (Cash & Equiv $%.2fB + Marketable Securities $%.2fB) vs. Debt **$%.2fB** (Lease Adj. $%.2fB) -> **Net Debt of $%.2fB**",
				bs.TotalCashB, bs.CashAndEquivB, bs.MarketableSecuritiesB, bs.TotalDebtB, bs.LeaseAdjustmentB, bs.NetDebtB)
		}
		if bs.PureCashNetDebtB != 0 {
			fmt.Fprintf(&b, " | Pure-Cash Net Debt: **$%.2fB**", bs.PureCashNetDebtB)
		}
		if bs.LiquidityNote != "" {
			fmt.Fprintf(&b, " (%s)", bs.LiquidityNote)
		}
		b.WriteString("\n")
	}

	ca := fp.CapitalAllocation
	fmt.Fprintf(&b, "* **Capital Allocation:** TTM Buybacks **$%.2fB** | Realized Equity Issuance **$%.2fB** (Non-ATM Common $%.2fB + Realized ATM $%.2fB + Preferred $%.2fB) | Net Dilution **$%.2fB** | Debt Issuance **$%.2fB**",
		ca.TTMBuybacksB, ca.TotalRealizedEquityB, ca.NonATMCommonIssuanceB, ca.RealizedATMB, ca.PreferredIssuanceB, ca.NetDilutionB, ca.TTMDebtIssuanceB)
	if ca.InitialATMB > 0 {
		fmt.Fprintf(&b, " | Remaining Unsold ATM Capacity: **$%.2fB** (of $%.2fB)", ca.RemainingATMB, ca.InitialATMB)
	}
	b.WriteString("\n")
	if ca.SpecialDividendPerShare > 0 {
		fmt.Fprintf(&b, "* **Special Dividend Notice:** **$%.2f/share** ($%.2fB total) with T+1 Ex-Date == Record Date **%s**.\n",
			ca.SpecialDividendPerShare, ca.SpecialDividendTotalB, ca.SpecialDividendExDate)
	}
	if ca.CapitalStructureNarrative != "" {
		fmt.Fprintf(&b, "%s\n", ca.CapitalStructureNarrative)
	}
	if len(fp.Commitments.Components) > 0 {
		var parts []string
		for _, c := range fp.Commitments.Components {
			parts = append(parts, fmt.Sprintf("%s $%.2fB", c.Name, c.AmountB))
		}
		fmt.Fprintf(&b, "* **Contractual Commitments:** Headline **$%.2fB** (%s)", fp.Commitments.HeadlineTotalB, strings.Join(parts, " + "))
		if fp.Commitments.OverlapExplanation != "" {
			fmt.Fprintf(&b, " — %s", fp.Commitments.OverlapExplanation)
		}
		b.WriteString("\n")
	}
	if fp.Narrative != "" {
		fmt.Fprintf(&b, "\n%s\n", fp.Narrative)
	}

	// Valuation & Peer Context
	b.WriteString("\n### Valuation & Peer Context\n")
	fmt.Fprintf(&b, "* **CAPM WACC:** **%.2f%%** (5Y Monthly Blume-Adjusted Beta: **%.2f**; 10Y Treasury Yield (WACC): **%.2f%%**)\n",
		vp.WACC.WACCPct, vp.WACC.Beta5YBlume, vp.WACC.Rf10YTreasuryPct)
	if !vp.IsFinancialSector {
		dcf := vp.DCF
		fmt.Fprintf(&b, "* **DCF & Reverse-DCF:** Base DCF **$%.2f**", dcf.BaseValue)
		if dcf.TwoStageCapexBase > 0 {
			fmt.Fprintf(&b, " | Two-Stage Capex-Cycle DCF **$%.2f**", dcf.TwoStageCapexBase)
		}
		if dcf.Fade10YBase > 0 {
			fmt.Fprintf(&b, " | 10-Year Explicit Fade DCF **$%.2f**", dcf.Fade10YBase)
		}
		fmt.Fprintf(&b, " | Reverse-DCF Implied 5Y FCF CAGR: **%.2f%%**", dcf.ReverseDCFCAGR5YPct)
		if dcf.ReverseDCFCAGR10YPct != 0 {
			fmt.Fprintf(&b, " (10Y Fallback: **%.2f%%**)", dcf.ReverseDCFCAGR10YPct)
		}
		b.WriteString("\n")
		fmt.Fprintf(&b, "* **Terminal Growth Sensitivity Matrix:** 0.0%% TG = **$%.2f** | 1.5%% TG = **$%.2f** | 2.5%% TG = **$%.2f**\n",
			dcf.ZeroTGStressAnchor, dcf.TG15Value, dcf.TG25Value)
		if dcf.PostDividendAdjustmentNote != "" {
			fmt.Fprintf(&b, "* **Dividend / Pro-Forma DCF Adjustment:** %s\n", dcf.PostDividendAdjustmentNote)
		}
		if dcf.AssumptionsNote != "" {
			fmt.Fprintf(&b, "* **DCF Assumptions:** %s\n", dcf.AssumptionsNote)
		}
	}

	tm := vp.TargetMultiples
	peStar := ""
	if tm.TrailingPEDistorted {
		peStar = "*"
	}
	roeStar := ""
	if tm.ROEDistorted {
		roeStar = "*"
	}
	b.WriteString("\n| Company | Trailing P/E | Forward P/E | EV/EBITDA | EV/Sales | P/B | Gross Margin | Op Margin | ROE | Group |\n")
	b.WriteString("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
	if vp.IsFinancialSector {
		fmt.Fprintf(&b, "| **%s (Target)** | %.2fx%s | %.2fx | N/A (Bank) | N/A (Bank) | %.2fx | N/A | %.2f%% (Pretax) | %.1f%%%s | Target |\n",
			h.Ticker, tm.TrailingPE, peStar, tm.ForwardPE, tm.PriceToBook, ttm.PretaxMarginPct, tm.ROEPct, roeStar)
	} else {
		evEb := tm.NormEVEBITDA
		if evEb == 0 {
			evEb = tm.EVEBITDA
		}
		fmt.Fprintf(&b, "| **%s (Target)** | %.2fx%s | %.2fx | %.2fx | %.2fx | %.2fx | %.1f%% | %.1f%% | %.1f%%%s | Target |\n",
			h.Ticker, tm.TrailingPE, peStar, tm.ForwardPE, evEb, tm.EVSales, tm.PriceToBook, ttm.GrossMarginPct, ttm.OperatingMarginPct, tm.ROEPct, roeStar)
	}
	for _, p := range vp.Peers {
		pStar := ""
		if p.IsDistorted {
			pStar = "*"
		}
		grp := "Aligned"
		if !p.IsAligned {
			grp = "Excluded Outlier"
		}
		if vp.IsFinancialSector {
			fmt.Fprintf(&b, "| %s | %.2fx%s | %.2fx | N/A | N/A | %.2fx | %.1f%% | %.1f%% | %.1f%%%s | %s |\n",
				p.Ticker, p.TrailingPE, pStar, p.ForwardPE, p.PriceToBook, p.GrossMarginPct, p.OperatingMarginPct, p.ROEPct, pStar, grp)
		} else {
			fmt.Fprintf(&b, "| %s | %.2fx%s | %.2fx | %.2fx | %.2fx | %.2fx | %.1f%% | %.1f%% | %.1f%%%s | %s |\n",
				p.Ticker, p.TrailingPE, pStar, p.ForwardPE, p.EVEBITDA, p.EVSales, p.PriceToBook, p.GrossMarginPct, p.OperatingMarginPct, p.ROEPct, pStar, grp)
		}
	}
	am := vp.AlignedPeerMedians
	if vp.IsFinancialSector {
		fmt.Fprintf(&b, "| **Aligned Peer Median** | %.2fx | %.2fx | N/A | N/A | %.2fx | — | — | %.1f%% | Median |\n\n",
			am.TrailingPE, am.ForwardPE, am.PriceToBook, am.ROEPct)
	} else {
		fmt.Fprintf(&b, "| **Aligned Peer Median** | %.2fx | %.2fx | %.2fx | %.2fx | %.2fx | — | — | %.1f%% | Median |\n\n",
			am.TrailingPE, am.ForwardPE, am.EVEBITDA, am.EVSales, am.PriceToBook, am.ROEPct)
	}
	if tm.DistortionFootnote != "" {
		fmt.Fprintf(&b, "*%s*\n\n", tm.DistortionFootnote)
	}
	if am.ExcludedOutliersNote != "" {
		fmt.Fprintf(&b, "*Excluded Outliers:* %s\n\n", am.ExcludedOutliersNote)
	}
	if vp.Narrative != "" {
		fmt.Fprintf(&b, "%s\n\n", vp.Narrative)
	}
	b.WriteString("---\n\n")

	// Section 3
	b.WriteString("## 3. Competitive Moat Analysis\n\n")
	fmt.Fprintf(&b, "* **Moat Rating:** **%s** | **Moat Trend:** **%s**\n\n", es.MoatRating, es.MoatTrend)
	for _, mp := range sm.MoatPillars {
		fmt.Fprintf(&b, "* **%s:** %s\n", mp.Name, mp.Text)
	}
	if len(sm.Segments) > 0 {
		curr := sm.CurrencyLabel
		if curr == "" {
			curr = "USD"
		}
		fmt.Fprintf(&b, "\n### Latest Quarter Segment Mix (%s, %s Millions)\n", sm.LatestQuarterLabel, curr)
		b.WriteString("| Segment | Revenue | YoY Growth | Operating Income | Op Margin | Backlog / RPO |\n")
		b.WriteString("| :--- | :---: | :---: | :---: | :---: | :--- |\n")
		for _, s := range sm.Segments {
			fmt.Fprintf(&b, "| %s | %.1f | %s | %.1f | %.2f%% | %s |\n",
				s.Name, s.RevenueM, s.YoYGrowthPct, s.OperatingIncomeM, s.OperatingMarginPct, s.BacklogOrRPO)
		}
		fmt.Fprintf(&b, "| Corporate / Unallocated | — | — | %.1f | — | — |\n", sm.UnallocatedOIM)
		fmt.Fprintf(&b, "| **Consolidated Total** | **%.1f** | — | **%.1f** | — | — |\n\n", sm.ConsolidatedRevM, sm.ConsolidatedOIM)
	}
	if sm.GuidanceSummary != "" {
		fmt.Fprintf(&b, "**Management Guidance & Capex ROIC:** %s\n\n", sm.GuidanceSummary)
	}
	b.WriteString("---\n\n")

	// Section 4
	b.WriteString("## 4. Volatility Profile & Navigation Playbook\n\n")
	fmt.Fprintf(&b, "* **Realized & Conditional Volatility:** 20D Annualized Volatility **%.2f%%** | 60D **%.2f%%** | 1Y **%.2f%%** | GARCH(1,1) **%.2f%%** (%s; HMM State: %s)\n",
		vo.Vol20DPct, vo.Vol60DPct, vo.Vol1YPct, vo.GARCHVolPct, vo.VolRegime, vo.HMMState)
	fmt.Fprintf(&b, "* **Drawdown & Tail Risk:** Max Drawdown **%.2f%%** | ATR-14 **$%.2f (%.2f%%)** | 95%% Daily VaR **%.2f%%** | CVaR **%.2f%%**\n",
		vo.MaxDrawdownPct, vo.ATR14, vo.ATR14Pct, vo.VaR95Pct, vo.CVaR95Pct)
	fmt.Fprintf(&b, "* **Risk-Adjusted Ratios & Technicals:** Sharpe **%.2f** | Sortino **%.2f** | Calmar **%.2f** (3M T-Bill Rate (Sharpe): **%.2f%%**) | 1Y Trailing Beta (vs. SPY): **%.2f** | RSI-14 **%.2f** | %s\n",
		vo.Sharpe, vo.Sortino, vo.Calmar, vo.Rf3MTBillPct, vo.Beta1YSPY, vo.RSI14, vo.MACDNote)
	if vo.ShortInterestNote != "" {
		fmt.Fprintf(&b, "* **Short Interest:** %s\n", vo.ShortInterestNote)
	}
	fmt.Fprintf(&b, "* **Options & Implied Volatility Surface:** ~30-DTE ATM IV **%.2f%%** | IV/GARCH **%.2fx** (%s) | OTM Put/Call Skew **%+.2f pp** | ATM Straddle Implied Move **±%.2f%%**\n",
		vo.ATMIVPct, vo.IVToGARCH, vo.IVRegime, vo.OTMPutCallSkewPP, vo.ImpliedMovePct)
	fmt.Fprintf(&b, "* **Options Hedge Strategy:** %s", vo.StrategySummary)
	if c := vo.RecommendedCollar; c != nil {
		fmt.Fprintf(&b, " — **%s $%.2f Put ($%.2f mid / $%.2f ask) / $%.2f Call ($%.2f mid / $%.2f bid)** = **$%.2f mid-to-mid net debit ($%.2f natural)**.",
			c.Expiry, c.PutStrike, c.PutMid, c.PutAsk, c.CallStrike, c.CallMid, c.CallBid, c.MidNetCost, c.NaturalNetCost)
		if c.OCCAdjustmentNote != "" {
			fmt.Fprintf(&b, " *OCC Adjustment Note:* %s", c.OCCAdjustmentNote)
		}
	} else if p := vo.OutrightPut; p != nil {
		fmt.Fprintf(&b, " — **%s $%.2f Outright Protective Put ($%.2f bid / $%.2f mid / $%.2f ask)**.",
			p.Expiry, p.Strike, p.Bid, p.Mid, p.Ask)
	}
	b.WriteString("\n")
	vpGuide := vo.VolumeProfile
	fmt.Fprintf(&b, "* **Volume Profile & Stop Discipline:** VAL **$%.2f** | POC **$%.2f** | VAH **$%.2f** | Support: %s | Resistance: %s | Hard Daily-Close Stop: **$%.2f** (%.2fx ATR-14)\n",
		vpGuide.VAL, vpGuide.POC, vpGuide.VAH, vpGuide.SupportLevels, vpGuide.ResistanceLevels, vpGuide.DailyStopLevel, vpGuide.DailyStopATRMultiple)
	if vo.PlaybookNarrative != "" {
		fmt.Fprintf(&b, "\n%s\n", vo.PlaybookNarrative)
	}
	b.WriteString("\n---\n\n")

	// Section 5
	b.WriteString("## 5. Risk Matrix & Plan of Action\n\n")
	b.WriteString("| Risk Factor | Severity | Early Warning Trigger | Mitigation |\n")
	b.WriteString("| :--- | :---: | :--- | :--- |\n")
	for _, item := range r.RiskMatrix {
		fmt.Fprintf(&b, "| %s | **%s** | %s | %s |\n", item.Risk, item.Severity, item.EarlyWarningTrigger, item.Mitigation)
	}
	b.WriteString("\n---\n\n")

	// Section 6
	b.WriteString("## 6. Actionable Decision Plan & Scenarios\n\n")
	ap := r.ActionPlan
	b.WriteString("| Scenario | 12–18M Target | Implied Return | Valuation Basis | Key Fundamental Drivers |\n")
	b.WriteString("| :--- | :---: | :---: | :--- | :--- |\n")
	fmt.Fprintf(&b, "| **Bull Case** | **%s** | %s | %s | %s |\n", ap.BullScenario.TargetRange, ap.BullScenario.ImpliedReturn, ap.BullScenario.ValuationBasis, ap.BullScenario.Drivers)
	fmt.Fprintf(&b, "| **Base Case** | **%s** | %s | %s | %s |\n", ap.BaseScenario.TargetRange, ap.BaseScenario.ImpliedReturn, ap.BaseScenario.ValuationBasis, ap.BaseScenario.Drivers)
	fmt.Fprintf(&b, "| **Bear Case** | **%s** | %s | %s | %s |\n\n", ap.BearScenario.TargetRange, ap.BearScenario.ImpliedReturn, ap.BearScenario.ValuationBasis, ap.BearScenario.Drivers)
	if ap.PerpetuityStressAnchorNote != "" {
		fmt.Fprintf(&b, "*Theoretical Perpetuity Stress Anchor:* %s\n\n", ap.PerpetuityStressAnchorNote)
	}
	b.WriteString("### Buy / Add Triggers\n")
	for _, t := range ap.BuyTriggers {
		fmt.Fprintf(&b, "* %s\n", t)
	}
	b.WriteString("\n### Trim / Sell / Thesis-Invalidation Triggers\n")
	for _, t := range ap.SellInvalidationTriggers {
		fmt.Fprintf(&b, "* %s\n", t)
	}
	b.WriteString("\n### Upcoming Catalysts\n")
	for _, c := range ap.UpcomingCatalysts {
		fmt.Fprintf(&b, "* %s\n", c)
	}
	b.WriteString("\n---\n*Disclaimer: This institutional equity research report is for informational purposes only and does not constitute personalized investment advice.*\n")
	return b.String()
}

func equityReportJSONSchema() map[string]any {
	num := map[string]any{"type": "number"}
	str := map[string]any{"type": "string"}
	boolSchema := map[string]any{"type": "boolean"}
	strArr := map[string]any{"type": "array", "items": str}

	obj := func(props map[string]any, req []string) map[string]any {
		return map[string]any{
			"type":                 "object",
			"properties":           props,
			"required":             req,
			"additionalProperties": false,
		}
	}

	scenarioSchema := obj(map[string]any{
		"target_range":    str,
		"implied_return":  str,
		"valuation_basis": str,
		"drivers":         str,
	}, []string{"target_range", "implied_return", "valuation_basis", "drivers"})

	return obj(map[string]any{
		"header": obj(map[string]any{
			"ticker":               str,
			"company_name":         str,
			"exchange":             str,
			"sector":               str,
			"report_date_et":       str,
			"current_price":        num,
			"market_cap_usd":       num,
			"enterprise_value_usd": num,
			"currency_note":        str,
		}, []string{"ticker", "company_name", "exchange", "sector", "report_date_et", "current_price", "market_cap_usd", "enterprise_value_usd", "currency_note"}),
		"executive_summary": obj(map[string]any{
			"rating":         map[string]any{"type": "string", "enum": []string{"BUY", "HOLD", "SELL"}},
			"conviction":     map[string]any{"type": "string", "enum": []string{"High", "Medium", "Low"}},
			"horizon":        str,
			"moat_rating":    map[string]any{"type": "string", "enum": []string{"Wide", "Narrow", "None"}},
			"moat_trend":     map[string]any{"type": "string", "enum": []string{"Widening", "Stable", "Eroding"}},
			"thesis_bullets": strArr,
		}, []string{"rating", "conviction", "horizon", "moat_rating", "moat_trend", "thesis_bullets"}),
		"financial_performance": obj(map[string]any{
			"price_returns": obj(map[string]any{
				"return_1w": str, "return_1m": str, "return_3m": str, "return_6m": str, "return_1y": str,
				"sma_50": num, "sma_200": num, "high_52w": num, "low_52w": num,
			}, []string{"return_1w", "return_1m", "return_3m", "return_6m", "return_1y", "sma_50", "sma_200", "high_52w", "low_52w"}),
			"quarterly_currency": str,
			"quarterly_rows": map[string]any{
				"type": "array",
				"items": obj(map[string]any{
					"period": str, "revenue_b": num, "gross_margin_pct": num, "operating_income_b": num,
					"operating_margin_pct": num, "net_income_b": num, "diluted_eps": num, "ocf_b": num,
					"capex_b": num, "fcf_b": num, "repurchases_b": num,
				}, []string{"period", "revenue_b", "gross_margin_pct", "operating_income_b", "operating_margin_pct", "net_income_b", "diluted_eps", "ocf_b", "capex_b", "fcf_b", "repurchases_b"}),
			},
			"ttm_summary": obj(map[string]any{
				"revenue_b": num, "gross_margin_pct": num, "operating_income_b": num, "operating_margin_pct": num,
				"pretax_margin_pct": num, "net_income_b": num, "diluted_eps": num, "ocf_b": num, "capex_b": num,
				"gaap_fcf_b": num, "sbc_b": num, "sbc_adj_fcf_b": num, "gaap_fcf_conversion_pct": num,
				"sbc_adj_fcf_conversion_pct": num, "non_op_swings_note": str,
			}, []string{"revenue_b", "gross_margin_pct", "operating_income_b", "operating_margin_pct", "pretax_margin_pct", "net_income_b", "diluted_eps", "ocf_b", "capex_b", "gaap_fcf_b", "sbc_b", "sbc_adj_fcf_b", "gaap_fcf_conversion_pct", "sbc_adj_fcf_conversion_pct", "non_op_swings_note"}),
			"balance_sheet": obj(map[string]any{
				"cash_and_equiv_b": num, "marketable_securities_b": num, "total_cash_b": num, "total_debt_b": num,
				"lease_adjustment_b": num, "net_cash_b": num, "net_debt_b": num, "pure_cash_net_debt_b": num, "liquidity_note": str,
			}, []string{"cash_and_equiv_b", "marketable_securities_b", "total_cash_b", "total_debt_b", "lease_adjustment_b", "net_cash_b", "net_debt_b", "pure_cash_net_debt_b", "liquidity_note"}),
			"capital_allocation": obj(map[string]any{
				"initial_atm_b": num, "realized_atm_b": num, "remaining_atm_b": num, "cash_flow_common_issuance_b": num,
				"non_atm_common_issuance_b": num, "preferred_issuance_b": num, "total_realized_equity_b": num,
				"ttm_buybacks_b": num, "net_dilution_b": num, "ttm_debt_issuance_b": num,
				"special_dividend_per_share": num, "special_dividend_ex_date": str, "special_dividend_total_b": num,
				"capital_structure_narrative": str,
			}, []string{"initial_atm_b", "realized_atm_b", "remaining_atm_b", "cash_flow_common_issuance_b", "non_atm_common_issuance_b", "preferred_issuance_b", "total_realized_equity_b", "ttm_buybacks_b", "net_dilution_b", "ttm_debt_issuance_b", "special_dividend_per_share", "special_dividend_ex_date", "special_dividend_total_b", "capital_structure_narrative"}),
			"commitments": obj(map[string]any{
				"headline_total_b": num,
				"components": map[string]any{
					"type":  "array",
					"items": obj(map[string]any{"name": str, "amount_b": num}, []string{"name", "amount_b"}),
				},
				"overlap_explanation": str,
			}, []string{"headline_total_b", "components", "overlap_explanation"}),
			"narrative": str,
		}, []string{"price_returns", "quarterly_currency", "quarterly_rows", "ttm_summary", "balance_sheet", "capital_allocation", "commitments", "narrative"}),
		"valuation_and_peers": obj(map[string]any{
			"is_financial_sector": boolSchema,
			"wacc": obj(map[string]any{
				"wacc_pct": num, "beta_5y_blume": num, "rf_10y_treasury_pct": num,
			}, []string{"wacc_pct", "beta_5y_blume", "rf_10y_treasury_pct"}),
			"dcf": obj(map[string]any{
				"base_value": num, "two_stage_capex_base": num, "fade_10y_base": num,
				"reverse_dcf_cagr_5y_pct": num, "reverse_dcf_cagr_10y_pct": num,
				"zero_tg_stress_anchor": num, "tg_15_value": num, "tg_25_value": num,
				"post_dividend_adjustment_note": str, "assumptions_note": str,
			}, []string{"base_value", "two_stage_capex_base", "fade_10y_base", "reverse_dcf_cagr_5y_pct", "reverse_dcf_cagr_10y_pct", "zero_tg_stress_anchor", "tg_15_value", "tg_25_value", "post_dividend_adjustment_note", "assumptions_note"}),
			"target_multiples": obj(map[string]any{
				"trailing_pe": num, "trailing_pe_distorted": boolSchema, "forward_pe": num,
				"ev_ebitda": num, "norm_ev_ebitda": num, "ev_sales": num, "price_to_sales": num,
				"price_to_book": num, "price_to_tbv": num, "roe_pct": num, "roe_distorted": boolSchema,
				"distortion_footnote": str,
			}, []string{"trailing_pe", "trailing_pe_distorted", "forward_pe", "ev_ebitda", "norm_ev_ebitda", "ev_sales", "price_to_sales", "price_to_book", "price_to_tbv", "roe_pct", "roe_distorted", "distortion_footnote"}),
			"peers": map[string]any{
				"type": "array",
				"items": obj(map[string]any{
					"ticker": str, "trailing_pe": num, "forward_pe": num, "ev_ebitda": num,
					"ev_sales": num, "price_to_book": num, "gross_margin_pct": num,
					"operating_margin_pct": num, "roe_pct": num, "is_aligned": boolSchema, "is_distorted": boolSchema,
				}, []string{"ticker", "trailing_pe", "forward_pe", "ev_ebitda", "ev_sales", "price_to_book", "gross_margin_pct", "operating_margin_pct", "roe_pct", "is_aligned", "is_distorted"}),
			},
			"aligned_peer_medians": obj(map[string]any{
				"trailing_pe": num, "forward_pe": num, "ev_ebitda": num, "ev_sales": num,
				"price_to_book": num, "roe_pct": num, "excluded_outliers_note": str,
			}, []string{"trailing_pe", "forward_pe", "ev_ebitda", "ev_sales", "price_to_book", "roe_pct", "excluded_outliers_note"}),
			"narrative": str,
		}, []string{"is_financial_sector", "wacc", "dcf", "target_multiples", "peers", "aligned_peer_medians", "narrative"}),
		"segment_and_moat": obj(map[string]any{
			"latest_quarter_label": str, "currency_label": str, "consolidated_rev_m": num, "consolidated_oi_m": num,
			"segments": map[string]any{
				"type": "array",
				"items": obj(map[string]any{
					"name": str, "revenue_m": num, "yoy_growth_pct": str, "operating_income_m": num,
					"operating_margin_pct": num, "backlog_or_rpo": str,
				}, []string{"name", "revenue_m", "yoy_growth_pct", "operating_income_m", "operating_margin_pct", "backlog_or_rpo"}),
			},
			"unallocated_oi_m": num,
			"moat_pillars": map[string]any{
				"type":  "array",
				"items": obj(map[string]any{"name": str, "text": str}, []string{"name", "text"}),
			},
			"guidance_summary": str,
		}, []string{"latest_quarter_label", "currency_label", "consolidated_rev_m", "consolidated_oi_m", "segments", "unallocated_oi_m", "moat_pillars", "guidance_summary"}),
		"volatility_and_options": obj(map[string]any{
			"vol_20d_pct": num, "vol_60d_pct": num, "vol_1y_pct": num, "garch_vol_pct": num,
			"vol_regime": str, "hmm_state": str, "max_drawdown_pct": num,
			"atr_14": num, "atr_14_pct": num, "var_95_pct": num, "cvar_95_pct": num,
			"sharpe": num, "sortino": num, "calmar": num, "rf_3m_tbill_pct": num,
			"beta_1y_spy": num, "rsi_14": num, "macd_note": str, "short_interest_note": str,
			"atm_iv_pct": num, "iv_to_garch": num, "iv_regime": str,
			"otm_put_call_skew_pp": num, "implied_move_pct": num, "strategy_summary": str,
			"recommended_collar": map[string]any{
				"type":                 []string{"object", "null"},
				"additionalProperties": false,
				"properties": map[string]any{
					"expiry": str, "put_strike": num, "put_bid": num, "put_mid": num, "put_ask": num,
					"call_strike": num, "call_bid": num, "call_mid": num, "call_ask": num,
					"mid_net_cost": num, "natural_net_cost": num, "occ_adjustment_note": str,
				},
				"required": []string{"expiry", "put_strike", "put_bid", "put_mid", "put_ask", "call_strike", "call_bid", "call_mid", "call_ask", "mid_net_cost", "natural_net_cost", "occ_adjustment_note"},
			},
			"outright_put": map[string]any{
				"type":                 []string{"object", "null"},
				"additionalProperties": false,
				"properties":           map[string]any{"expiry": str, "strike": num, "bid": num, "mid": num, "ask": num},
				"required":             []string{"expiry", "strike", "bid", "mid", "ask"},
			},
			"volume_profile": obj(map[string]any{
				"val": num, "poc": num, "vah": num, "support_levels": str, "resistance_levels": str,
				"daily_stop_level": num, "daily_stop_atr_multiple": num,
			}, []string{"val", "poc", "vah", "support_levels", "resistance_levels", "daily_stop_level", "daily_stop_atr_multiple"}),
			"playbook_narrative": str,
		}, []string{
			"vol_20d_pct", "vol_60d_pct", "vol_1y_pct", "garch_vol_pct", "vol_regime", "hmm_state",
			"max_drawdown_pct", "atr_14", "atr_14_pct", "var_95_pct", "cvar_95_pct", "sharpe", "sortino",
			"calmar", "rf_3m_tbill_pct", "beta_1y_spy", "rsi_14", "macd_note", "short_interest_note",
			"atm_iv_pct", "iv_to_garch", "iv_regime", "otm_put_call_skew_pp", "implied_move_pct",
			"strategy_summary", "recommended_collar", "outright_put", "volume_profile", "playbook_narrative",
		}),
		"risk_matrix": map[string]any{
			"type": "array",
			"items": obj(map[string]any{
				"risk": str, "severity": str, "early_warning_trigger": str, "mitigation": str,
			}, []string{"risk", "severity", "early_warning_trigger", "mitigation"}),
		},
		"action_plan": obj(map[string]any{
			"bull_scenario":                 scenarioSchema,
			"base_scenario":                 scenarioSchema,
			"bear_scenario":                 scenarioSchema,
			"perpetuity_stress_anchor_note": str,
			"buy_triggers":                  strArr,
			"sell_invalidation_triggers":    strArr,
			"upcoming_catalysts":            strArr,
		}, []string{"bull_scenario", "base_scenario", "bear_scenario", "perpetuity_stress_anchor_note", "buy_triggers", "sell_invalidation_triggers", "upcoming_catalysts"}),
	}, []string{
		"header", "executive_summary", "financial_performance", "valuation_and_peers",
		"segment_and_moat", "volatility_and_options", "risk_matrix", "action_plan",
	})
}
