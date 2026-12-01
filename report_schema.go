package main

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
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
	PreferredEquityB      float64 `json:"preferred_equity_b"`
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
	GrossMarginPct       float64 `json:"gross_margin_pct"`
	OperatingMarginPct   float64 `json:"operating_margin_pct"`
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
	GARCHVolPct        float64            `json:"garch_vol_pct"`
	GARCHModelType     string             `json:"garch_model_type,omitempty"`
	VolRegime          string             `json:"vol_regime"`
	HMMState           string             `json:"hmm_state"`
	MaxDrawdownPct     float64            `json:"max_drawdown_pct"`
	ATR14              float64            `json:"atr_14"`
	ATR14Pct           float64            `json:"atr_14_pct"`
	VaR95Pct           float64            `json:"var_95_pct"`
	CVaR95Pct          float64            `json:"cvar_95_pct"`
	VaR95_5DPct        float64            `json:"var_95_5d_pct,omitempty"`
	CVaR95_5DPct       float64            `json:"cvar_95_5d_pct,omitempty"`
	TailRiskMethod     string             `json:"tail_risk_method,omitempty"`
	FHSDiagnosticsNote string             `json:"fhs_diagnostics_note,omitempty"`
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
	GEXProfile        *GEXProfileSummary `json:"gex_profile"`
	ConfluenceZones   []ConfluenceZone   `json:"confluence_zones"`
	VolumeProfile     VolumeProfileGuide `json:"volume_profile"`
	PlaybookNarrative string             `json:"playbook_narrative"`
}

type GEXProfileSummary struct {
	TotalNetGEXM     float64 `json:"total_net_gex_m"`
	GammaRegime      string  `json:"gamma_regime"`
	GammaFlip        float64 `json:"gamma_flip"`
	CallWall         float64 `json:"call_wall"`
	PutWall          float64 `json:"put_wall"`
	ExpiriesNote     string  `json:"expiries_note"`
	RegimeConfluence string  `json:"regime_confluence"`
}

type ConfluenceZone struct {
	LevelType      string  `json:"level_type"`
	Price          float64 `json:"price"`
	VolumeFeature  string  `json:"volume_feature"`
	GEXFeature     string  `json:"gex_feature"`
	Interpretation string  `json:"interpretation"`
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
	"positive_gamma",
	"negative_gamma",
	"Phase 1",
	"Phase 2",
	"Evidence Ledger",
	"context deadline exceeded",
	"Net Cash of -$",
	"garch_t_fhs",
	"historical_simulation_fallback",
	"gjr_garch_111",
	"garch_11",
	"ewma_vt_fallback",
	"ewma_fhs_fallback",
}

var (
	reProseMarketCapTrillion = regexp.MustCompile(`(?i)\$([0-9]+(?:\.[0-9]+)?)\s*(?:trillion|t\b)`)
	reDoubleNegCollar        = regexp.MustCompile(`(?i)(?:-\$|\$-)[0-9]+(?:\.[0-9]+)?\s*(?:[a-z-]+\s+){0,2}net\s+(?:credit|debit)`)
	reHMMProbPct             = regexp.MustCompile(`([0-9]+(?:\.[0-9]+)?)%`)
	reTargetPriceNum         = regexp.MustCompile(`\$([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)`)
	reScenarioPE1            = regexp.MustCompile(`(?i)([0-9]+(?:\.[0-9]+)?)x(?:\s*[-–—]\s*([0-9]+(?:\.[0-9]+)?)x)?\s*(?:forward|fwd)\s*p/?e`)
	reScenarioPE2            = regexp.MustCompile(`(?i)(?:forward|fwd)\s*p/?e\s*(?:of\s*)?([0-9]+(?:\.[0-9]+)?)x(?:\s*[-–—]\s*([0-9]+(?:\.[0-9]+)?)x)?`)
	reExplicitBasisEPS1      = regexp.MustCompile(`(?i)eps\s*(?:of|base|@|=|:)?\s*\$([0-9]+(?:\.[0-9]+)?)`)
	reExplicitBasisEPS2      = regexp.MustCompile(`(?i)\$([0-9]+(?:\.[0-9]+)?)\s*(?:fy[0-9]{2,4}e?\s*)?(?:forward\s*|fwd\s*)?eps`)
)

// ValidateAndNormalizeReport deterministically populates computed fields and enforces
// institutional arithmetic, options, DCF, ATM, and hygiene invariants.
func ValidateAndNormalizeReport(r *EquityReport, ledger EvidenceLedger) []string {
	if r == nil {
		return []string{"report is nil"}
	}

	// Deterministic injections and auto-computations.
	r.Header.ReportDateET = marketDateString(time.Now())
	if ledger.MarketCap > 0 {
		if r.Header.MarketCapUSD <= 0 || math.Abs(r.Header.MarketCapUSD-ledger.MarketCap)/ledger.MarketCap > 0.05 {
			r.Header.MarketCapUSD = ledger.MarketCap
		}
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
		if c.PutAsk <= 0 || c.CallBid <= 0 {
			c.NaturalNetCost = 0
		} else {
			c.NaturalNetCost = math.Round((c.PutAsk-c.CallBid)*100) / 100
		}
	}
	// Strip CapEx guidance/budgets misclassified as Contractual Commitments.
	for _, comp := range r.FinancialPerformance.Commitments.Components {
		low := strings.ToLower(comp.Name)
		if strings.Contains(low, "capex") || strings.Contains(low, "capital expenditure") ||
			strings.Contains(low, "implied q4") || strings.Contains(low, "guidance") {
			r.FinancialPerformance.Commitments = CommitmentsBreakdown{}
			break
		}
	}
	bs := &r.FinancialPerformance.BalanceSheet
	if bs.NetCashB > 0 {
		bs.NetDebtB = -bs.NetCashB
	} else if bs.NetDebtB > 0 {
		bs.NetCashB = -bs.NetDebtB
	}
	for i := range r.FinancialPerformance.QuarterlyRows {
		q := &r.FinancialPerformance.QuarterlyRows[i]
		if q.RevenueB > 0 && q.OperatingIncomeB != 0 && q.OperatingMarginPct == 0 {
			q.OperatingMarginPct = math.Round((q.OperatingIncomeB/q.RevenueB)*10000) / 100
		}
		if q.OCFB != 0 && q.CapexB != 0 && q.FCFB == 0 {
			q.FCFB = math.Round((q.OCFB-q.CapexB)*100) / 100
		}
	}
	if ledger.HMMRegime != "" && ledger.HMMRegimeProbPct != nil {
		vo := &r.VolatilityAndOptions
		needNormalize := strings.TrimSpace(vo.HMMState) == "" || !strings.Contains(vo.HMMState, "%")
		if !needNormalize {
			if m := reHMMProbPct.FindStringSubmatch(vo.HMMState); len(m) == 2 {
				if parsed, err := strconv.ParseFloat(m[1], 64); err == nil {
					if math.Abs(parsed-*ledger.HMMRegimeProbPct) > 1.0 {
						needNormalize = true
					}
				} else {
					needNormalize = true
				}
			} else {
				needNormalize = true
			}
		}
		if needNormalize {
			vo.HMMState = fmt.Sprintf("%s (%.2f%% probability)", titleCaseASCII(ledger.HMMRegime), *ledger.HMMRegimeProbPct)
		}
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

	// 1b. Cross-check Header MarketCapUSD against prose Trillion/T mentions in ExecutiveSummary.
	if r.Header.MarketCapUSD >= 5e11 {
		prose := strings.Join(r.ExecutiveSummary.ThesisBullets, "\n")
		for _, m := range reProseMarketCapTrillion.FindAllStringSubmatch(prose, -1) {
			if valT, err := strconv.ParseFloat(m[1], 64); err == nil && valT > 0 {
				proseUSD := valT * 1e12
				if math.Abs(proseUSD-r.Header.MarketCapUSD)/r.Header.MarketCapUSD > 0.015 {
					errs = append(errs, fmt.Sprintf("executive_summary prose market cap ($%.2fT) diverges >1.5%% from header.market_cap_usd ($%.2fT)", valT, r.Header.MarketCapUSD/1e12))
				}
			}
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

	// 2b. QuarterlyRows completeness check (reject sparse 4Q tables).
	if len(r.FinancialPerformance.QuarterlyRows) >= 2 {
		zeroRevCount, zeroGMCount, zeroNICount, zeroEPSCount := 0, 0, 0, 0
		for _, q := range r.FinancialPerformance.QuarterlyRows {
			if q.RevenueB == 0 {
				zeroRevCount++
			}
			if q.GrossMarginPct == 0 {
				zeroGMCount++
			}
			if q.NetIncomeB == 0 {
				zeroNICount++
			}
			if q.DilutedEPS == 0 {
				zeroEPSCount++
			}
		}
		if zeroRevCount >= 1 {
			errs = append(errs, fmt.Sprintf("quarterly_rows has %d rows with revenue_b=0; populate all 4 quarters from 4q_table", zeroRevCount))
		}
		if !r.ValuationAndPeers.IsFinancialSector && zeroGMCount >= 2 {
			errs = append(errs, fmt.Sprintf("quarterly_rows has %d rows with gross_margin_pct=0; populate all 4 quarters from 4q_table", zeroGMCount))
		}
		if zeroNICount >= 2 {
			errs = append(errs, fmt.Sprintf("quarterly_rows has %d rows with net_income_b=0; populate all 4 quarters from 4q_table", zeroNICount))
		}
		if zeroEPSCount >= 2 {
			errs = append(errs, fmt.Sprintf("quarterly_rows has %d rows with diluted_eps=0; populate all 4 quarters from 4q_table", zeroEPSCount))
		}
	}

	// 2c. Non-financial EV reconciliation check (MktCap + NetDebt + Preferred within 1.5% of EV).
	if !r.ValuationAndPeers.IsFinancialSector && r.Header.EnterpriseValueUSD > 0 && r.Header.MarketCapUSD > 0 &&
		(bs.TotalDebtB != 0 || bs.TotalCashB != 0) {
		reconciledEV := r.Header.MarketCapUSD + bs.NetDebtB*1e9 + bs.PreferredEquityB*1e9
		if reconciledEV > 0 && math.Abs(r.Header.EnterpriseValueUSD-reconciledEV)/reconciledEV > 0.015 {
			errs = append(errs, fmt.Sprintf("header.enterprise_value_usd ($%.2fT) diverges >1.5%% from market_cap + net_debt + preferred ($%.2fT)",
				r.Header.EnterpriseValueUSD/1e12, reconciledEV/1e12))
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
		if c.PutAsk > 0 && c.CallBid > 0 && c.NaturalNetCost < c.MidNetCost-0.01 {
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
		r.FinancialPerformance.TTMSummary.NonOpSwingsNote,
		r.FinancialPerformance.BalanceSheet.LiquidityNote,
		r.FinancialPerformance.Narrative,
		r.FinancialPerformance.CapitalAllocation.CapitalStructureNarrative,
		r.ValuationAndPeers.DCF.AssumptionsNote,
		r.ValuationAndPeers.Narrative,
		r.SegmentAndMoat.GuidanceSummary,
		r.VolatilityAndOptions.StrategySummary,
		r.VolatilityAndOptions.FHSDiagnosticsNote,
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
	if reDoubleNegCollar.MatchString(allText) {
		errs = append(errs, "double-negative or inverted-sign collar credit/debit wording detected (use +$X.XX net credit or $X.XX net debit)")
	}
	if vo := r.VolatilityAndOptions; ledger.HMMRegimeProbPct == nil {
		for _, volPct := range []float64{vo.Vol20DPct, vo.Vol60DPct, vo.Vol1YPct, vo.GARCHVolPct} {
			if volPct > 0 && volPct < 95 && strings.Contains(vo.HMMState, fmt.Sprintf("%.2f%%", volPct)) {
				errs = append(errs, fmt.Sprintf("hmm_state (%q) repeats volatility %.2f%% instead of actual HMM probability", vo.HMMState, volPct))
				break
			}
		}
	}

	// 7b. Scenario Forward P/E target math consistency.
	errs = append(errs, validateScenarioTargetMath(r)...)

	// 7c. Bullet-to-prose redundancy check (Section 2 and Section 4).
	errs = append(errs, validateBulletProseRedundancy(r)...)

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

func formatPlainGammaRegime(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "positive_gamma", "positive gamma":
		return "Positive Gamma (Volatility-Dampening)"
	case "negative_gamma", "negative gamma":
		return "Negative Gamma (Trend-Amplifying)"
	case "neutral", "neutral gamma":
		return "Neutral Gamma"
	default:
		if strings.TrimSpace(raw) == "" {
			return "Neutral Gamma"
		}
		return strings.ReplaceAll(raw, "_", " ")
	}
}

func formatGarchModelLabel(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "gjr_garch_111":
		return "GJR-GARCH(1,1,1)"
	case "garch_11":
		return "GARCH(1,1)"
	case "ewma_vt_fallback":
		return "EWMA-VT"
	default:
		return "GARCH(1,1)"
	}
}

func formatTailRiskMethod(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "garch_t_fhs", "fhs":
		return "GARCH-t FHS"
	case "ewma_fhs_fallback":
		return "EWMA-VT FHS"
	case "historical_simulation_fallback", "historical_simulation", "hs":
		return "Historical Simulation"
	case "student_t":
		return "Student-t GARCH"
	default:
		return strings.TrimSpace(raw)
	}
}

func formatCollarCost(cost float64, basis string) string {
	if cost > 0.005 {
		return fmt.Sprintf("$%.2f %s net debit", cost, basis)
	}
	if cost < -0.005 {
		return fmt.Sprintf("+$%.2f %s net credit", -cost, basis)
	}
	return fmt.Sprintf("$0.00 %s zero-cost", basis)
}

func formatSignedM(v float64) string {
	if v < 0 {
		return fmt.Sprintf("-$%.2fM", -v)
	}
	if v > 0 {
		return fmt.Sprintf("+$%.2fM", v)
	}
	return "$0.00M"
}

func fmtOptNum(v float64, suffix string) string {
	if v == 0 {
		return "—"
	}
	return fmt.Sprintf("%.2f%s", v, suffix)
}

func fmtOptPct1(v float64) string {
	if v == 0 {
		return "—"
	}
	return fmt.Sprintf("%.1f%%", v)
}

func fmtSignedB(v float64) string {
	if v < 0 {
		return fmt.Sprintf("-$%.2fB", -v)
	}
	return fmt.Sprintf("$%.2fB", v)
}

func fmtTrillionOrBillion(usd float64) string {
	if math.Abs(usd) >= 1e12 {
		return fmt.Sprintf("$%.2fT", usd/1e12)
	}
	return formatUSDCompact(usd)
}

func fmtCommaM(v float64) string {
	neg := v < 0
	if neg {
		v = -v
	}
	rounded := int64(math.Round(v))
	s := fmt.Sprintf("%d", rounded)
	var out []byte
	for i, ch := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			out = append(out, ',')
		}
		out = append(out, byte(ch))
	}
	if neg {
		return "-$" + string(out) + "M"
	}
	return "$" + string(out) + "M"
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
	fmt.Fprintf(&b, "* **Current Price:** **$%.2f** | **Market Capitalization:** **%s**", h.CurrentPrice, fmtTrillionOrBillion(h.MarketCapUSD))
	if !vp.IsFinancialSector && h.EnterpriseValueUSD > 0 {
		fmt.Fprintf(&b, " | **Enterprise Value:** **%s**", fmtTrillionOrBillion(h.EnterpriseValueUSD))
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
		type qCol struct {
			header   string
			nonZero  int
			isBuybk  bool
			valFn    func(QuarterlyFinancialRow) string
		}
		cols := []qCol{
			{header: "Revenue", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.RevenueB, "") }},
			{header: "Gross Margin", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.GrossMarginPct, "%") }},
			{header: "Operating Income", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.OperatingIncomeB, "") }},
			{header: "Op Margin", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.OperatingMarginPct, "%") }},
			{header: "Net Income", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.NetIncomeB, "") }},
			{header: "Diluted EPS", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.DilutedEPS, "") }},
			{header: "OCF", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.OCFB, "") }},
			{header: "Capex", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.CapexB, "") }},
			{header: "FCF", valFn: func(q QuarterlyFinancialRow) string { return fmtOptNum(q.FCFB, "") }},
			{header: "Buybacks", isBuybk: true, valFn: func(q QuarterlyFinancialRow) string { return fmt.Sprintf("%.2f", q.RepurchasesB) }},
		}
		cfActive := false
		for _, q := range fp.QuarterlyRows {
			vals := []float64{q.RevenueB, q.GrossMarginPct, q.OperatingIncomeB, q.OperatingMarginPct, q.NetIncomeB, q.DilutedEPS, q.OCFB, q.CapexB, q.FCFB, q.RepurchasesB}
			for i, v := range vals {
				if v != 0 {
					cols[i].nonZero++
				}
			}
			if q.OCFB != 0 || q.CapexB != 0 || q.FCFB != 0 {
				cfActive = true
			}
		}
		var activeCols []qCol
		nRows := len(fp.QuarterlyRows)
		for _, c := range cols {
			if c.isBuybk {
				if c.nonZero > 0 || cfActive {
					activeCols = append(activeCols, c)
				}
				continue
			}
			if c.nonZero > 0 && c.nonZero*2 >= nRows {
				activeCols = append(activeCols, c)
			}
		}
		if len(activeCols) > 0 {
			fmt.Fprintf(&b, "### Quarterly Financial Trajectory (%s Billions)\n", curr)
			b.WriteString("| Period")
			for _, c := range activeCols {
				fmt.Fprintf(&b, " | %s", c.header)
			}
			b.WriteString(" |\n| :---")
			for range activeCols {
				b.WriteString(" | :---:")
			}
			b.WriteString(" |\n")
			for _, q := range fp.QuarterlyRows {
				fmt.Fprintf(&b, "| %s", q.Period)
				for _, c := range activeCols {
					fmt.Fprintf(&b, " | %s", c.valFn(q))
				}
				b.WriteString(" |\n")
			}
			b.WriteString("\n")
		}
	}

	ttm := fp.TTMSummary
	fmt.Fprintf(&b, "* **TTM GAAP Summary:** Revenue **%s** | Gross Margin **%s** | Operating Margin **%s** | Net Income **%s** | Diluted EPS **$%.2f**\n",
		fmtSignedB(ttm.RevenueB), fmtOptNum(ttm.GrossMarginPct, "%"), fmtOptNum(ttm.OperatingMarginPct, "%"), fmtSignedB(ttm.NetIncomeB), ttm.DilutedEPS)
	fmt.Fprintf(&b, "* **Cash Flow & SBC Reconciliation:** OCF **%s** | Capex **%s** | GAAP FCF **%s** (**%.1f%%** GAAP Net Income conversion) | SBC **%s** | SBC-Adjusted FCF **%s** (**%.1f%%** conversion)\n",
		fmtSignedB(ttm.OCFB), fmtSignedB(ttm.CapexB), fmtSignedB(ttm.GAAPFCFB), ttm.GAAPFCFConversionPct, fmtSignedB(ttm.SBCB), fmtSignedB(ttm.SBCAdjFCFB), ttm.SBCAdjFCFConversionPct)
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
		if bs.LiquidityNote != "" && !strings.Contains(bs.LiquidityNote, "Net Cash") && !strings.Contains(bs.LiquidityNote, "Pure Cash") && !strings.Contains(bs.LiquidityNote, "Pure-Cash") {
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
		fmt.Fprintf(&b, "| **%s (Target)** | %s%s | %s | N/A (Bank) | N/A (Bank) | %s | N/A | %.2f%% (Pretax) | %s%s | Target |\n",
			h.Ticker, fmtOptNum(tm.TrailingPE, "x"), peStar, fmtOptNum(tm.ForwardPE, "x"), fmtOptNum(tm.PriceToBook, "x"), ttm.PretaxMarginPct, fmtOptPct1(tm.ROEPct), roeStar)
	} else {
		evEb := tm.NormEVEBITDA
		if evEb == 0 {
			evEb = tm.EVEBITDA
		}
		fmt.Fprintf(&b, "| **%s (Target)** | %s%s | %s | %s | %s | %s | %s | %s | %s%s | Target |\n",
			h.Ticker, fmtOptNum(tm.TrailingPE, "x"), peStar, fmtOptNum(tm.ForwardPE, "x"), fmtOptNum(evEb, "x"), fmtOptNum(tm.EVSales, "x"), fmtOptNum(tm.PriceToBook, "x"), fmtOptPct1(ttm.GrossMarginPct), fmtOptPct1(ttm.OperatingMarginPct), fmtOptPct1(tm.ROEPct), roeStar)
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
			fmt.Fprintf(&b, "| %s | %s%s | %s | N/A | N/A | %s | %s | %s | %s%s | %s |\n",
				p.Ticker, fmtOptNum(p.TrailingPE, "x"), pStar, fmtOptNum(p.ForwardPE, "x"), fmtOptNum(p.PriceToBook, "x"), fmtOptPct1(p.GrossMarginPct), fmtOptPct1(p.OperatingMarginPct), fmtOptPct1(p.ROEPct), pStar, grp)
		} else {
			fmt.Fprintf(&b, "| %s | %s%s | %s | %s | %s | %s | %s | %s | %s%s | %s |\n",
				p.Ticker, fmtOptNum(p.TrailingPE, "x"), pStar, fmtOptNum(p.ForwardPE, "x"), fmtOptNum(p.EVEBITDA, "x"), fmtOptNum(p.EVSales, "x"), fmtOptNum(p.PriceToBook, "x"), fmtOptPct1(p.GrossMarginPct), fmtOptPct1(p.OperatingMarginPct), fmtOptPct1(p.ROEPct), pStar, grp)
		}
	}
	am := vp.AlignedPeerMedians
	if vp.IsFinancialSector {
		fmt.Fprintf(&b, "| **Aligned Peer Median** | %s | %s | N/A | N/A | %s | %s | %s | %s | Median |\n\n",
			fmtOptNum(am.TrailingPE, "x"), fmtOptNum(am.ForwardPE, "x"), fmtOptNum(am.PriceToBook, "x"), fmtOptPct1(am.GrossMarginPct), fmtOptPct1(am.OperatingMarginPct), fmtOptPct1(am.ROEPct))
	} else {
		fmt.Fprintf(&b, "| **Aligned Peer Median** | %s | %s | %s | %s | %s | %s | %s | %s | Median |\n\n",
			fmtOptNum(am.TrailingPE, "x"), fmtOptNum(am.ForwardPE, "x"), fmtOptNum(am.EVEBITDA, "x"), fmtOptNum(am.EVSales, "x"), fmtOptNum(am.PriceToBook, "x"), fmtOptPct1(am.GrossMarginPct), fmtOptPct1(am.OperatingMarginPct), fmtOptPct1(am.ROEPct))
	}
	if tm.DistortionFootnote != "" {
		fn := strings.TrimSpace(tm.DistortionFootnote)
		if strings.HasPrefix(fn, "*") {
			fn = `\` + fn
		}
		fmt.Fprintf(&b, "*%s*\n\n", fn)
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
			fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s |\n",
				s.Name, fmtCommaM(s.RevenueM), s.YoYGrowthPct, fmtCommaM(s.OperatingIncomeM), fmtOptNum(s.OperatingMarginPct, "%"), s.BacklogOrRPO)
		}
		fmt.Fprintf(&b, "| Corporate / Unallocated | — | — | %s | — | — |\n", fmtCommaM(sm.UnallocatedOIM))
		fmt.Fprintf(&b, "| **Consolidated Total** | **%s** | — | **%s** | — | — |\n\n", fmtCommaM(sm.ConsolidatedRevM), fmtCommaM(sm.ConsolidatedOIM))
	}
	if sm.GuidanceSummary != "" {
		fmt.Fprintf(&b, "**Management Guidance & Capex ROIC:** %s\n\n", sm.GuidanceSummary)
	}
	b.WriteString("---\n\n")

	// Section 4
	b.WriteString("## 4. Volatility Profile & Navigation Playbook\n\n")
	fmt.Fprintf(&b, "* **Realized & Conditional Volatility:** 20D Annualized Volatility **%s** | 60D **%s** | 1Y **%s** | %s **%s** (%s; HMM State: %s)\n",
		fmtOptNum(vo.Vol20DPct, "%"), fmtOptNum(vo.Vol60DPct, "%"), fmtOptNum(vo.Vol1YPct, "%"), formatGarchModelLabel(vo.GARCHModelType), fmtOptNum(vo.GARCHVolPct, "%"), vo.VolRegime, vo.HMMState)
	tailTag := ""
	if label := formatTailRiskMethod(vo.TailRiskMethod); label != "" {
		tailTag = fmt.Sprintf(" (%s)", label)
	}
	fiveDayTail := ""
	if vo.VaR95_5DPct != 0 || vo.CVaR95_5DPct != 0 {
		fiveDayTail = fmt.Sprintf(" | 5D 95%% VaR **%.2f%%** | 5D CVaR **%.2f%%**", vo.VaR95_5DPct, vo.CVaR95_5DPct)
	}
	diagNote := ""
	if note := strings.TrimSpace(vo.FHSDiagnosticsNote); note != "" {
		diagNote = fmt.Sprintf(" — %s", note)
	}
	fmt.Fprintf(&b, "* **Drawdown & Tail Risk:** Max Drawdown **%.2f%%** | ATR-14 **$%.2f (%.2f%%)** | 95%% Daily VaR **%.2f%%** | CVaR **%.2f%%**%s%s%s\n",
		vo.MaxDrawdownPct, vo.ATR14, vo.ATR14Pct, vo.VaR95Pct, vo.CVaR95Pct, fiveDayTail, tailTag, diagNote)
	fmt.Fprintf(&b, "* **Risk-Adjusted Ratios & Technicals:** Sharpe **%.2f** | Sortino **%.2f** | Calmar **%.2f** (3M T-Bill Rate (Sharpe): **%.2f%%**) | 1Y Trailing Beta (vs. SPY): **%.2f** | RSI-14 **%.2f** | %s\n",
		vo.Sharpe, vo.Sortino, vo.Calmar, vo.Rf3MTBillPct, vo.Beta1YSPY, vo.RSI14, vo.MACDNote)
	if vo.ShortInterestNote != "" {
		fmt.Fprintf(&b, "* **Short Interest:** %s\n", vo.ShortInterestNote)
	}
	fmt.Fprintf(&b, "* **Options & Implied Volatility Surface:** ~30-DTE ATM IV **%.2f%%** | IV/GARCH **%.2fx** (%s) | OTM Put/Call Skew **%+.2f pp** | ATM Straddle Implied Move **±%.2f%%**\n",
		vo.ATMIVPct, vo.IVToGARCH, vo.IVRegime, vo.OTMPutCallSkewPP, vo.ImpliedMovePct)
	fmt.Fprintf(&b, "* **Options Hedge Strategy:** %s", vo.StrategySummary)
	if c := vo.RecommendedCollar; c != nil {
		midStr := formatCollarCost(c.MidNetCost, "mid-to-mid")
		if c.PutAsk <= 0 || c.CallBid <= 0 {
			fmt.Fprintf(&b, " — **%s $%.2f Put ($%.2f mid) / $%.2f Call ($%.2f mid)** = **%s**.",
				c.Expiry, c.PutStrike, c.PutMid, c.CallStrike, c.CallMid, midStr)
		} else {
			natStr := formatCollarCost(c.NaturalNetCost, "natural")
			fmt.Fprintf(&b, " — **%s $%.2f Put ($%.2f mid / $%.2f ask) / $%.2f Call ($%.2f mid / $%.2f bid)** = **%s (%s)**.",
				c.Expiry, c.PutStrike, c.PutMid, c.PutAsk, c.CallStrike, c.CallMid, c.CallBid, midStr, natStr)
		}
		if c.OCCAdjustmentNote != "" {
			fmt.Fprintf(&b, " *OCC Adjustment Note:* %s", c.OCCAdjustmentNote)
		}
	} else if p := vo.OutrightPut; p != nil {
		if p.Bid <= 0 || p.Ask <= 0 {
			fmt.Fprintf(&b, " — **%s $%.2f Outright Protective Put ($%.2f mid)**.", p.Expiry, p.Strike, p.Mid)
		} else {
			fmt.Fprintf(&b, " — **%s $%.2f Outright Protective Put ($%.2f bid / $%.2f mid / $%.2f ask)**.",
				p.Expiry, p.Strike, p.Bid, p.Mid, p.Ask)
		}
	}
	b.WriteString("\n")
	vpGuide := vo.VolumeProfile
	fmt.Fprintf(&b, "* **Volume Profile & Stop Discipline:** VAL **$%.2f** | POC **$%.2f** | VAH **$%.2f** | Support: %s | Resistance: %s | Hard Daily-Close Stop: **$%.2f** (%.2fx ATR-14)\n",
		vpGuide.VAL, vpGuide.POC, vpGuide.VAH, vpGuide.SupportLevels, vpGuide.ResistanceLevels, vpGuide.DailyStopLevel, vpGuide.DailyStopATRMultiple)
	if g := vo.GEXProfile; g != nil && (g.GammaRegime != "" || g.CallWall > 0 || g.PutWall > 0) {
		regimeLabel := formatPlainGammaRegime(g.GammaRegime)
		flipStr := "None in ±15% range"
		if g.GammaFlip > 0 {
			flipStr = fmt.Sprintf("$%.2f", g.GammaFlip)
		}
		b.WriteString("\n### Dealer GEX & Volume Profile Confluence\n")
		fmt.Fprintf(&b, "* **Dealer Gamma Exposure:** Net GEX **%s / 1%% move** | Regime: **%s** | Gamma Flip: **%s** | Call Wall: **$%.2f** | Put Wall: **$%.2f**",
			formatSignedM(g.TotalNetGEXM), regimeLabel, flipStr, g.CallWall, g.PutWall)
		if g.ExpiriesNote != "" {
			fmt.Fprintf(&b, " (%s)", g.ExpiriesNote)
		}
		b.WriteString("\n")
		if g.RegimeConfluence != "" {
			fmt.Fprintf(&b, "* **GEX × Volume Regime Confluence:** %s\n", g.RegimeConfluence)
		}
		if len(vo.ConfluenceZones) > 0 {
			b.WriteString("\n| Level Type | Price | Volume Profile Feature | GEX Feature | Institutional Interpretation |\n")
			b.WriteString("| :--- | :---: | :--- | :--- | :--- |\n")
			for _, cz := range vo.ConfluenceZones {
				fmt.Fprintf(&b, "| %s | $%.2f | %s | %s | %s |\n",
					cz.LevelType, cz.Price, cz.VolumeFeature, cz.GEXFeature, cz.Interpretation)
			}
		}
		b.WriteString("*Standard OI-based Dealer GEX estimate assuming long call / short put dealer positioning across front expiries.*\n")
	}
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
		note := strings.TrimSpace(ap.PerpetuityStressAnchorNote)
		for {
			trimmed := note
			for _, prefix := range []string{"Theoretical Perpetuity Stress Anchor", "(Quarantined)", "Quarantined:", "Quarantined", ":", "-"} {
				if len(trimmed) >= len(prefix) && strings.EqualFold(trimmed[:len(prefix)], prefix) {
					trimmed = strings.TrimSpace(trimmed[len(prefix):])
				}
			}
			if trimmed == note {
				break
			}
			note = trimmed
		}
		fmt.Fprintf(&b, "*Theoretical Perpetuity Stress Anchor (Quarantined):* %s\n\n", note)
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

func titleCaseASCII(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	return strings.ToUpper(s[:1]) + strings.ToLower(s[1:])
}

func parseTargetPriceRange(s string) (float64, float64, bool) {
	matches := reTargetPriceNum.FindAllStringSubmatch(s, 2)
	if len(matches) == 0 {
		return 0, 0, false
	}
	parseNum := func(raw string) (float64, bool) {
		v, err := strconv.ParseFloat(strings.ReplaceAll(raw, ",", ""), 64)
		return v, err == nil && v > 0
	}
	lo, ok := parseNum(matches[0][1])
	if !ok {
		return 0, 0, false
	}
	hi := lo
	if len(matches) >= 2 {
		if v2, ok2 := parseNum(matches[1][1]); ok2 {
			hi = v2
		}
	}
	if lo > hi {
		lo, hi = hi, lo
	}
	return lo, hi, true
}

func validateScenarioTargetMath(r *EquityReport) []string {
	var errs []string
	impliedEPS := 0.0
	if r.Header.CurrentPrice > 0 && r.ValuationAndPeers.TargetMultiples.ForwardPE > 0 {
		impliedEPS = r.Header.CurrentPrice / r.ValuationAndPeers.TargetMultiples.ForwardPE
	}
	scenarios := []struct {
		name string
		sc   ScenarioCase
	}{
		{"Bull Case", r.ActionPlan.BullScenario},
		{"Base Case", r.ActionPlan.BaseScenario},
		{"Bear Case", r.ActionPlan.BearScenario},
	}
	for _, item := range scenarios {
		targetLo, targetHi, ok := parseTargetPriceRange(item.sc.TargetRange)
		if !ok {
			continue
		}
		m := reScenarioPE1.FindStringSubmatch(item.sc.ValuationBasis)
		if len(m) == 0 {
			m = reScenarioPE2.FindStringSubmatch(item.sc.ValuationBasis)
		}
		if len(m) == 0 {
			continue
		}
		multLo, err1 := strconv.ParseFloat(m[1], 64)
		if err1 != nil || multLo <= 0 {
			continue
		}
		hasRange := m[2] != ""
		multHi := multLo
		if hasRange {
			if mh, err2 := strconv.ParseFloat(m[2], 64); err2 == nil && mh > 0 {
				multHi = mh
			}
		}
		if multLo > multHi {
			multLo, multHi = multHi, multLo
		}

		epsBase := impliedEPS
		epsSource := "spot / forward_pe"
		if em := reExplicitBasisEPS1.FindStringSubmatch(item.sc.ValuationBasis); len(em) == 2 {
			if ev, err := strconv.ParseFloat(em[1], 64); err == nil && ev > 0 {
				epsBase = ev
				epsSource = "explicit valuation_basis EPS"
			}
		} else if em := reExplicitBasisEPS2.FindStringSubmatch(item.sc.ValuationBasis); len(em) == 2 {
			if ev, err := strconv.ParseFloat(em[1], 64); err == nil && ev > 0 {
				epsBase = ev
				epsSource = "explicit valuation_basis EPS"
			}
		}
		if epsBase <= 0 {
			continue
		}

		if hasRange {
			impLo := multLo * epsBase
			impHi := multHi * epsBase
			if math.Abs(targetLo-impLo)/impLo > 0.03 || math.Abs(targetHi-impHi)/impHi > 0.03 {
				errs = append(errs, fmt.Sprintf(
					"%s target_range (%s) drifts >3%% from %.1fx-%.1fx * $%.2f EPS (%s = $%.0f-$%.0f); fix target_range or state explicit forward EPS in valuation_basis",
					item.name, item.sc.TargetRange, multLo, multHi, epsBase, epsSource, impLo, impHi))
			}
		} else {
			imp := multLo * epsBase
			if imp < targetLo*0.97 || imp > targetHi*1.03 {
				errs = append(errs, fmt.Sprintf(
					"%s target_range (%s) drifts >3%% from %.1fx * $%.2f EPS (%s = $%.0f); fix target_range or state explicit forward EPS in valuation_basis",
					item.name, item.sc.TargetRange, multLo, epsBase, epsSource, imp))
			}
		}
	}
	return errs
}

func countDistinctTokensInText(text string, tokens []string) int {
	if strings.TrimSpace(text) == "" {
		return 0
	}
	seen := make(map[string]struct{}, len(tokens))
	count := 0
	for _, tok := range tokens {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		if _, dup := seen[tok]; dup {
			continue
		}
		seen[tok] = struct{}{}
		if strings.Contains(text, tok) {
			count++
		}
	}
	return count
}

func validateBulletProseRedundancy(r *EquityReport) []string {
	var errs []string
	fp := r.FinancialPerformance
	if strings.TrimSpace(fp.Narrative) != "" {
		pr := fp.PriceReturns
		ttm := fp.TTMSummary
		bs := fp.BalanceSheet
		ca := fp.CapitalAllocation
		var sec2Tokens []string
		addPct := func(v float64) {
			if v != 0 {
				sec2Tokens = append(sec2Tokens, fmt.Sprintf("%.2f%%", v))
			}
		}
		addDollar := func(v float64) {
			if v != 0 {
				sec2Tokens = append(sec2Tokens, fmt.Sprintf("$%.2f", v))
			}
		}
		addB := func(v float64) {
			if v != 0 {
				sec2Tokens = append(sec2Tokens, fmt.Sprintf("$%.2fB", math.Abs(v)))
			}
		}
		for _, ret := range []string{pr.Return1M, pr.Return3M, pr.Return6M, pr.Return1Y} {
			if strings.TrimSpace(ret) != "" {
				sec2Tokens = append(sec2Tokens, ret)
			}
		}
		addDollar(pr.SMA50)
		addDollar(pr.SMA200)
		addDollar(pr.High52W)
		addDollar(pr.Low52W)
		addB(ttm.RevenueB)
		addPct(ttm.GrossMarginPct)
		addPct(ttm.OperatingMarginPct)
		addB(ttm.OCFB)
		addB(ttm.CapexB)
		addB(ttm.GAAPFCFB)
		addB(ttm.SBCB)
		addB(ttm.SBCAdjFCFB)
		addB(bs.NetCashB)
		addB(bs.PureCashNetDebtB)
		addB(ca.TotalRealizedEquityB)
		addB(ca.TTMDebtIssuanceB)
		if hits := countDistinctTokensInText(fp.Narrative, sec2Tokens); hits >= 6 {
			errs = append(errs, fmt.Sprintf("financial_performance.narrative repeats %d raw numbers already shown in Section 2 bullets; use prose for causal synthesis, not metric recitation", hits))
		}
	}

	vo := r.VolatilityAndOptions
	if strings.TrimSpace(vo.PlaybookNarrative) != "" {
		pr := fp.PriceReturns
		vpGuide := vo.VolumeProfile
		var sec4Tokens []string
		addPct := func(v float64) {
			if v != 0 {
				sec4Tokens = append(sec4Tokens, fmt.Sprintf("%.2f%%", v))
			}
		}
		addDollar := func(v float64) {
			if v != 0 {
				sec4Tokens = append(sec4Tokens, fmt.Sprintf("$%.2f", v))
			}
		}
		addRatio := func(v float64) {
			if v != 0 {
				sec4Tokens = append(sec4Tokens, fmt.Sprintf("%.2f", v))
			}
		}
		addPct(vo.Vol20DPct)
		addPct(vo.Vol60DPct)
		addPct(vo.Vol1YPct)
		addPct(vo.GARCHVolPct)
		addPct(vo.MaxDrawdownPct)
		addPct(vo.VaR95Pct)
		addPct(vo.CVaR95Pct)
		addPct(vo.VaR95_5DPct)
		addPct(vo.CVaR95_5DPct)
		addRatio(vo.Sharpe)
		addRatio(vo.Sortino)
		addRatio(vo.Calmar)
		addPct(vo.Rf3MTBillPct)
		addRatio(vo.Beta1YSPY)
		addRatio(vo.RSI14)
		addPct(vo.ATMIVPct)
		addPct(vo.ImpliedMovePct)
		addDollar(pr.SMA50)
		addDollar(pr.SMA200)
		addDollar(vpGuide.VAL)
		addDollar(vpGuide.POC)
		addDollar(vpGuide.VAH)
		if hits := countDistinctTokensInText(vo.PlaybookNarrative, sec4Tokens); hits >= 5 {
			errs = append(errs, fmt.Sprintf("volatility_and_options.playbook_narrative repeats %d raw numbers already shown in Section 4 bullets; keep prose focused on synthesis and execution logic", hits))
		}
	}
	return errs
}

func equityReportJSONSchema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"header":                 map[string]any{"type": "object"},
			"executive_summary":      map[string]any{"type": "object"},
			"financial_performance":  map[string]any{"type": "object"},
			"valuation_and_peers":    map[string]any{"type": "object"},
			"segment_and_moat":       map[string]any{"type": "object"},
			"volatility_and_options": map[string]any{"type": "object"},
			"risk_matrix":            map[string]any{"type": "array", "items": map[string]any{"type": "object"}},
			"action_plan":            map[string]any{"type": "object"},
		},
		"required": []string{
			"header", "executive_summary", "financial_performance", "valuation_and_peers",
			"segment_and_moat", "volatility_and_options", "risk_matrix", "action_plan",
		},
	}
}
