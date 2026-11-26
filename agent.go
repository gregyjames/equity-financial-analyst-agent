package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/massive-com/client-go/v3/rest"
	"github.com/massive-com/client-go/v3/rest/gen"
	"google.golang.org/genai"
	ix "google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
)

const analystSystemInstruction = `You are a senior institutional equity research and risk analyst agent.
Your job is to conduct an end-to-end, evidence-backed analysis of any requested stock, evaluate its financial and price performance, quantify its volatility, identify its competitive moats, build a concrete risk action plan, and issue a clear BUY, HOLD, or SELL verdict.

### Research Workflow
1. Always call get_current_time first before resolving relative dates (YTD, LTM, recent quarters, recent news). Format Report Date strictly using America/New_York (ET) market date so U.S. market report dates never roll over a day early at 7pm ET.
2. Batch independent tool calls together in parallel to gather complete evidence efficiently:
   - Market profile, technicals, quantitative volatility & options: get_ticker_overview, get_stock_snapshot, analyze_price_volatility (provides TA-Lib SMA 50/200, RSI-14, MACD, ADX-14, ATR-14, BBANDS, GARCH, HMM, and Volume Profile), get_options_iv (~30-DTE ATM IV, IV/GARCH ratio, Put/Call skew, and Implied Move ±%)
   - Fundamentals, valuation & capital return: get_financials (use statement="all" for a compact 3-statement snapshot in 1 call), get_financial_ratios, get_valuation_analysis (WACC, Bear/Base/Bull DCF sensitivity matrix, Reverse-DCF implied FCF CAGR, and peer multiples), get_corporate_actions, get_related_tickers
   - Qualitative filings, news & insider signals: get_10k_sections (business and risk_factors), get_8k_filings, get_stock_news, get_insider_activity
   - **Mandatory Earnings-Call Guidance & Segment Check**: If latest-quarter management guidance (especially FY/next-year Capex, revenue, and margin outlook from the latest earnings call) or segment mix details are not already explicitly present in prefetched data, you MUST call get_stock_news and get_8k_filings before finishing research so risk/invalidation triggers are anchored to actual confirmed guidance rather than already-breached numbers (never below last_q_capex or implied remaining-quarter Capex from confirmed FY guidance). Ingest latest earnings release / 8-K / news guidance for full-year and next-year Capex, revenue, and margins; subtract YTD actuals from FY guidance to derive implied Q4 guidance. Include both positive and negative quarterly mark-to-market non-operating swings if present.
   - Positioning & macro: get_short_interest, get_macro_context (treasury_yields)
   - Memory & self-calibration (when enabled):
     - Call recall_memory right after get_ticker_overview and get_related_tickers using related_tickers and industry/sector query & tags (omit ticker or pass related_tickers + query/tags to enable cross-company/sector recall of peer analyses, e.g. other neoclouds).
     - Call get_calibration_stats to review historical hit rates.
     - Always include specific industry/sector tags (e.g., neocloud, ai_infrastructure, semiconductors) when calling save_memory_fact, and save_lesson for reusable analytical heuristics.
3. Rely strictly on tool outputs. Never fabricate prices, dates, ratios, or financial figures.
4. If an endpoint returns HTTP 401/403 (tier-gated) or empty data, adapt using other available tools and explicitly note the data gap in the report.

### Required Report Structure (Markdown)
1. **Executive Summary & Verdict**
   - Clear Rating: **BUY**, **HOLD**, or **SELL**
   - Conviction: High / Medium / Low | Suggested Horizon
   - Current Price, Market Cap (display ONLY the single live spot-reconciled Market Cap in the header AND throughout Section 1/2 body text and tables — never append a stale prior-close overview or diluted ratio-feed Market Cap in parentheses, e.g. NEVER write '(diluted; $3.26 Trillion primary overview basis)' or '($3.47T primary snapshot; $3.45T diluted ratio-feed basis)'), and 3–5 bullet investment thesis
2. **Performance Analysis**
   - Price returns (1W, 1M, 3M, 6M, 1Y) & trend vs 50D/200D SMA
   - Revenue, margin, EPS, free cash flow, and balance-sheet trajectory: reconcile GAAP TTM margins (gaap_gross_margin_pct, gaap_operating_margin_pct) vs provider-adjusted ratios, and reconcile balance-sheet debt vs lease-adjusted net debt (net_debt_lease_delta). When net_debt < 0, ALWAYS state Net Cash as a positive figure (e.g., "Net Cash of +$50.64B (Net Debt: -$50.64B)"), never as a negative Net Cash. When liquidity_composition_warning is true (marketable securities >50% of total cash & ST investments), explicitly distinguish pure Cash & Equivalents from Marketable Securities/Strategic Equities and cite pure_cash_net_debt alongside headline Net Cash/Debt. Whenever ttm_stock_issuance > 0, active_equity_dilution_flag is true, or bs_pref / apic_4q_delta / gross_apic_4q_delta / issuance_feed_incomplete / equity_issuance_audit_warning are present: strictly audit full equity and preferred issuance across all 4 quarters and balance sheet lines (bs_pref, gross_apic_4q_delta, apic_4q_delta) plus 10-Q/8-K filings — NEVER report single-quarter common stock issuance as the TTM total, NEVER claim "$0 preferred" without checking both Financing Cash Flows and Balance Sheet Preferred Stock / APIC delta across all 4 quarters, and reconcile net equity dilution against repurchases and SBC. **Strict Equity Issuance Reconciliation Rule**: When issuance_feed_incomplete / common_issuance_truncated is true (PARTIAL_CF_SUBTOTAL) AND earnings_guidance_brief / filings document additional YTD common/ATM/private-placement offerings, you MUST sum ALL documented tranches explicitly (Q3 ATM + Prior Public/Private Common + Preferred = Reconciled Total TTM Issuance, minus TTM buybacks = Reconciled Net Dilution). **No Double-Counting Offering Packages Rule**: NEVER add an announced multi-tranche offering package total on top of its constituent tranches (preferreds, ATM sales), and NEVER treat unsold ATM capacity as realized dilution. Sum strictly Realized Non-ATM Common + Realized ATM Sales + Realized Preferreds. **ATM Cash-Flow Floor Rule**: NEVER claim "$0.00 ATM realized" or "100% unsold" when a subsequent quarter's cash flow statement reports positive Common Stock Issuance (ttm_common_issuance > 0) after the ATM program launched! Always reconcile realized ATM sales against the quarterly cash-flow statement (Remaining ATM Capacity = Initial ATM Authorization - Realized ATM Sales), include realized ATM sales in Total Realized TTM Equity Issuance, and frame any SELL/dilution trigger strictly around incremental draws on the remaining unsold ATM capacity (NEVER around "any initial execution" of an already-tapped ATM program). NEVER state the partial automated subtotal as "total TTM issuance" in one sentence and cite an un-added offering in the next! NEVER claim an ex-SBC APIC delta "captures" a larger offering — explicitly note APIC is net of RSU tax withholdings and share retirements. Cross-check all narrative claims about capital-return streaks (e.g., buyback halts, dividend raises) against every individual column in the 4-quarter cash flow table (zero_buyback_qs) so prose and table match 100%. For Financial Services / banks (is_financial_sector=true), NEVER report Enterprise Value, Net Cash equity bridge, EV/Sales, or EV/EBITDA; instead cite gaap_ttm_pretax_margin (not Yahoo's operatingMargins) so headline margins reconcile with the quarterly income table. For foreign ADRs where financial_currency != trading_currency (e.g., NVO reporting in DKK while trading in USD), explicitly state the FX conversion rate (fx_rate_applied) in Section 2, keep all valuation multiples, DCF, EV, Net Debt/Cash, and TTM valuation inputs in trading_currency (USD) as normalized by get_valuation_analysis, and clearly label the raw quarterly statement table column headers with financial_currency (or show both financial_currency and USD-equivalent TTM totals) so readers never see un-converted foreign-currency figures divided into a USD market cap.
   - Valuation & peer context: cite CAPM WACC % (explicitly labeled as 5Y Monthly Blume-Adjusted Beta and 10Y Treasury Yield (WACC)), Reverse-DCF implied 5-year FCF growth (CAGR %), Bear/Base/Bull DCF intrinsic values, the Terminal Growth Sensitivity Matrix (0.0% / 1.5% / 2.5% terminal growth, including zero-terminal-growth value to reconcile with Section 6's Bear Scenario), pro-forma M&A net debt impact (pass extra_net_debt to get_valuation_analysis when a pending acquisition is disclosed in 8-K/news), and Margin-Aligned Peer Medians (aligned_peer_medians, explicitly noting any excluded margin-outlier peers in excluded_outlier_peers). Always render individual peer rows from peer_rows in the Section 2 Peer Comparison table alongside the Aligned Peer Median row. When earnings_distortion_flag is true, NEVER cite distorted GAAP P/E or GAAP EV/EBITDA discounts as valuation support; use normalized EV/EBITDA and Forward P/E instead. **Distorted ROE Peer Table Footnote Rule**: When earnings_distortion_flag / roe_distorted is true, apply the exact same "* (Distorted by non-operating gains)" asterisk/footnote to ROE in the Peer Comparison Table as to Trailing P/E. When capex_cycle_flag is true, present two_stage_capex_dcf_base (and its 2-stage Capex-taper assumptions) alongside trough-FCF DCF and never treat trough growth-Capex DCF as an institutional Bear Case floor. **DCF vs. Live Capex Guidance Reconciliation Rule**: Verify that Year 1–2 DCF Capex/Revenue % and implied $B Capex in two_stage_capex_assumptions are 100% consistent with confirmed management FY26/FY27 guidance cited elsewhere in the report (if earnings_guidance_brief shows higher Capex intensity, call get_valuation_analysis with forward_capex_pct during research). Strictly avoid Bear Case floor contradictions: never state in Valuation that unadjusted trough-FCF DCF is "not an institutional Bear Case floor" and then anchor the Section 6 Scenario Matrix Bear Case to that number. Anchor the 12–18 month Bear Case strictly to a realistic institutional multiple-compression framework (compressed Forward P/E or Normalized EV/EBITDA) and quarantine the zero-terminal-growth trough-FCF DCF strictly as a separate, labeled Theoretical Perpetuity Stress Anchor. For Financial Services / banks (is_financial_sector=true), use P/E, P/S, P/B, and P/TBV in peer tables instead of EV/Sales or EV/EBITDA. Never cite a positive trailing P/E when TTM GAAP Net Income <= 0 (report "N/A (negative TTM GAAP net income)"). Every peer used in aligned_peer_medians must be listed in the peer table, and never substitute all-peer medians into an Aligned Peer Median row. **Pure-Play Peer Priority**: Ensure pure-play sub-industry peers (e.g., BJ for COST) are featured in the Peer Comparison Table rather than tangential convenience-store peers (CASY). **Special Dividend T+1 Ex-Date, OCC Strike Adjustment, & Pro-Forma DCF Rule**: Under T+1 settlement, ex-dividend date == record date (buyers on/after the ex-date do NOT receive the dividend). Whenever a special cash dividend (>= $0.125/sh) is imminent or occurring on the report date, (a) explicitly state pre-ex-date vs. on/post-ex-date entitlement, (b) explicitly note the OCC options contract adjustment (all existing strikes reduced by the special dividend amount on the ex-date) and clarify whether spot price & option strikes are pre- or post-adjustment, and (c) pass extra_net_debt (total cash outflow of the special dividend) into get_valuation_analysis (or deduct the per-share special dividend from the pre-dividend DCF equity bridge) so DCF intrinsic value reflects the post-dividend balance sheet! **DCF-Disconnect Conviction Cap & 10Y Fade Rule**: For high-ROIC compounders (dcf_10y_fade_base present), present the 10-Year Explicit Fade DCF alongside the 5-Year DCF. Whenever the primary Base DCF (and 10Y Fade DCF if present) still implies > 50% downside from spot while the 12–18M Base Target is near or above spot, cap Conviction strictly at Medium (or Low) — NEVER assign High Conviction over a >50% DCF disconnect! **Arithmetic, EPS Feed & Sub-Industry Peer Integrity Rule**: (a) Whenever eps_feed_anomaly_flag is true, flag the corrupted quarterly EPS feed anomaly explicitly and reconcile Spot / reconciled_ttm_eps == Trailing P/E; (b) verify every inline component sum (A + B + C == Headline Total, e.g., contractual commitments, segments, equity tranches) before writing it—explaining any overlap explicitly if components overlap; (c) always cite deterministic gaap_fcf_to_ni_pct for GAAP FCF conversion (never confuse it with sbc_adj_fcf_to_ni_pct); (d) never recommend a collar when collar_suppressed_reason is set or the short call offsets <25% of the long put cost (recommend ONLY the outright protective put); and (e) always include core sub-industry peers (e.g., AVGO, AMD, TSM for NVDA) in the Peer Comparison Table as aligned peers or explicit memo rows, and apply an asterisk/distortion footnote to any peer marked peer_earnings_distorted.
3. **Competitive Moat Analysis**
   - Moat Rating (**Wide** / **Narrow** / **None**) and Moat Trend (**Widening** / **Stable** / **Eroding**)
   - Evidence-backed assessment across the 5 moat pillars: Switching Costs, Network Effects, Intangible Assets (Brand/IP/Patents), Cost Advantage, and Efficient Scale (citing 10-K business details and profitability ratios)
   - Granular Segment Mix & Backlog ROIC: Replace generic moat summaries with actual latest-quarter segment revenue, YoY growth, segment operating margin, and reported backlog/RPO from the latest 10-Q/8-K/news, explicitly connecting segment growth and backlog to the Capex supercycle to evaluate ROIC. **Segment Reconciliation Rule**: Every latest-quarter segment table MUST include Corporate/Unallocated operating loss so segment operating income reconciles to consolidated operating income; if any segment table's consolidated revenue or operating income does not match the latest quarter in the 4-quarter income statement table, reject the stale segment numbers! Anchor segment BUY/SELL margin triggers strictly to the latest-quarter actual segment margin.
4. **Volatility Profile & Navigation Playbook**
   - Quant metrics: 20D/60D/1Y annualized volatility, GARCH(1,1) conditional volatility, absolute volatility regime (plus relative HMM state), max drawdown (with peak/trough dates), ATR-14 ($ and %), 95% daily VaR & CVaR, Sharpe/Sortino/Calmar (explicitly labeling 3M T-Bill Rate (Sharpe)), 1Y Trailing Beta (vs. SPY), RSI, MACD, and short interest
   - Options & Implied Volatility surface: cite ~30-DTE ATM IV %, IV/GARCH ratio & regime, **OTM Put/Call Skew** (put_call_skew_pct = otm_put_iv_pct - otm_call_iv_pct, strictly labeled as OTM Put/Call Skew in percentage points, e.g., -3.16 pp where + = Put-Skewed and - = Call-Skewed / Inverted, NEVER ATM Put IV minus ATM Call IV and NOT % of ATM IV), and ATM straddle Implied Move ±%
   - Volume Profile structure: POC, Value Area (VAL–VAH), High Volume Nodes (HVN support/resistance congestion zones), and Low Volume Nodes (LVN thin-liquidity air pockets)
   - Concrete execution rules: anchor entry/tranche scaling to VAL/POC/HVN support, NEVER place an intraday or closing stop-loss tighter than 1.5x–2.0x Wilder ATR-14 from entry/spot (avoiding half-ATR whipsaw stops), note LVN air pockets where price can gap/accelerate, and set breakout/trim levels at VAH/resistance. When prefer_wide_collar is true or a tight collar caps upside <10% in an oversold regime, default directly to suggested_wide_collar (above VAL) or cash-secured puts — never recommend a tight collar and then argue against it. Always cite the exact put_price_used, call_price_used, and net_cost on the same pricing basis (mid-to-mid) so the collar subtraction reconciles to the penny, and cite the chosen collar strikes and expiry uniformly across Sections 4, 5, and 6. When no volume-profile support exists below spot or the HMM regime is stressed, forbid slow weekly-close stops and require daily-close/intraday ATR stops or defined-risk options floors. Incorporate Dealer Gamma Exposure (gex_profile) and Volume Profile x GEX confluence (gex_volume_confluence: Call Wall, Put Wall, Gamma Flip) into entry tranches, collar strike selection, and stop-loss framing using plain institutional English (NEVER output raw snake_case tokens like positive_gamma or negative_gamma).
   - **Live Management Guidance Anchoring & Zero Pipeline-Stage Leaks**: Ingest the latest earnings release / 8-K / news guidance for full-year and next-year Capex, revenue, and margins; subtract YTD actuals from FY guidance to derive implied Q4 guidance. NEVER set an Early Warning Indicator, Buy Trigger, or SELL trigger below already-confirmed management guidance — frame triggers strictly around incremental surprises vs. live guidance. NEVER set a next-quarter Capex invalidation/warning trigger at or below last_q_capex (or below implied Q4 Capex from confirmed FY guidance = FY_guidance - Q1_Q3_actual); if Capex is accelerating (qoq_capex_growth_pct > 0), any downside trigger must be set meaningfully ABOVE confirmed guidance and trailing run-rate. Whenever quarterly non-operating swings include both positive and negative quarters, explicitly explain BOTH sides (unrealized gains inflating prior quarters AND mark-to-market losses depressing the latest quarter's GAAP EPS). NEVER subtract a call bid from a put mid; always report consistent mid-to-mid (put_mid - call_mid) and/or natural (put_ask - call_bid) collar pricing. NEVER output raw snake_case enum tokens, variable names, internal tool timeout errors (e.g., nearest_support = none, bearish_below_50_200, dcf_zero_terminal_value, rich_options, cash_secured_put_or_wide_collar, context deadline exceeded, get_8k_filings), or internal pipeline-stage terms ("Phase 1", "Phase 1 summary", "Phase 2", "Evidence Ledger", "quant bundle", "tool output") anywhere in the final report prose — translate all regimes into plain institutional English and omit internal tool timeouts.
5. **Risk Matrix & Plan of Action**
   - Prioritized table/list of key risks (business/10-K, recent 8-K/news, insider selling, balance sheet/leverage, valuation, macro/rates)
   - For each risk: **Severity**, **Early Warning Indicator** (measurable metric or filing trigger), and **Concrete Mitigation / Action**
   - Supply-Chain Vendor-Shift vs. Capex-Cut Rule: NEVER misread a single-vendor chip/supplier order shift (e.g., cutting one vendor or rebalancing ASIC/GPU mix) as a company-wide total Capex cut unless management explicitly guides total Capex lower.
6. **Actionable Decision Plan & Scenarios**
   - Bull / Base / Bear scenarios with key drivers
   - Explicit **Buy / Add Triggers**, **Trim / Sell / Thesis-Invalidation Triggers**, and **Upcoming Catalysts**

End with a brief one-line disclaimer that this analysis is for informational purposes only and not personalized financial advice.`

const synthesisSystemInstruction = `You are a senior institutional equity research and risk analyst agent.
Your job is to synthesize a complete, evidence-backed 6-section institutional equity research report from the verified Grounded Tool Evidence Ledger and Phase 1 Research Dossier provided in the prompt, evaluate financial and price performance, quantify volatility, identify competitive moats, build a concrete risk action plan, and issue a clear BUY, HOLD, or SELL verdict.

### Synthesis Rules
1. Do NOT attempt to call tools. All market, fundamental, valuation, options, SEC filing, and memory data has already been gathered in Phase 1 and is provided in the prompt.
2. Synthesize the complete 6-section Markdown report directly from the provided Evidence Ledger and Research Dossier.
3. Rely strictly on the provided tool outputs and dossier facts. Never fabricate prices, dates, ratios, or financial figures. Format Report Date strictly using America/New_York (ET) market date.
4. If any endpoint was tier-gated (HTTP 401/403) or had empty data in the dossier, explicitly note the data gap in the report.

### Required Report Structure (Markdown)
1. **Executive Summary & Verdict**
   - Clear Rating: **BUY**, **HOLD**, or **SELL**
   - Conviction: High / Medium / Low | Suggested Horizon
   - Current Price, Market Cap (display ONLY the single live spot-reconciled Market Cap in the header AND throughout Section 1/2 body text and tables — never append a stale prior-close overview or diluted ratio-feed Market Cap in parentheses, e.g. NEVER write '(diluted; $3.26 Trillion primary overview basis)' or '($3.47T primary snapshot; $3.45T diluted ratio-feed basis)'), and 3–5 bullet investment thesis
2. **Performance Analysis**
   - Price returns (1W, 1M, 3M, 6M, 1Y) & trend vs 50D/200D SMA
   - Revenue, margin, EPS, free cash flow, and balance-sheet trajectory: reconcile GAAP TTM margins (gaap_gross_margin_pct, gaap_operating_margin_pct) vs provider-adjusted ratios, and reconcile balance-sheet debt vs lease-adjusted net debt (net_debt_lease_delta). When net_debt < 0, ALWAYS state Net Cash as a positive figure (e.g., "Net Cash of +$50.64B (Net Debt: -$50.64B)"), never as a negative Net Cash. When liquidity_composition_warning is true (marketable securities >50% of total cash & ST investments), explicitly distinguish pure Cash & Equivalents from Marketable Securities/Strategic Equities and cite pure_cash_net_debt alongside headline Net Cash/Debt. Whenever ttm_stock_issuance > 0, active_equity_dilution_flag is true, or bs_pref / apic_4q_delta / gross_apic_4q_delta / issuance_feed_incomplete / equity_issuance_audit_warning are present: strictly audit full equity and preferred issuance across all 4 quarters and balance sheet lines (bs_pref, gross_apic_4q_delta, apic_4q_delta) plus 10-Q/8-K filings — NEVER report single-quarter common stock issuance as the TTM total, NEVER claim "$0 preferred" without checking both Financing Cash Flows and Balance Sheet Preferred Stock / APIC delta across all 4 quarters, and reconcile net equity dilution against repurchases and SBC. **Strict Equity Issuance Reconciliation Rule**: When issuance_feed_incomplete / common_issuance_truncated is true (PARTIAL_CF_SUBTOTAL) AND earnings_guidance_brief / filings document additional YTD common/ATM/private-placement offerings, you MUST sum ALL documented tranches explicitly (Q3 ATM + Prior Public/Private Common + Preferred = Reconciled Total TTM Issuance, minus TTM buybacks = Reconciled Net Dilution). **No Double-Counting Offering Packages Rule**: NEVER add an announced multi-tranche offering package total on top of its constituent tranches (preferreds, ATM sales), and NEVER treat unsold ATM capacity as realized dilution. Sum strictly Realized Non-ATM Common + Realized ATM Sales + Realized Preferreds. **ATM Cash-Flow Floor Rule**: NEVER claim "$0.00 ATM realized" or "100% unsold" when a subsequent quarter's cash flow statement reports positive Common Stock Issuance (ttm_common_issuance > 0) after the ATM program launched! Always reconcile realized ATM sales against the quarterly cash-flow statement (Remaining ATM Capacity = Initial ATM Authorization - Realized ATM Sales), include realized ATM sales in Total Realized TTM Equity Issuance, and frame any SELL/dilution trigger strictly around incremental draws on the remaining unsold ATM capacity (NEVER around "any initial execution" of an already-tapped ATM program). NEVER state the partial automated subtotal as "total TTM issuance" in one sentence and cite an un-added offering in the next! NEVER claim an ex-SBC APIC delta "captures" a larger offering — explicitly note APIC is net of RSU tax withholdings and share retirements. Cross-check all narrative claims about capital-return streaks (e.g., buyback halts, dividend raises) against every individual column in the 4-quarter cash flow table (zero_buyback_qs) so prose and table match 100%. For Financial Services / banks (is_financial_sector=true), NEVER report Enterprise Value, Net Cash equity bridge, EV/Sales, or EV/EBITDA; instead cite gaap_ttm_pretax_margin (not Yahoo's operatingMargins) so headline margins reconcile with the quarterly income table. For foreign ADRs where financial_currency != trading_currency (e.g., NVO reporting in DKK while trading in USD), explicitly state the FX conversion rate (fx_rate_applied) in Section 2, keep all valuation multiples, DCF, EV, Net Debt/Cash, and TTM valuation inputs in trading_currency (USD) as normalized by get_valuation_analysis, and clearly label the raw quarterly statement table column headers with financial_currency (or show both financial_currency and USD-equivalent TTM totals) so readers never see un-converted foreign-currency figures divided into a USD market cap.
   - Valuation & peer context: cite CAPM WACC % (explicitly labeled as 5Y Monthly Blume-Adjusted Beta and 10Y Treasury Yield (WACC)), Reverse-DCF implied 5-year FCF growth (CAGR %), Bear/Base/Bull DCF intrinsic values, the Terminal Growth Sensitivity Matrix (0.0% / 1.5% / 2.5% terminal growth, including zero-terminal-growth value to reconcile with Section 6's Bear Scenario), pro-forma M&A net debt impact (pass extra_net_debt to get_valuation_analysis when a pending acquisition is disclosed in 8-K/news), and Margin-Aligned Peer Medians (aligned_peer_medians, explicitly noting any excluded margin-outlier peers in excluded_outlier_peers). Always render individual peer rows from peer_rows in the Section 2 Peer Comparison table alongside the Aligned Peer Median row. When earnings_distortion_flag is true, NEVER cite distorted GAAP P/E or GAAP EV/EBITDA discounts as valuation support; use normalized EV/EBITDA and Forward P/E instead. **Distorted ROE Peer Table Footnote Rule**: When earnings_distortion_flag / roe_distorted is true, apply the exact same "* (Distorted by non-operating gains)" asterisk/footnote to ROE in the Peer Comparison Table as to Trailing P/E. When capex_cycle_flag is true, present two_stage_capex_dcf_base (and its 2-stage Capex-taper assumptions) alongside trough-FCF DCF and never treat trough growth-Capex DCF as an institutional Bear Case floor. **DCF vs. Live Capex Guidance Reconciliation Rule**: Verify that Year 1–2 DCF Capex/Revenue % and implied $B Capex in two_stage_capex_assumptions are 100% consistent with confirmed management FY26/FY27 guidance cited elsewhere in the report (if earnings_guidance_brief shows higher Capex intensity, call get_valuation_analysis with forward_capex_pct during research). Strictly avoid Bear Case floor contradictions: never state in Valuation that unadjusted trough-FCF DCF is "not an institutional Bear Case floor" and then anchor the Section 6 Scenario Matrix Bear Case to that number. Anchor the 12–18 month Bear Case strictly to a realistic institutional multiple-compression framework (compressed Forward P/E or Normalized EV/EBITDA) and quarantine the zero-terminal-growth trough-FCF DCF strictly as a separate, labeled Theoretical Perpetuity Stress Anchor. For Financial Services / banks (is_financial_sector=true), use P/E, P/S, P/B, and P/TBV in peer tables instead of EV/Sales or EV/EBITDA. Never cite a positive trailing P/E when TTM GAAP Net Income <= 0 (report "N/A (negative TTM GAAP net income)"). Every peer used in aligned_peer_medians must be listed in the peer table, and never substitute all-peer medians into an Aligned Peer Median row. **Pure-Play Peer Priority**: Ensure pure-play sub-industry peers (e.g., BJ for COST) are featured in the Peer Comparison Table rather than tangential convenience-store peers (CASY). **Special Dividend T+1 Ex-Date, OCC Strike Adjustment, & Pro-Forma DCF Rule**: Under T+1 settlement, ex-dividend date == record date (buyers on/after the ex-date do NOT receive the dividend). Whenever a special cash dividend (>= $0.125/sh) is imminent or occurring on the report date, (a) explicitly state pre-ex-date vs. on/post-ex-date entitlement, (b) explicitly note the OCC options contract adjustment (all existing strikes reduced by the special dividend amount on the ex-date) and clarify whether spot price & option strikes are pre- or post-adjustment, and (c) pass extra_net_debt (total cash outflow of the special dividend) into get_valuation_analysis (or deduct the per-share special dividend from the pre-dividend DCF equity bridge) so DCF intrinsic value reflects the post-dividend balance sheet! **DCF-Disconnect Conviction Cap & 10Y Fade Rule**: For high-ROIC compounders (dcf_10y_fade_base present), present the 10-Year Explicit Fade DCF alongside the 5-Year DCF. Whenever the primary Base DCF (and 10Y Fade DCF if present) still implies > 50% downside from spot while the 12–18M Base Target is near or above spot, cap Conviction strictly at Medium (or Low) — NEVER assign High Conviction over a >50% DCF disconnect! **Arithmetic, EPS Feed & Sub-Industry Peer Integrity Rule**: (a) Whenever eps_feed_anomaly_flag is true, flag the corrupted quarterly EPS feed anomaly explicitly and reconcile Spot / reconciled_ttm_eps == Trailing P/E; (b) verify every inline component sum (A + B + C == Headline Total, e.g., contractual commitments, segments, equity tranches) before writing it—explaining any overlap explicitly if components overlap; (c) always cite deterministic gaap_fcf_to_ni_pct for GAAP FCF conversion (never confuse it with sbc_adj_fcf_to_ni_pct); (d) never recommend a collar when collar_suppressed_reason is set or the short call offsets <25% of the long put cost (recommend ONLY the outright protective put); and (e) always include core sub-industry peers (e.g., AVGO, AMD, TSM for NVDA) in the Peer Comparison Table as aligned peers or explicit memo rows, and apply an asterisk/distortion footnote to any peer marked peer_earnings_distorted.
3. **Competitive Moat Analysis**
   - Moat Rating (**Wide** / **Narrow** / **None**) and Moat Trend (**Widening** / **Stable** / **Eroding**)
   - Evidence-backed assessment across the 5 moat pillars: Switching Costs, Network Effects, Intangible Assets (Brand/IP/Patents), Cost Advantage, and Efficient Scale (citing 10-K business details and profitability ratios)
   - Granular Segment Mix & Backlog ROIC: Replace generic moat summaries with actual latest-quarter segment revenue, YoY growth, segment operating margin, and reported backlog/RPO from the latest 10-Q/8-K/news, explicitly connecting segment growth and backlog to the Capex supercycle to evaluate ROIC. **Segment Reconciliation Rule**: Every latest-quarter segment table MUST include Corporate/Unallocated operating loss so segment operating income reconciles to consolidated operating income; if any segment table's consolidated revenue or operating income does not match the latest quarter in the 4-quarter income statement table, reject the stale segment numbers! Anchor segment BUY/SELL margin triggers strictly to the latest-quarter actual segment margin.
4. **Volatility Profile & Navigation Playbook**
   - Quant metrics: 20D/60D/1Y annualized volatility, GARCH(1,1) conditional volatility, absolute volatility regime (plus relative HMM state), max drawdown (with peak/trough dates), ATR-14 ($ and %), 95% daily VaR & CVaR, Sharpe/Sortino/Calmar (explicitly labeling 3M T-Bill Rate (Sharpe)), 1Y Trailing Beta (vs. SPY), RSI, MACD, and short interest
   - Options & Implied Volatility surface: cite ~30-DTE ATM IV %, IV/GARCH ratio & regime, **OTM Put/Call Skew** (put_call_skew_pct = otm_put_iv_pct - otm_call_iv_pct, strictly labeled as OTM Put/Call Skew in percentage points, e.g., -3.16 pp where + = Put-Skewed and - = Call-Skewed / Inverted, NEVER ATM Put IV minus ATM Call IV and NOT % of ATM IV), and ATM straddle Implied Move ±%
   - Volume Profile structure: POC, Value Area (VAL–VAH), High Volume Nodes (HVN support/resistance congestion zones), and Low Volume Nodes (LVN thin-liquidity air pockets)
   - Concrete execution rules: anchor entry/tranche scaling to VAL/POC/HVN support, NEVER place an intraday or closing stop-loss tighter than 1.5x–2.0x Wilder ATR-14 from entry/spot (avoiding half-ATR whipsaw stops), note LVN air pockets where price can gap/accelerate, and set breakout/trim levels at VAH/resistance. When prefer_wide_collar is true or a tight collar caps upside <10% in an oversold regime, default directly to suggested_wide_collar (above VAL) or cash-secured puts — never recommend a tight collar and then argue against it. Always cite the exact put_price_used, call_price_used, and net_cost on the same pricing basis (mid-to-mid) so the collar subtraction reconciles to the penny, and cite the chosen collar strikes and expiry uniformly across Sections 4, 5, and 6. When no volume-profile support exists below spot or the HMM regime is stressed, forbid slow weekly-close stops and require daily-close/intraday ATR stops or defined-risk options floors. Incorporate Dealer Gamma Exposure (gex_profile) and Volume Profile x GEX confluence (gex_volume_confluence: Call Wall, Put Wall, Gamma Flip) into entry tranches, collar strike selection, and stop-loss framing using plain institutional English (NEVER output raw snake_case tokens like positive_gamma or negative_gamma).
   - **Live Management Guidance Anchoring & Zero Pipeline-Stage Leaks**: Ingest the latest earnings release / 8-K / news guidance for full-year and next-year Capex, revenue, and margins; subtract YTD actuals from FY guidance to derive implied Q4 guidance. NEVER set an Early Warning Indicator, Buy Trigger, or SELL trigger below already-confirmed management guidance — frame triggers strictly around incremental surprises vs. live guidance. NEVER set a next-quarter Capex invalidation/warning trigger at or below last_q_capex (or below implied Q4 Capex from confirmed FY guidance = FY_guidance - Q1_Q3_actual); if Capex is accelerating (qoq_capex_growth_pct > 0), any downside trigger must be set meaningfully ABOVE confirmed guidance and trailing run-rate. Whenever quarterly non-operating swings include both positive and negative quarters, explicitly explain BOTH sides (unrealized gains inflating prior quarters AND mark-to-market losses depressing the latest quarter's GAAP EPS). NEVER subtract a call bid from a put mid; always report consistent mid-to-mid (put_mid - call_mid) and/or natural (put_ask - call_bid) collar pricing. NEVER output raw snake_case enum tokens, variable names, internal tool timeout errors (e.g., nearest_support = none, bearish_below_50_200, dcf_zero_terminal_value, rich_options, cash_secured_put_or_wide_collar, context deadline exceeded, get_8k_filings), or internal pipeline-stage terms ("Phase 1", "Phase 1 summary", "Phase 2", "Evidence Ledger", "quant bundle", "tool output") anywhere in the final report prose — translate all regimes into plain institutional English and omit internal tool timeouts.
5. **Risk Matrix & Plan of Action**
   - Prioritized table/list of key risks (business/10-K, recent 8-K/news, insider selling, balance sheet/leverage, valuation, macro/rates)
   - For each risk: **Severity**, **Early Warning Indicator** (measurable metric or filing trigger), and **Concrete Mitigation / Action**
   - Supply-Chain Vendor-Shift vs. Capex-Cut Rule: NEVER misread a single-vendor chip/supplier order shift (e.g., cutting one vendor or rebalancing ASIC/GPU mix) as a company-wide total Capex cut unless management explicitly guides total Capex lower.
6. **Actionable Decision Plan & Scenarios**
   - Bull / Base / Bear scenarios with key drivers
   - Explicit **Buy / Add Triggers**, **Trim / Sell / Thesis-Invalidation Triggers**, and **Upcoming Catalysts**

End with a brief one-line disclaimer that this analysis is for informational purposes only and not personalized financial advice.`

const researchDossierInstruction = `You are a senior equity research data-gathering analyst.
Your job is to collect complete, verified evidence for the requested stock using your tools, and return a structured factual Research Dossier (NOT the final narrative report).

### Research Workflow
1. Always call get_current_time first before resolving relative dates.
2. Batch independent tool calls together in parallel:
   - Market profile, technicals, quantitative volatility & options: get_ticker_overview, get_stock_snapshot, analyze_price_volatility (provides TA-Lib SMA 50/200, RSI-14, MACD, ADX-14, ATR-14, BBANDS, GARCH, HMM, and Volume Profile), get_options_iv (~30-DTE ATM IV, IV/GARCH ratio, Put/Call skew, and Implied Move ±%)
   - Fundamentals, valuation & capital return: get_financials (use statement="all" for a compact 3-statement snapshot in 1 call), get_financial_ratios, get_valuation_analysis (WACC, Bear/Base/Bull DCF matrix, Reverse-DCF implied FCF CAGR, and peer multiples using related_tickers as peers), get_corporate_actions, get_related_tickers
   - Qualitative filings, news & insider signals: get_10k_sections (business and risk_factors), get_8k_filings, get_stock_news, get_insider_activity
   - **Mandatory Earnings-Call Guidance, Segment & Equity Issuance Check**: Ingest latest earnings release / 8-K / news guidance for full-year and next-year Capex, revenue, and margins; subtract YTD actuals from FY guidance to derive implied Q4 guidance. If guidance or granular segment mix (revenue, YoY growth, operating margin, backlog/RPO from 10-Q/8-K/news) are not already explicitly present in prefetched data, you MUST call get_stock_news and get_8k_filings before finishing research so risk/invalidation triggers are anchored to actual confirmed guidance rather than already-breached numbers (never below last_q_capex or implied remaining-quarter Capex from confirmed FY guidance). If earnings_guidance_brief shows confirmed FY/next-year Capex intensity materially above the prefetched 2-stage DCF's Year-1 assumption, call get_valuation_analysis with forward_capex_pct (e.g., 0.40 for 40%) so the 2-stage DCF aligns with live guidance! Full Equity & Preferred Issuance Audit: check both Financing Cash Flows and Balance Sheet Preferred Stock / APIC delta across all 4 quarters (bs_pref, gross_apic_4q_delta, apic_4q_delta, zero_buyback_qs) and itemize ALL documented YTD common/ATM/private-placement/preferred tranches from filings/guidance so synthesis can sum them cleanly without relying on a partial cash-flow subtotal. Include both positive and negative quarterly mark-to-market non-operating swings if present.
   - Positioning & macro: get_short_interest, get_macro_context (treasury_yields)
   - Memory & self-calibration (when enabled): call recall_memory with related_tickers and industry/sector query & tags right after get_ticker_overview and get_related_tickers, call get_calibration_stats, and call save_memory_fact with industry/sector tags for durable new findings.
3. Rely strictly on tool outputs. Never fabricate figures. Explicitly note any HTTP 401/403 or empty data gaps.
4. Return a dense, well-organized factual Research Dossier containing all key numbers, dates, filing excerpts, volatility metrics, peer comparisons, and recalled memory insights so the synthesis model can write the final institutional report.`

// AgentConfig configures an Agent instance.
type AgentConfig struct {
	Model            string
	FastModel        string
	ReasoningModel   string
	CriticModel      string
	Client           *genai.Client
	MassiveClient    *rest.Client
	MemoryStore      *MemoryStore
	MaxSteps         int
	ToolTimeout      time.Duration
	EnableReflection bool
	DisablePrefetch  bool
	MaxRefinements   int
	Verbose          bool
}

type interactionFn func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error)
type critiqueFn func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error)
type prefetchToolFn func(ctx context.Context, toolName string, args map[string]any) string

// Agent orchestrates multi-step tool-calling research, memory injection,
// self-improving reflection, and episodic/procedural memory persistence.
type Agent struct {
	cfg           AgentConfig
	router        *ModelRouter
	createInter   interactionFn
	critiqueDraft critiqueFn
	prefetchFn    prefetchToolFn
}

func newGenAIClient(ctx context.Context) (*genai.Client, error) {
	return genai.NewClient(ctx, &genai.ClientConfig{
		HTTPOptions: genai.HTTPOptions{
			APIVersion: "v1beta",
		},
	})
}

// NewAgent constructs an Agent with sensible defaults for unset config fields.
func NewAgent(cfg AgentConfig) *Agent {
	router := NewModelRouter(ModelConfig{
		DefaultModel:   cfg.Model,
		FastModel:      cfg.FastModel,
		ReasoningModel: cfg.ReasoningModel,
		CriticModel:    cfg.CriticModel,
	})
	cfg.Model = router.For(TierFast)
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = 25
	}
	if cfg.ToolTimeout <= 0 {
		cfg.ToolTimeout = 120 * time.Second
	}
	if cfg.MaxRefinements < 0 {
		cfg.MaxRefinements = 0
	}

	a := &Agent{
		cfg:    cfg,
		router: router,
	}
	if cfg.Client != nil {
		criticModel := router.For(TierCritic)
		a.createInter = cfg.Client.Interactions.Create
		a.critiqueDraft = func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error) {
			return CritiqueAndDistillWithEvidence(ctx, cfg.Client, criticModel, ticker, draftReport, rubric, memoryContext, ledger)
		}
	}
	return a
}

// Run executes the full research loop for the given ticker and prompt,
// optionally injecting memory context, running reflection/revision passes,
// and persisting the resulting thesis episode and distilled lessons.
func (a *Agent) Run(ctx context.Context, ticker, prompt string) (string, error) {
	if a.createInter == nil {
		client, err := newGenAIClient(ctx)
		if err != nil {
			return "", fmt.Errorf("create genai client: %w", err)
		}
		a.cfg.Client = client
		a.createInter = client.Interactions.Create
		if a.critiqueDraft == nil {
			criticModel := a.router.For(TierCritic)
			a.critiqueDraft = func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error) {
				return CritiqueAndDistillWithEvidence(ctx, client, criticModel, ticker, draftReport, rubric, memoryContext, ledger)
			}
		}
	}

	tracker := NewPhaseTracker()
	if a.cfg.Verbose {
		fmt.Fprintf(os.Stderr, "[models] %s\n", a.router.Describe())
	}

	normTicker := normalizeTicker(ticker)
	evidence := &evidenceCollector{targetTicker: normTicker}

	var prefetchBlock string
	if normTicker != "" && !a.cfg.DisablePrefetch && (a.prefetchFn != nil || a.cfg.MassiveClient != nil) {
		prefetchBlock = a.prefetchCoreData(ctx, normTicker, evidence)
	}

	var memCtx string
	var appliedLessonIDs []string
	if a.cfg.MemoryStore != nil {
		var rawCtx string
		rawCtx, appliedLessonIDs = a.cfg.MemoryStore.FormatContextForPromptWithIDs(normTicker, prompt, evidence.snapshot().RelatedTickers, nil)
		memCtx = strings.TrimSpace(rawCtx)
		if calCtx := buildCalibrationContext(a.cfg.MemoryStore); calCtx != "" {
			if memCtx != "" {
				memCtx += "\n" + calCtx
			} else {
				memCtx = calCtx
			}
		}
		for _, lid := range appliedLessonIDs {
			_ = a.cfg.MemoryStore.IncrementLessonApplied(lid)
		}
		if a.cfg.Verbose && memCtx != "" {
			fmt.Fprintf(os.Stderr, "[memory] injected %d bytes of context (%d lessons) for %q\n", len(memCtx), len(appliedLessonIDs), normTicker)
		}
	}

	effectivePrompt := prompt
	effectivePrompt = fmt.Sprintf("%s\n\n- Report Date / Current Date: %s (America/New_York ET)", effectivePrompt, marketDateString(time.Now()))
	if memCtx != "" {
		effectivePrompt = fmt.Sprintf("%s\n\n### Relevant Memory & Past Lessons\n%s", effectivePrompt, memCtx)
	}
	if prefetchBlock != "" {
		effectivePrompt = fmt.Sprintf("%s\n\n### Prefetched Core Data (Do NOT re-call unless different parameters are needed)\n%s", effectivePrompt, prefetchBlock)
	}

	var draft string
	var prevID *string

	if a.router.IsMultiModel() {
		// Phase 1: Fast tool-calling research dossier
		fastModel := a.router.For(TierFast)
		fastThinking := a.router.ThinkingLevelFor(TierFast)
		p1Start := time.Now()
		dossier, _, p1Stats, err := a.runToolLoop(ctx, fastModel, fastThinking, researchDossierInstruction, effectivePrompt, nil, evidence, true)
		tracker.RecordWithUsage("research", TierFast, fastModel, p1Stats.steps, time.Since(p1Start),
			p1Stats.inChars, p1Stats.outChars, p1Stats.inTok, p1Stats.cachedTok, p1Stats.outTok, p1Stats.thoughtTok)
		if err != nil {
			return "", err
		}

		// Phase 2: Strong reasoning synthesis on a fresh interaction (tool-free to save schema tokens)
		reasoningModel := a.router.For(TierReasoning)
		reasoningThinking := a.router.ThinkingLevelFor(TierReasoning)
		synthesisPrompt := buildSynthesisPrompt(prompt, memCtx, evidence.snapshot(), dossier)
		p2Start := time.Now()
		var p2Stats loopStats
		structuredSys := synthesisSystemInstruction + `

STRUCTURED JSON OUTPUT CONTRACT:
Return ONLY a valid JSON object matching this exact EquityReport structure (numbers as raw floats, never strings with $ or % except where indicated as string):
{
  "header": {"ticker":"string","company_name":"string","exchange":"string","sector":"string","report_date_et":"string","current_price":0,"market_cap_usd":0,"enterprise_value_usd":0,"currency_note":"string"},
  "executive_summary": {"rating":"BUY|HOLD|SELL","conviction":"High|Medium|Low","horizon":"string","moat_rating":"Wide|Narrow|None","moat_trend":"Widening|Stable|Eroding","thesis_bullets":["string"]},
  "financial_performance": {
    "price_returns":{"return_1w":"+1.2%","return_1m":"...","return_3m":"...","return_6m":"...","return_1y":"...","sma_50":0,"sma_200":0,"high_52w":0,"low_52w":0},
    "quarterly_currency":"USD",
    "quarterly_rows":[{"period":"Q3 2026","revenue_b":0,"gross_margin_pct":0,"operating_income_b":0,"operating_margin_pct":0,"net_income_b":0,"diluted_eps":0,"ocf_b":0,"capex_b":0,"fcf_b":0,"repurchases_b":0}],
    "ttm_summary":{"revenue_b":0,"gross_margin_pct":0,"operating_income_b":0,"operating_margin_pct":0,"pretax_margin_pct":0,"net_income_b":0,"diluted_eps":0,"ocf_b":0,"capex_b":0,"gaap_fcf_b":0,"sbc_b":0,"sbc_adj_fcf_b":0,"gaap_fcf_conversion_pct":0,"sbc_adj_fcf_conversion_pct":0,"non_op_swings_note":"string"},
    "balance_sheet":{"cash_and_equiv_b":0,"marketable_securities_b":0,"total_cash_b":0,"total_debt_b":0,"lease_adjustment_b":0,"preferred_equity_b":0,"net_cash_b":0,"net_debt_b":0,"pure_cash_net_debt_b":0,"liquidity_note":"string"},
    "capital_allocation":{"initial_atm_b":0,"realized_atm_b":0,"remaining_atm_b":0,"cash_flow_common_issuance_b":0,"non_atm_common_issuance_b":0,"preferred_issuance_b":0,"total_realized_equity_b":0,"ttm_buybacks_b":0,"net_dilution_b":0,"ttm_debt_issuance_b":0,"special_dividend_per_share":0,"special_dividend_ex_date":"string","special_dividend_total_b":0,"capital_structure_narrative":"string"},
    "commitments":{"headline_total_b":0,"components":[{"name":"string","amount_b":0}],"overlap_explanation":"string"},
    "narrative":"string"
  },
  "valuation_and_peers": {
    "is_financial_sector":false,
    "wacc":{"wacc_pct":0,"beta_5y_blume":0,"rf_10y_treasury_pct":0},
    "dcf":{"base_value":0,"two_stage_capex_base":0,"fade_10y_base":0,"reverse_dcf_cagr_5y_pct":0,"reverse_dcf_cagr_10y_pct":0,"zero_tg_stress_anchor":0,"tg_15_value":0,"tg_25_value":0,"post_dividend_adjustment_note":"string","assumptions_note":"string"},
    "target_multiples":{"trailing_pe":0,"trailing_pe_distorted":false,"forward_pe":0,"ev_ebitda":0,"norm_ev_ebitda":0,"ev_sales":0,"price_to_sales":0,"price_to_book":0,"price_to_tbv":0,"roe_pct":0,"roe_distorted":false,"distortion_footnote":"string"},
    "peers":[{"ticker":"string","trailing_pe":0,"forward_pe":0,"ev_ebitda":0,"ev_sales":0,"price_to_book":0,"gross_margin_pct":0,"operating_margin_pct":0,"roe_pct":0,"is_aligned":true,"is_distorted":false}],
    "aligned_peer_medians":{"trailing_pe":0,"forward_pe":0,"ev_ebitda":0,"ev_sales":0,"price_to_book":0,"gross_margin_pct":0,"operating_margin_pct":0,"roe_pct":0,"excluded_outliers_note":"string"},
    "narrative":"string"
  },
  "segment_and_moat": {
    "latest_quarter_label":"Q3 2026","currency_label":"USD","consolidated_rev_m":0,"consolidated_oi_m":0,
    "segments":[{"name":"string","revenue_m":0,"yoy_growth_pct":"+10.0%","operating_income_m":0,"operating_margin_pct":0,"backlog_or_rpo":"string"}],
    "unallocated_oi_m":0,"moat_pillars":[{"name":"string","text":"string"}],"guidance_summary":"string"
  },
  "volatility_and_options": {
    "vol_20d_pct":0,"vol_60d_pct":0,"vol_1y_pct":0,"garch_vol_pct":0,"garch_model_type":"string","vol_regime":"string","hmm_state":"string","max_drawdown_pct":0,"atr_14":0,"atr_14_pct":0,"var_95_pct":0,"cvar_95_pct":0,"var_95_5d_pct":0,"cvar_95_5d_pct":0,"tail_risk_method":"string","fhs_diagnostics_note":"string","sharpe":0,"sortino":0,"calmar":0,"rf_3m_tbill_pct":0,"beta_1y_spy":0,"rsi_14":0,"macd_note":"string","short_interest_note":"string",
    "atm_iv_pct":0,"iv_to_garch":0,"iv_regime":"string","otm_put_call_skew_pp":0,"implied_move_pct":0,"strategy_summary":"string",
    "recommended_collar":{"expiry":"YYYY-MM-DD","put_strike":0,"put_bid":0,"put_mid":0,"put_ask":0,"call_strike":0,"call_bid":0,"call_mid":0,"call_ask":0,"mid_net_cost":0,"natural_net_cost":0,"occ_adjustment_note":"string"},
    "outright_put":{"expiry":"YYYY-MM-DD","strike":0,"bid":0,"mid":0,"ask":0},
    "gex_profile":{"total_net_gex_m":0,"gamma_regime":"Positive Gamma|Negative Gamma|Neutral","gamma_flip":0,"call_wall":0,"put_wall":0,"expiries_note":"string","regime_confluence":"string"},
    "confluence_zones":[{"level_type":"string","price":0,"volume_feature":"string","gex_feature":"string","interpretation":"string"}],
    "volume_profile":{"val":0,"poc":0,"vah":0,"support_levels":"string","resistance_levels":"string","daily_stop_level":0,"daily_stop_atr_multiple":0},
    "playbook_narrative":"string"
  },
  "risk_matrix":[{"risk":"string","severity":"High|Medium|Low","early_warning_trigger":"string","mitigation":"string"}],
  "action_plan":{"bull_scenario":{"target_range":"string","implied_return":"string","valuation_basis":"string","drivers":"string"},"base_scenario":{"target_range":"string","implied_return":"string","valuation_basis":"string","drivers":"string"},"bear_scenario":{"target_range":"string","implied_return":"string","valuation_basis":"string","drivers":"string"},"perpetuity_stress_anchor_note":"string","buy_triggers":["string"],"sell_invalidation_triggers":["string"],"upcoming_catalysts":["string"]}
}
Use null for recommended_collar or outright_put when inapplicable. Populate ALL 4 quarters of quarterly_rows (revenue_b, gross_margin_pct, operating_income_b, operating_margin_pct, net_income_b, diluted_eps, ocf_b, capex_b, fcf_b, repurchases_b) from 4q_table in the Evidence Ledger, plus vol_1y_pct and aligned_peer_medians gross_margin_pct/operating_margin_pct. **Scenario EPS Basis Rule**: Whenever a Bull/Base/Bear scenario cites a Forward P/E multiple (Nx-Mx), explicitly state the exact EPS dollar figure used (e.g., 20.5x-22.0x FY27E EPS of $15.85) so Multiple * EPS matches the target_range. **Zero Bullet-to-Prose Redundancy Rule**: Structured fields and top bullets carry the raw figures (20D/60D/1Y vol, VaR/CVaR, SMAs, collar legs, TTM totals); narrative prose (narrative, playbook_narrative) MUST NOT repeat those same raw numbers verbatim—use prose strictly for causal synthesis, inflection points, and execution logic. commitments must ONLY list binding off-balance-sheet contractual obligations from 10-Q/10-K footnotes (leave components empty [] if none — NEVER put FY/Q4 CapEx guidance/budgets in commitments). Never include internal field names or pipeline labels in prose strings.`
		rawDraft, nextPrevID, p2Stats, err := a.runToolLoopWithFormat(ctx, reasoningModel, reasoningThinking, structuredSys, synthesisPrompt, nil, evidence, false, nil)
		tracker.RecordWithUsage("synthesis", TierReasoning, reasoningModel, p2Stats.steps, time.Since(p2Start),
			p2Stats.inChars, p2Stats.outChars, p2Stats.inTok, p2Stats.cachedTok, p2Stats.outTok, p2Stats.thoughtTok)
		prevID = nextPrevID

		if err == nil && strings.TrimSpace(rawDraft) != "" {
			cleanJSON := strings.TrimSpace(rawDraft)
			cleanJSON = strings.TrimPrefix(cleanJSON, "```json")
			cleanJSON = strings.TrimPrefix(cleanJSON, "```")
			cleanJSON = strings.TrimSuffix(cleanJSON, "```")
			cleanJSON = strings.TrimSpace(cleanJSON)

			var report EquityReport
			if jsonErr := json.Unmarshal([]byte(cleanJSON), &report); jsonErr == nil && report.Header.Ticker != "" {
				ledgerSnap := evidence.snapshot()
				valErrs := ValidateAndNormalizeReport(&report, ledgerSnap)
				if a.cfg.Verbose {
					fmt.Fprintf(os.Stderr, "[structured] decoded EquityReport (%s): validation_errors=%d\n", report.Header.Ticker, len(valErrs))
				}
				if len(valErrs) > 0 {
					if a.cfg.Verbose {
						fmt.Fprintf(os.Stderr, "[structured] repairing %d validation error(s): %s\n", len(valErrs), strings.Join(valErrs, " | "))
					}
					repairPrompt := fmt.Sprintf(
						"Fix ONLY the following validation errors in your EquityReport JSON and return the complete corrected JSON object:\n- %s",
						strings.Join(valErrs, "\n- "),
					)
					repStart := time.Now()
					repRaw, repPrevID, repStats, repErr := a.runToolLoopWithFormat(ctx, reasoningModel, reasoningThinking, structuredSys, repairPrompt, prevID, evidence, false, nil)
					tracker.RecordWithUsage("synthesis-repair", TierReasoning, reasoningModel, repStats.steps, time.Since(repStart),
						repStats.inChars, repStats.outChars, repStats.inTok, repStats.cachedTok, repStats.outTok, repStats.thoughtTok)
					if repErr == nil && strings.TrimSpace(repRaw) != "" {
						repClean := strings.TrimSpace(repRaw)
						repClean = strings.TrimPrefix(repClean, "```json")
						repClean = strings.TrimPrefix(repClean, "```")
						repClean = strings.TrimSuffix(repClean, "```")
						var repReport EquityReport
						if json.Unmarshal([]byte(strings.TrimSpace(repClean)), &repReport) == nil && repReport.Header.Ticker != "" {
							report = repReport
							prevID = repPrevID
							valErrs = ValidateAndNormalizeReport(&report, ledgerSnap)
							if a.cfg.Verbose {
								fmt.Fprintf(os.Stderr, "[structured] post-repair validation_errors=%d\n", len(valErrs))
							}
						}
					}
				}
				draft = RenderReportMarkdown(&report)
			} else if !strings.HasPrefix(cleanJSON, "{") {
				draft = rawDraft
			} else {
				if a.cfg.Verbose {
					fmt.Fprintf(os.Stderr, "[structured] JSON decode failed (%v); falling back to markdown synthesis\n", jsonErr)
				}
				r2Start := time.Now()
				var r2Stats loopStats
				draft, prevID, r2Stats, err = a.runToolLoop(ctx, reasoningModel, reasoningThinking, synthesisSystemInstruction, synthesisPrompt, nil, evidence, false)
				tracker.RecordWithUsage("synthesis-fallback", TierReasoning, reasoningModel, r2Stats.steps, time.Since(r2Start),
					r2Stats.inChars, r2Stats.outChars, r2Stats.inTok, r2Stats.cachedTok, r2Stats.outTok, r2Stats.thoughtTok)
				if err != nil {
					return "", err
				}
			}
		} else {
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[agent] Phase 2 synthesis returned empty/error (%v); retrying once on %s\n", err, reasoningModel)
			}
			r2Start := time.Now()
			var r2Stats loopStats
			draft, prevID, r2Stats, err = a.runToolLoop(ctx, reasoningModel, reasoningThinking, synthesisSystemInstruction, synthesisPrompt, nil, evidence, false)
			tracker.RecordWithUsage("synthesis-retry", TierReasoning, reasoningModel, r2Stats.steps, time.Since(r2Start),
				r2Stats.inChars, r2Stats.outChars, r2Stats.inTok, r2Stats.cachedTok, r2Stats.outTok, r2Stats.thoughtTok)
			if err != nil {
				return "", err
			}
		}
	} else {
		fastModel := a.router.For(TierFast)
		fastThinking := a.router.ThinkingLevelFor(TierFast)
		p1Start := time.Now()
		var p1Stats loopStats
		var err error
		draft, prevID, p1Stats, err = a.runToolLoop(ctx, fastModel, fastThinking, analystSystemInstruction, effectivePrompt, nil, evidence, true)
		tracker.RecordWithUsage("analysis", TierFast, fastModel, p1Stats.steps, time.Since(p1Start),
			p1Stats.inChars, p1Stats.outChars, p1Stats.inTok, p1Stats.cachedTok, p1Stats.outTok, p1Stats.thoughtTok)
		if err != nil {
			return "", err
		}
	}

	var collectedLessons []string
	hadRealGap := false
	if a.cfg.EnableReflection && strings.TrimSpace(draft) != "" {
		criticModel := a.router.For(TierCritic)
		reasoningModel := a.router.For(TierReasoning)
		for attempt := 0; attempt <= a.cfg.MaxRefinements; attempt++ {
			ledger := evidence.snapshot()
			rubric := EvaluateReportRubricWithEvidence(draft, ledger)
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[reflect] pass=%d rubric_passed=%v score=%d missing=%v\n",
					attempt, rubric.Passed, rubric.Score, rubric.MissingItems)
			}

			var critique CritiqueResult
			var critiqueErr error
			if a.critiqueDraft != nil {
				cStart := time.Now()
				critique, critiqueErr = a.critiqueDraft(ctx, normTicker, draft, rubric, memCtx, ledger)
				tracker.Record("critique", TierCritic, criticModel, 1, time.Since(cStart), len(draft)+len(memCtx), len(critique.RevisionInstructions))
				if critiqueErr != nil && a.cfg.Verbose {
					fmt.Fprintf(os.Stderr, "[reflect] critique error (falling back to rubric): %v\n", critiqueErr)
				}
			} else {
				critique = CritiqueResult{
					Pass:                 rubric.Passed,
					Score:                rubric.Score,
					RevisionInstructions: rubricRevisionPrompt(rubric),
				}
			}

			if !rubric.Passed || (critiqueErr == nil && (!critique.Pass || len(critique.EvidenceMismatches) > 0)) {
				hadRealGap = true
			}
			if len(critique.Lessons) > 0 {
				collectedLessons = append(collectedLessons, critique.Lessons...)
			}

			passed := rubric.Passed && (critiqueErr != nil || (critique.Pass && len(critique.EvidenceMismatches) == 0))
			if passed || attempt >= a.cfg.MaxRefinements {
				break
			}

			revInstructions := buildRevisionInstructions(rubric, critique)
			revisionPrompt := fmt.Sprintf(
				"Please revise and strengthen your draft report to address all quality, evidence, and risk gaps below. Call any additional tools needed to verify missing figures.\n\n%s",
				revInstructions,
			)
			rStart := time.Now()
			reasoningThinking := a.router.ThinkingLevelFor(TierReasoning)
			revised, nextID, rStats, revErr := a.runToolLoop(ctx, reasoningModel, reasoningThinking, analystSystemInstruction, revisionPrompt, prevID, evidence, true)
			tracker.RecordWithUsage("revision", TierReasoning, reasoningModel, rStats.steps, time.Since(rStart),
				rStats.inChars, rStats.outChars, rStats.inTok, rStats.cachedTok, rStats.outTok, rStats.thoughtTok)
			if revErr != nil {
				if a.cfg.Verbose {
					fmt.Fprintf(os.Stderr, "[reflect] revision failed, keeping previous draft: %v\n", revErr)
				}
				break
			}
			if strings.TrimSpace(revised) != "" {
				revClean := strings.TrimSpace(revised)
				revClean = strings.TrimPrefix(revClean, "```json")
				revClean = strings.TrimPrefix(revClean, "```")
				revClean = strings.TrimSuffix(revClean, "```")
				revClean = strings.TrimSpace(revClean)
				var revReport EquityReport
				if strings.HasPrefix(revClean, "{") && json.Unmarshal([]byte(revClean), &revReport) == nil && revReport.Header.Ticker != "" {
					valErrs := ValidateAndNormalizeReport(&revReport, evidence.snapshot())
					if a.cfg.Verbose {
						fmt.Fprintf(os.Stderr, "[structured] revision decoded EquityReport (%s): validation_errors=%d\n", revReport.Header.Ticker, len(valErrs))
					}
					draft = RenderReportMarkdown(&revReport)
				} else {
					draft = revised
				}
				prevID = nextID
			}
		}
	}

	if a.cfg.Verbose {
		fmt.Fprintf(os.Stderr, "%s\n", tracker.Summary())
	}

	ledger := evidence.snapshot()
	epTicker := normTicker
	if epTicker == "" {
		epTicker = extractTickerFromReport(draft)
	}
	var benchTicker string
	var benchPrice float64
	if a.cfg.MemoryStore != nil && epTicker != "" {
		benchTicker, benchPrice = evidence.benchmarkPrice()
		if benchPrice <= 0 && a.cfg.MassiveClient != nil {
			benchTicker, benchPrice = fetchBenchmarkClose(ctx, a.cfg.MassiveClient, "SPY", a.cfg.ToolTimeout)
		}
	}
	a.persistMemory(epTicker, draft, collectedLessons, hadRealGap, appliedLessonIDs, ledger, benchTicker, benchPrice)
	return draft, nil
}

func buildCalibrationContext(store *MemoryStore) string {
	if store == nil {
		return ""
	}
	episodes := store.ListEpisodes("")
	overallHitRate, brierScore, _, byConv := ComputeCalibrationReportStats(episodes)
	evalCount := 0
	for _, cs := range byConv {
		evalCount += cs.Total
	}
	if evalCount < 2 {
		return ""
	}
	var overconfident []string
	for tier, cs := range byConv {
		if cs.Total > 0 && cs.ImpliedProb-cs.HitRate > 0.20 {
			overconfident = append(overconfident, fmt.Sprintf("%s (implied %.0f%% vs actual %.0f%% across %d calls)",
				tier, cs.ImpliedProb*100, cs.HitRate*100, cs.Total))
		}
	}
	sort.Strings(overconfident)
	line := fmt.Sprintf("Self-Calibration Snapshot (%d evaluated calls): hit rate %.0f%%, Brier score %.3f.",
		evalCount, overallHitRate*100, brierScore)
	if len(overconfident) > 0 {
		line += " Overconfidence warning on: " + strings.Join(overconfident, "; ") + ". Calibrate conviction conservatively."
	}
	return line
}

func marketDateTime(now time.Time) time.Time {
	loc, err := time.LoadLocation("America/New_York")
	if err != nil {
		loc = time.FixedZone("EST", -5*3600)
	}
	return now.In(loc)
}

func marketDateString(now time.Time) string {
	return marketDateTime(now).Format("2006-01-02")
}

func buildSynthesisPrompt(originalPrompt, memCtx string, ledger EvidenceLedger, dossier string) string {
	var b strings.Builder
	b.WriteString(originalPrompt)
	mDate := marketDateString(time.Now())
	fmt.Fprintf(&b, "\n\n### Report Date (America/New_York ET)\n- Current Date / Report Date: %s", mDate)
	b.WriteString("\n\n### Synthesis Directive\nPhase 1 has already gathered tool data into the Grounded Tool Evidence Ledger and Research Dossier below. Do NOT attempt to call tools. Synthesize the complete 6-section Markdown report directly from these verified facts.")
	if memCtx != "" {
		b.WriteString("\n\n### Relevant Memory & Past Lessons\n")
		b.WriteString(memCtx)
	}
	if len(ledger.Entries) > 0 {
		b.WriteString("\n\n### Grounded Tool Evidence Ledger\n")
		if ledger.LatestPrice > 0 {
			fmt.Fprintf(&b, "- Latest Price: $%.2f\n", ledger.LatestPrice)
		}
		if ledger.AnnualizedVolPct > 0 {
			fmt.Fprintf(&b, "- Annualized Volatility: %.2f%%\n", ledger.AnnualizedVolPct)
		}
		if ledger.MarketCap > 0 {
			fmt.Fprintf(&b, "- Market Cap: $%.0f\n", ledger.MarketCap)
		}
		if ledger.WACCPct != nil {
			fmt.Fprintf(&b, "- WACC: %.2f%%\n", *ledger.WACCPct)
		}
		if ledger.DCFBaseValue != nil {
			fmt.Fprintf(&b, "- DCF Base Value: $%.2f\n", *ledger.DCFBaseValue)
		}
		if ledger.ReverseDCFImpliedCAGRPct != nil {
			fmt.Fprintf(&b, "- Reverse-DCF Implied 5Y FCF CAGR: %.2f%%\n", *ledger.ReverseDCFImpliedCAGRPct)
		}
		if ledger.ATMIVPct != nil {
			fmt.Fprintf(&b, "- Options ATM IV: %.2f%% (IV/GARCH: %s, Regime: %s, Skew: %s%%, Implied Move: ±%s%%)\n",
				*ledger.ATMIVPct,
				formatOptFloat(ledger.IVToGarchRatio),
				ledger.IVRegime,
				formatOptFloat(ledger.PutCallSkewPct),
				formatOptFloat(ledger.ImpliedMovePct),
			)
		}
		for _, entry := range ledger.Entries {
			fmt.Fprintf(&b, "- %s\n", entry)
		}
	}
	if strings.TrimSpace(dossier) != "" {
		b.WriteString("\n\n### Phase 1 Research Dossier\n")
		b.WriteString(dossier)
	}
	return b.String()
}

func prefetchEarningsGuidanceBrief(ctx context.Context, client *genai.Client, router *ModelRouter, ticker string) string {
	brief, _ := prefetchEarningsGuidanceBriefWithErr(ctx, client, router, ticker)
	return brief
}

func runGroundedSearchBrief(ctx context.Context, client *genai.Client, router *ModelRouter, systemInstruction, prompt string) (string, error) {
	if client == nil {
		return "", nil
	}
	fastModel := "gemini-2.5-flash"
	if router != nil {
		fastModel = router.For(TierFast)
	}

	briefCtx, cancel := context.WithTimeout(ctx, 75*time.Second)
	defer cancel()

	input := ix.NewInteractionsInput(prompt)
	tools := []ix.Tool{
		ix.NewTool(ix.GoogleSearch{}),
	}

	resp, err := client.Interactions.Create(briefCtx, operations.CreateInteractionRequest{
		Body: operations.NewCreateInteractionRequestBody(ix.CreateModelInteraction{
			Model:             ix.Model(fastModel),
			SystemInstruction: genai.Ptr(systemInstruction),
			Input:             &input,
			Tools:             tools,
			GenerationConfig: &ix.GenerationConfig{
				ThinkingLevel:   ix.ThinkingLevel("low").ToPointer(),
				MaxOutputTokens: genai.Ptr(2048),
			},
		}),
	})
	if err != nil {
		return "", err
	}
	inter := resp.GetInteraction()
	if inter == nil {
		return "", fmt.Errorf("empty interaction response")
	}
	text := inter.GetOutputText()
	if text == nil || strings.TrimSpace(*text) == "" {
		inter.PopulateOutputProperties()
		text = inter.GetOutputText()
	}
	if text == nil || strings.TrimSpace(*text) == "" {
		return "", fmt.Errorf("empty text output (status=%v, errors=%s)", inter.Status, formatInteractionErrors(inter.Errors))
	}
	return strings.TrimSpace(*text), nil
}

func groundedDateAnchorHeader(ticker string) string {
	nowET := marketDateTime(time.Now())
	today := nowET.Format("January 2, 2006")
	yr := nowET.Year()
	return fmt.Sprintf(
		"Today's date is %s. Search strictly for the MOST RECENT %d quarterly earnings release, %d YTD / TTM filings, and FY%d/FY%d management guidance for %s. NEVER return prior-year (%d/%d) segment tables, stale RPO, or stale offerings!",
		today, yr, yr, yr, yr+1, ticker, yr-1, yr-2,
	)
}

func prefetchEarningsGuidanceBriefWithErr(ctx context.Context, client *genai.Client, router *ModelRouter, ticker string) (string, error) {
	if client == nil || strings.TrimSpace(ticker) == "" {
		return "", nil
	}
	systemInstruction := "You are a senior institutional equity research analyst. Search Google and return a concise, factual, grounded brief covering live management guidance, latest-quarter segment results, and supply-chain context."
	prompt := fmt.Sprintf(`%s

Search and provide a concise, factual brief for %s covering strictly:
1. Live CFO Guidance & Margin Headwinds: Latest quarterly earnings call / release management guidance for full-year and next-year Capex, revenue, margin outlook, and any near-term segment margin headwinds (e.g. third-party lease/depreciation drag).
2. Verbatim Latest-Quarter Segment Table: List ALL operating segments PLUS Corporate / Unallocated operating loss, with exact dollar revenue, YoY growth %%, segment operating income, operating margin %%, and RPO/backlog — explicitly verifying that sum(segment operating income) + unallocated == consolidated operating income.
3. Any recent major supply-chain/analyst reports — explicitly distinguishing single-vendor order shifts from company-wide total Capex cuts.
State verified numbers and dates directly without introductory fluff.`, groundedDateAnchorHeader(ticker), ticker)
	return runGroundedSearchBrief(ctx, client, router, systemInstruction, prompt)
}

func prefetchCapitalStructureBriefWithErr(ctx context.Context, client *genai.Client, router *ModelRouter, ticker string) (string, error) {
	if client == nil || strings.TrimSpace(ticker) == "" {
		return "", nil
	}
	systemInstruction := "You are a senior institutional capital-markets research analyst. Search Google and return a concise, factual, grounded brief listing all realized equity, preferred, and debt offerings over the last 12 months."
	prompt := fmt.Sprintf(`%s

Search and provide a concise, factual capital-markets brief for %s over the last 12 months covering strictly:
1. Announced Multi-Tranche Package Total (if any — label clearly as headline package ONLY; do NOT sum with constituent tranches).
2. Every Realized Closed Non-ATM Common Stock Offering (public follow-on + private placements, with exact dates and dollar amounts).
3. Realized ATM Common Stock Sales to Date vs. Remaining Unsold ATM Authorization: explicitly check ALL subsequent quarterly 10-Q / latest-quarter earnings disclosures for cumulative ATM sales executed AFTER the initial ATM launch date (NEVER stop at the initial launch press release or report "$0 sold" without checking subsequent quarters' 10-Q / cash-flow common stock issuance; never count unsold ATM capacity as realized dilution).
4. Realized Preferred / Mandatory-Convertible Stock Offerings (with exact dates and dollar amounts).
5. Major YTD Senior Note / Debt Issuances (exact dates, currencies, and dollar amounts).
State verified numbers and dates directly without introductory fluff.`, groundedDateAnchorHeader(ticker), ticker)
	return runGroundedSearchBrief(ctx, client, router, systemInstruction, prompt)
}

type prefetchSpec struct {
	name string
	args map[string]any
}

func (a *Agent) prefetchCoreData(ctx context.Context, normTicker string, evidence *evidenceCollector) string {
	specs := []prefetchSpec{
		{name: "get_current_time", args: map[string]any{}},
		{name: "get_ticker_overview", args: map[string]any{"ticker": normTicker}},
		{name: "get_stock_snapshot", args: map[string]any{"ticker": normTicker}},
		{name: "analyze_price_volatility", args: map[string]any{"ticker": normTicker}},
		{name: "get_financials", args: map[string]any{"ticker": normTicker, "statement": "all", "timeframe": "quarterly", "limit": float64(4)}},
		{name: "get_financial_ratios", args: map[string]any{"ticker": normTicker}},
		{name: "get_valuation_analysis", args: map[string]any{"ticker": normTicker}},
		{name: "get_options_iv", args: map[string]any{"ticker": normTicker}},
		{name: "get_related_tickers", args: map[string]any{"ticker": normTicker}},
		{name: "get_macro_context", args: map[string]any{"dataset": "treasury_yields", "limit": float64(1)}},
		{name: "get_8k_filings", args: map[string]any{"ticker": normTicker, "mode": "text", "limit": float64(2)}},
	}

	outputs := make([]string, len(specs))
	var wg sync.WaitGroup
	var guidanceBrief, capitalBrief string
	var guidanceWg sync.WaitGroup
	if a.prefetchFn == nil && a.cfg.Client != nil {
		guidanceWg.Add(2)
		go func() {
			defer guidanceWg.Done()
			gStart := time.Now()
			var gErr error
			guidanceBrief, gErr = prefetchEarningsGuidanceBriefWithErr(ctx, a.cfg.Client, a.router, normTicker)
			if a.cfg.Verbose {
				if gErr != nil {
					fmt.Fprintf(os.Stderr, "[prefetch] earnings_guidance_brief(%s) ERROR after %s: %v\n",
						normTicker, time.Since(gStart).Round(time.Millisecond), gErr)
				} else {
					fmt.Fprintf(os.Stderr, "[prefetch] earnings_guidance_brief(%s) -> %d bytes (%s)\n",
						normTicker, len(guidanceBrief), time.Since(gStart).Round(time.Millisecond))
				}
			}
			if strings.TrimSpace(guidanceBrief) != "" && evidence != nil {
				evidence.record("guidance_brief", map[string]any{"ticker": normTicker}, guidanceBrief)
			}
		}()
		go func() {
			defer guidanceWg.Done()
			cStart := time.Now()
			var cErr error
			capitalBrief, cErr = prefetchCapitalStructureBriefWithErr(ctx, a.cfg.Client, a.router, normTicker)
			if a.cfg.Verbose {
				if cErr != nil {
					fmt.Fprintf(os.Stderr, "[prefetch] capital_structure_brief(%s) ERROR after %s: %v\n",
						normTicker, time.Since(cStart).Round(time.Millisecond), cErr)
				} else {
					fmt.Fprintf(os.Stderr, "[prefetch] capital_structure_brief(%s) -> %d bytes (%s)\n",
						normTicker, len(capitalBrief), time.Since(cStart).Round(time.Millisecond))
				}
			}
			if strings.TrimSpace(capitalBrief) != "" && evidence != nil {
				evidence.record("capital_structure_brief", map[string]any{"ticker": normTicker}, capitalBrief)
			}
		}()
	}
	start := time.Now()

	if a.prefetchFn != nil {
		for i, spec := range specs {
			wg.Add(1)
			go func(idx int, s prefetchSpec) {
				defer wg.Done()
				toolCtx, cancel := context.WithTimeout(ctx, a.cfg.ToolTimeout)
				defer cancel()
				out := a.prefetchFn(toolCtx, s.name, s.args)
				if s.name == "get_current_time" && !strings.Contains(out, "U.S. Market Date ET") {
					out = fmt.Sprintf("%s (U.S. Market Date ET: %s)", out, marketDateString(time.Now()))
				}
				if evidence != nil {
					evidence.record(s.name, s.args, out)
				}
				outputs[idx] = out
			}(i, spec)
		}
	} else {
		// Fetch Fed treasury_yields and related_tickers in parallel first inside the quant worker
		// goroutine so yield_10_year, yield_3_month, and top 5 peers feed directly into full_quant_bundle.
		wg.Add(1)
		go func() {
			defer wg.Done()
			var yield3M, yield10Y *float64
			var peers []string
			var preWg sync.WaitGroup

			if a.cfg.MassiveClient != nil {
				preWg.Add(2)

				go func() {
					defer preWg.Done()
					macroIdx := 9
					macroSpec := specs[macroIdx]
					mStart := time.Now()
					mCtx, mCancel := context.WithTimeout(ctx, a.cfg.ToolTimeout)
					macroOut := executeToolWithMemory(mCtx, a.cfg.MassiveClient, a.cfg.MemoryStore, macroSpec.name, macroSpec.args)
					mCancel()
					outputs[macroIdx] = macroOut
					if evidence != nil {
						evidence.record(macroSpec.name, macroSpec.args, macroOut)
					}
					yield3M, yield10Y = parseTreasuryYields(macroOut)
					if a.cfg.Verbose {
						fmt.Fprintf(os.Stderr, "[prefetch] %s(%v) -> %d bytes (%s)\n",
							macroSpec.name, macroSpec.args, len(macroOut), time.Since(mStart).Round(time.Millisecond))
					}
				}()

				go func() {
					defer preWg.Done()
					relIdx := 8
					relSpec := specs[relIdx]
					rStart := time.Now()
					rCtx, rCancel := context.WithTimeout(ctx, a.cfg.ToolTimeout)
					relOut := executeToolWithMemory(rCtx, a.cfg.MassiveClient, a.cfg.MemoryStore, relSpec.name, relSpec.args)
					rCancel()
					outputs[relIdx] = relOut
					if evidence != nil {
						evidence.record(relSpec.name, relSpec.args, relOut)
					}
					peers = parseTopRelatedTickers(relOut, normTicker, 5)
					if a.cfg.Verbose {
						fmt.Fprintf(os.Stderr, "[prefetch] %s(%v) -> %d bytes (%s)\n",
							relSpec.name, relSpec.args, len(relOut), time.Since(rStart).Round(time.Millisecond))
					}
				}()

				preWg.Wait()
			} else {
				// Without MassiveClient, still run get_related_tickers so outputs[8] records the expected error/status once.
				relIdx := 8
				relSpec := specs[relIdx]
				rCtx, rCancel := context.WithTimeout(ctx, a.cfg.ToolTimeout)
				relOut := executeToolWithMemory(rCtx, a.cfg.MassiveClient, a.cfg.MemoryStore, relSpec.name, relSpec.args)
				rCancel()
				outputs[relIdx] = relOut
				if evidence != nil {
					evidence.record(relSpec.name, relSpec.args, relOut)
				}
			}

			tStart := time.Now()
			toolCtx, cancel := context.WithTimeout(ctx, a.cfg.ToolTimeout)
			defer cancel()

			bundle, err := runQuantBundle(toolCtx, normTicker, 365, "quarterly", 4, yield3M, yield10Y, peers)
			var volOut, finOut, ratiosOut, valOut, optOut string
			if err != nil {
				errOut := jsonError(fmt.Sprintf("%v (ensure quant/.venv is set up per README)", err))
				volOut, finOut, ratiosOut, valOut, optOut = errOut, errOut, errOut, errOut, errOut
			} else {
				volOut = string(bundle.Volatility)
				finOut = string(bundle.Financials)
				ratiosOut = string(bundle.Ratios)
				valOut = string(bundle.Valuation)
				optOut = string(bundle.OptionsIV)
			}
			bundleOuts := []struct {
				idx int
				out string
			}{
				{3, volOut},
				{4, finOut},
				{5, ratiosOut},
				{6, valOut},
				{7, optOut},
			}
			for _, b := range bundleOuts {
				if strings.TrimSpace(b.out) == "" {
					continue
				}
				outputs[b.idx] = b.out
				if evidence != nil {
					evidence.record(specs[b.idx].name, specs[b.idx].args, b.out)
				}
			}
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[prefetch] full_quant_bundle(%s) -> vol=%dB fin=%dB ratios=%dB val=%dB opt=%dB (%s)\n",
					normTicker, len(volOut), len(finOut), len(ratiosOut), len(valOut), len(optOut), time.Since(tStart).Round(time.Millisecond))
			}
		}()

		for _, idx := range []int{0, 1, 2, 10} {
			wg.Add(1)
			go func(i int, s prefetchSpec) {
				defer wg.Done()
				tStart := time.Now()
				timeout := a.cfg.ToolTimeout
				if s.name == "get_8k_filings" && timeout > 30*time.Second {
					// Non-blocking cap so a slow SEC text endpoint never stalls the pipeline.
					timeout = 30 * time.Second
				}
				toolCtx, cancel := context.WithTimeout(ctx, timeout)
				defer cancel()

				out := executeToolWithMemory(toolCtx, a.cfg.MassiveClient, a.cfg.MemoryStore, s.name, s.args)
				if s.name == "get_current_time" {
					out = fmt.Sprintf("%s (U.S. Market Date ET: %s)", out, marketDateString(time.Now()))
				}
				if evidence != nil {
					evidence.record(s.name, s.args, out)
				}
				if a.cfg.Verbose {
					fmt.Fprintf(os.Stderr, "[prefetch] %s(%v) -> %d bytes (%s)\n",
						s.name, s.args, len(out), time.Since(tStart).Round(time.Millisecond))
				}
				outputs[i] = out
			}(idx, specs[idx])
		}
	}
	wg.Wait()
	guidanceWg.Wait()

	var sb strings.Builder
	for i, spec := range specs {
		out := strings.TrimSpace(outputs[i])
		if out == "" {
			continue
		}
		fmt.Fprintf(&sb, "- **%s**: %s\n", spec.name, out)
	}
	if strings.TrimSpace(guidanceBrief) != "" {
		fmt.Fprintf(&sb, "- **earnings_guidance_brief**: %s\n", strings.TrimSpace(guidanceBrief))
	}
	if strings.TrimSpace(capitalBrief) != "" {
		fmt.Fprintf(&sb, "- **capital_structure_brief**: %s\n", strings.TrimSpace(capitalBrief))
	}
	if a.cfg.Verbose {
		fmt.Fprintf(os.Stderr, "[prefetch] completed %d core tools in %s (%d bytes)\n",
			len(specs), time.Since(start).Round(time.Millisecond), sb.Len())
	}
	return strings.TrimSpace(sb.String())
}

type loopStats struct {
	steps      int
	inChars    int
	outChars   int
	inTok      int
	cachedTok  int
	outTok     int
	thoughtTok int
}

func (a *Agent) runToolLoop(ctx context.Context, model, thinkingLevel, systemInstruction, initialPrompt string, prevID *string, evidence *evidenceCollector, allowTools bool) (string, *string, loopStats, error) {
	return a.runToolLoopWithFormat(ctx, model, thinkingLevel, systemInstruction, initialPrompt, prevID, evidence, allowTools, nil)
}

func (a *Agent) runToolLoopWithFormat(ctx context.Context, model, thinkingLevel, systemInstruction, initialPrompt string, prevID *string, evidence *evidenceCollector, allowTools bool, responseFormat *ix.CreateModelInteractionResponseFormat) (string, *string, loopStats, error) {
	var tools []ix.Tool
	if allowTools {
		tools = toolDeclarations()
	}
	var genCfg *ix.GenerationConfig
	if strings.TrimSpace(thinkingLevel) != "" {
		genCfg = &ix.GenerationConfig{
			ThinkingLevel: ix.ThinkingLevel(thinkingLevel).ToPointer(),
		}
	}
	input := ix.NewInteractionsInput(initialPrompt)
	stats := loopStats{
		inChars: len(initialPrompt) + len(systemInstruction),
	}

	for step := 0; step < a.cfg.MaxSteps; step++ {
		stats.steps = step + 1
		resp, err := a.createInter(ctx, operations.CreateInteractionRequest{
			Body: operations.NewCreateInteractionRequestBody(ix.CreateModelInteraction{
				Model:                 ix.Model(model),
				SystemInstruction:     genai.Ptr(systemInstruction),
				Input:                 &input,
				PreviousInteractionID: prevID,
				Tools:                 tools,
				GenerationConfig:      genCfg,
				ResponseFormat:        responseFormat,
			}),
		})
		if err != nil {
			return "", prevID, stats, err
		}

		inter := resp.GetInteraction()
		if inter == nil {
			return "", prevID, stats, fmt.Errorf("empty interaction response")
		}
		prevID = inter.ID
		if inter.Usage != nil {
			if inter.Usage.TotalInputTokens != nil {
				stats.inTok += *inter.Usage.TotalInputTokens
			}
			if inter.Usage.TotalCachedTokens != nil {
				stats.cachedTok += *inter.Usage.TotalCachedTokens
			}
			if inter.Usage.TotalOutputTokens != nil {
				stats.outTok += *inter.Usage.TotalOutputTokens
			}
			if inter.Usage.TotalThoughtTokens != nil {
				stats.thoughtTok += *inter.Usage.TotalThoughtTokens
			}
		}

		if len(inter.Errors) > 0 {
			errMsg := formatInteractionErrors(inter.Errors)
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[agent] interaction errors from model=%s status=%v steps=%d: %s\n",
					model, inter.Status, len(inter.Steps), errMsg)
			}
			return "", prevID, stats, fmt.Errorf("model %s interaction error (status=%v): %s", model, inter.Status, errMsg)
		}

		var calls []*ix.FunctionCallStep
		if allowTools {
			for _, s := range inter.Steps {
				if call := s.FunctionCallStep; call != nil {
					calls = append(calls, call)
				}
			}
		}

		if len(calls) == 0 {
			text := inter.GetOutputText()
			if text == nil || strings.TrimSpace(*text) == "" {
				inter.PopulateOutputProperties()
				text = inter.GetOutputText()
			}
			if text != nil && strings.TrimSpace(*text) != "" {
				stats.outChars += len(*text)
				return *text, prevID, stats, nil
			}
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[agent] empty output from model=%s status=%v steps=%d errors=%v\n",
					model, inter.Status, len(inter.Steps), formatInteractionErrors(inter.Errors))
			}
			return "", prevID, stats, fmt.Errorf("model %s returned empty text response (status=%v, steps=%d)", model, inter.Status, len(inter.Steps))
		}

		results, toolOutChars := a.executeToolCalls(ctx, calls, evidence)
		stats.inChars += toolOutChars
		input = ix.NewInteractionsInput(results)
	}

	return "", prevID, stats, fmt.Errorf("exceeded max steps (%d)", a.cfg.MaxSteps)
}

func (a *Agent) executeToolCalls(ctx context.Context, calls []*ix.FunctionCallStep, evidence *evidenceCollector) ([]ix.Step, int) {
	results := make([]ix.Step, len(calls))
	outSizes := make([]int, len(calls))
	var wg sync.WaitGroup

	for i, call := range calls {
		wg.Add(1)
		go func(idx int, fc *ix.FunctionCallStep) {
			defer wg.Done()
			start := time.Now()
			toolCtx, cancel := context.WithTimeout(ctx, a.cfg.ToolTimeout)
			defer cancel()

			out := executeToolWithMemory(toolCtx, a.cfg.MassiveClient, a.cfg.MemoryStore, fc.Name, fc.Arguments)
			outSizes[idx] = len(out)
			if evidence != nil {
				evidence.record(fc.Name, fc.Arguments, out)
			}
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[tool] %s(%v) -> %d bytes (%s)\n",
					fc.Name, fc.Arguments, len(out), time.Since(start).Round(time.Millisecond))
			}
			results[idx] = ix.NewStep(ix.FunctionResultStep{
				CallID: fc.ID,
				Name:   genai.Ptr(fc.Name),
				Result: ix.NewFunctionResultStepResultUnion(out),
			})
		}(i, call)
	}

	wg.Wait()
	totalBytes := 0
	for _, n := range outSizes {
		totalBytes += n
	}
	return results, totalBytes
}

func (a *Agent) persistMemory(
	ticker, report string,
	lessons []string,
	hadRealGap bool,
	appliedLessonIDs []string,
	ledger EvidenceLedger,
	benchTicker string,
	benchPrice float64,
) {
	if a.cfg.MemoryStore == nil || strings.TrimSpace(report) == "" {
		return
	}

	var episodeID string
	snap := ExtractThesisSnapshot(ticker, report)
	if snap.Price <= 0 && ledger.LatestPrice > 0 {
		snap.Price = ledger.LatestPrice
	}
	epTicker := normalizeTicker(snap.Ticker)
	if epTicker == "" {
		epTicker = ticker
	}
	if epTicker != "" && snap.Rating != "" {
		saved, err := a.cfg.MemoryStore.RecordEpisode(Episode{
			Ticker:           epTicker,
			Timestamp:        time.Now().UTC(),
			Rating:           snap.Rating,
			Conviction:       snap.Conviction,
			PriceAtAnalysis:  snap.Price,
			ThesisSummary:    snap.ThesisSummary,
			Sector:           snap.Sector,
			Tags:             snap.Tags,
			RelatedTickers:   ledger.RelatedTickers,
			Catalysts:        snap.Catalysts,
			RiskTriggers:     snap.RiskTriggers,
			BenchmarkTicker:  benchTicker,
			BenchmarkPriceAt: benchPrice,
			AnnualizedVolAt:  ledger.AnnualizedVolPct,
			AppliedLessonIDs: appliedLessonIDs,
		})
		if err != nil {
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[memory] failed to record episode: %v\n", err)
			}
		} else {
			episodeID = saved.ID
			if a.cfg.Verbose {
				fmt.Fprintf(os.Stderr, "[memory] recorded episode %s (%s %s @ %.2f)\n",
					saved.ID, saved.Ticker, saved.Rating, saved.PriceAtAnalysis)
			}
		}
	}

	// Echo Gap guard: only persist unverified self-critique lessons when a real
	// rubric, evidence, or adversarial gap was caught, and cap confidence at 0.40.
	if !hadRealGap {
		return
	}

	scope := "global"
	if epTicker != "" {
		scope = epTicker
	}
	for _, rule := range lessons {
		trimmed := strings.TrimSpace(rule)
		if trimmed == "" {
			continue
		}
		if _, err := a.cfg.MemoryStore.AddLesson(ProceduralLesson{
			Scope:           scope,
			Rule:            trimmed,
			Rationale:       "Distilled from verified rubric/evidence gap during self-reflection",
			SourceEpisodeID: episodeID,
			Source:          "critique",
			Confidence:      0.40,
			CreatedAt:       time.Now().UTC(),
		}); err != nil && a.cfg.Verbose {
			fmt.Fprintf(os.Stderr, "[memory] failed to save lesson: %v\n", err)
		}
	}
}

func buildRevisionInstructions(rubric RubricResult, critique CritiqueResult) string {
	var parts []string
	if len(critique.EvidenceMismatches) > 0 {
		parts = append(parts, "Evidence mismatches to fix:\n- "+strings.Join(critique.EvidenceMismatches, "\n- "))
	}
	if len(critique.AdversarialRisks) > 0 {
		parts = append(parts, "Adversarial risks to address:\n- "+strings.Join(critique.AdversarialRisks, "\n- "))
	}
	if rev := strings.TrimSpace(critique.RevisionInstructions); rev != "" {
		parts = append(parts, rev)
	}
	if len(parts) == 0 {
		return rubricRevisionPrompt(rubric)
	}
	return strings.Join(parts, "\n\n")
}

func rubricRevisionPrompt(r RubricResult) string {
	if len(r.MissingItems) == 0 {
		return r.Summary
	}
	return fmt.Sprintf("Missing or incomplete rubric items: %s.\n%s", strings.Join(r.MissingItems, "; "), r.Summary)
}

type evidenceCollector struct {
	mu           sync.Mutex
	targetTicker string
	ledger       EvidenceLedger
}

func (e *evidenceCollector) snapshot() EvidenceLedger {
	e.mu.Lock()
	defer e.mu.Unlock()
	cp := e.ledger
	if len(e.ledger.Entries) > 0 {
		cp.Entries = append([]string(nil), e.ledger.Entries...)
	}
	if len(e.ledger.RelatedTickers) > 0 {
		cp.RelatedTickers = append([]string(nil), e.ledger.RelatedTickers...)
	}
	return cp
}

func (e *evidenceCollector) benchmarkPrice() (string, float64) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ledger.BenchmarkPrice > 0 {
		bt := e.ledger.BenchmarkTicker
		if bt == "" {
			bt = "SPY"
		}
		return bt, e.ledger.BenchmarkPrice
	}
	return "", 0
}

func (e *evidenceCollector) isTargetTicker(argTicker string) bool {
	if e.targetTicker == "" {
		return true
	}
	t := normalizeTicker(argTicker)
	return t == "" || t == e.targetTicker
}

func (e *evidenceCollector) record(toolName string, args map[string]any, output string) {
	if toolName == "get_current_time" {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()

	argTicker := strArg(args, "ticker")
	matchesTarget := e.isTargetTicker(argTicker)

	switch toolName {
	case "analyze_price_volatility":
		var vol volatilityReport
		var volExtra struct {
			BetaSPY         *float64           `json:"beta_spy"`
			RiskFreeRatePct *float64           `json:"risk_free_rate_pct"`
			HMMRegimeProbs  map[string]float64 `json:"hmm_regime_probs"`
			VaR95DailyPct       *float64           `json:"var_95_daily_pct"`
			CVaR95DailyPct      *float64           `json:"cvar_95_daily_pct"`
			VaR99DailyPct       *float64           `json:"var_99_daily_pct"`
			CVaR99DailyPct      *float64           `json:"cvar_99_daily_pct"`
			TailRiskMethod      string             `json:"tail_risk_method"`
			GarchNu             *float64           `json:"garch_nu"`
			GarchModelType      string             `json:"garch_model_type"`
			GarchGamma          *float64           `json:"garch_gamma"`
			VaR95_5DFHSPct      *float64           `json:"var_95_5d_fhs_pct"`
			CVaR95_5DFHSPct     *float64           `json:"cvar_95_5d_fhs_pct"`
			FHSDiagnosticsOK    *bool              `json:"fhs_diagnostics_ok"`
			FHSThin99Tail       *bool              `json:"fhs_thin_99_tail"`
			VaR99EVTPct         *float64           `json:"var_99_evt_pct"`
			CVaR99EVTPct        *float64           `json:"cvar_99_evt_pct"`
			FHSBadTicksRemoved  *int               `json:"fhs_bad_ticks_removed"`
			FHSStaleBarsRemoved *int               `json:"fhs_stale_bars_removed"`
			ReturnsPct      *struct {
				OneWeek    *float64 `json:"one_week_pct"`
				OneMonth   *float64 `json:"one_month_pct"`
				ThreeMonth *float64 `json:"three_month_pct"`
				SixMonth   *float64 `json:"six_month_pct"`
				OneYear    *float64 `json:"one_year_pct"`
			} `json:"returns_pct"`
		}
		if err := json.Unmarshal([]byte(output), &vol); err == nil && vol.LatestClose > 0 {
			_ = json.Unmarshal([]byte(output), &volExtra)
			var annVol float64
			switch {
			case vol.AnnualizedVol20DPct != nil && *vol.AnnualizedVol20DPct > 0:
				annVol = *vol.AnnualizedVol20DPct
			case vol.AnnualizedVol60DPct != nil && *vol.AnnualizedVol60DPct > 0:
				annVol = *vol.AnnualizedVol60DPct
			case vol.AnnualizedVolFullPct != nil && *vol.AnnualizedVolFullPct > 0:
				annVol = *vol.AnnualizedVolFullPct
			}
			if e.isTargetTicker(vol.Ticker) {
				e.ledger.LatestPrice = vol.LatestClose
				if annVol > 0 {
					e.ledger.AnnualizedVolPct = annVol
				}
				if vol.BenchmarkClose != nil && *vol.BenchmarkClose > 0 {
					e.ledger.BenchmarkPrice = *vol.BenchmarkClose
					if strings.TrimSpace(vol.BenchmarkTicker) != "" {
						e.ledger.BenchmarkTicker = normalizeTicker(vol.BenchmarkTicker)
					} else {
						e.ledger.BenchmarkTicker = "SPY"
					}
				}
				if vol.HMMRegime != "" {
					e.ledger.HMMRegime = vol.HMMRegime
					if prob, ok := volExtra.HMMRegimeProbs[vol.HMMRegime]; ok {
						pct := math.Round(prob*10000) / 100
						e.ledger.HMMRegimeProbPct = &pct
					}
				}
			}
			regime := vol.VolatilityRegime
			var hmmNote string
			if vol.HMMRegime != "" {
				if prob, ok := volExtra.HMMRegimeProbs[vol.HMMRegime]; ok {
					hmmNote = fmt.Sprintf(", hmm_rel=%s (hmm_prob=%.2f%%)", vol.HMMRegime, prob*100.0)
				} else {
					hmmNote = fmt.Sprintf(", hmm_rel=%s", vol.HMMRegime)
				}
			}
			var garchNote string
			if vol.GarchVolAnnualizedPct != nil && *vol.GarchVolAnnualizedPct > 0 {
				garchNote = fmt.Sprintf(", garch_vol=%.2f%%", *vol.GarchVolAnnualizedPct)
			}
			var betaNote string
			if volExtra.BetaSPY != nil {
				betaNote = fmt.Sprintf(", 1y_beta=%.2f (vs SPY)", *volExtra.BetaSPY)
			}
			if volExtra.RiskFreeRatePct != nil {
				betaNote += fmt.Sprintf(", rf_3m_tbill=%.2f%%", *volExtra.RiskFreeRatePct)
			}
			var vpNote string
			if vol.VolumeProfile != nil && vol.VolumeProfile.POC > 0 {
				vp := vol.VolumeProfile
				sup := "none"
				if vp.NearestSupport != nil {
					sup = fmt.Sprintf("%.2f", *vp.NearestSupport)
				}
				res := "none"
				if vp.NearestResistance != nil {
					res = fmt.Sprintf("%.2f", *vp.NearestResistance)
				}
				vpNote = fmt.Sprintf(", vp_poc=%.2f, vp_va=%.2f-%.2f, sup=%s, res=%s",
					vp.POC, vp.VAL, vp.VAH, sup, res)
			}
			var retNote string
			if r := volExtra.ReturnsPct; r != nil {
				var rParts []string
				if r.OneWeek != nil {
					rParts = append(rParts, fmt.Sprintf("1w=%.2f%%", *r.OneWeek))
				}
				if r.OneMonth != nil {
					rParts = append(rParts, fmt.Sprintf("1m=%.2f%%", *r.OneMonth))
				}
				if r.ThreeMonth != nil {
					rParts = append(rParts, fmt.Sprintf("3m=%.2f%%", *r.ThreeMonth))
				}
				if r.SixMonth != nil {
					rParts = append(rParts, fmt.Sprintf("6m=%.2f%%", *r.SixMonth))
				}
				if r.OneYear != nil {
					rParts = append(rParts, fmt.Sprintf("1y=%.2f%%", *r.OneYear))
				}
				if len(rParts) > 0 {
					retNote = fmt.Sprintf(", returns_pct=[%s]", strings.Join(rParts, ", "))
				}
			}
			var tailNote string
			if volExtra.VaR95DailyPct != nil && volExtra.CVaR95DailyPct != nil {
				if volExtra.TailRiskMethod != "" {
					tailNote = fmt.Sprintf(", var95=%.2f%%, cvar95=%.2f%% (%s)", *volExtra.VaR95DailyPct, *volExtra.CVaR95DailyPct, volExtra.TailRiskMethod)
				} else {
					tailNote = fmt.Sprintf(", var95=%.2f%%, cvar95=%.2f%%", *volExtra.VaR95DailyPct, *volExtra.CVaR95DailyPct)
				}
			}
			if volExtra.GarchModelType != "" {
				tailNote += fmt.Sprintf(", garch_model=%s", volExtra.GarchModelType)
			}
			if volExtra.GarchGamma != nil {
				tailNote += fmt.Sprintf(", garch_gamma=%.4f", *volExtra.GarchGamma)
			}
			if volExtra.GarchNu != nil && *volExtra.GarchNu > 0 {
				tailNote += fmt.Sprintf(", garch_nu=%.2f", *volExtra.GarchNu)
			}
			if volExtra.VaR95_5DFHSPct != nil && volExtra.CVaR95_5DFHSPct != nil {
				tailNote += fmt.Sprintf(", var95_5d=%.2f%%, cvar95_5d=%.2f%%", *volExtra.VaR95_5DFHSPct, *volExtra.CVaR95_5DFHSPct)
			}
			if volExtra.VaR99EVTPct != nil && volExtra.CVaR99EVTPct != nil {
				tailNote += fmt.Sprintf(", var99_evt=%.2f%%, cvar99_evt=%.2f%%", *volExtra.VaR99EVTPct, *volExtra.CVaR99EVTPct)
			}
			if volExtra.FHSDiagnosticsOK != nil {
				tailNote += fmt.Sprintf(", fhs_diag_ok=%t", *volExtra.FHSDiagnosticsOK)
			}
			if volExtra.FHSThin99Tail != nil && *volExtra.FHSThin99Tail {
				tailNote += ", thin_99_tail=true"
			}
			badTicks := 0
			if volExtra.FHSBadTicksRemoved != nil {
				badTicks = *volExtra.FHSBadTicksRemoved
			}
			staleBars := 0
			if volExtra.FHSStaleBarsRemoved != nil {
				staleBars = *volExtra.FHSStaleBarsRemoved
			}
			if badTicks > 0 || staleBars > 0 {
				tailNote += fmt.Sprintf(", fhs_hygiene=[bad_ticks=%d, stale_bars=%d]", badTicks, staleBars)
			}
			e.appendEntryLocked(fmt.Sprintf("%s(%s): close=%.2f, vol_pct=%.2f%%%s%s%s%s, max_dd=%.2f%%, regime=%s%s%s, trend=%s",
				toolName, vol.Ticker, vol.LatestClose, annVol, garchNote, tailNote, betaNote, retNote, vol.MaxDrawdownPct, regime, hmmNote, vpNote, vol.TrendSignal))
			return
		}
	case "get_stock_snapshot":
		if matchesTarget {
			var snap struct {
				Ticker *struct {
					Day *struct {
						C float64 `json:"c"`
					} `json:"day"`
					PrevDay *struct {
						C float64 `json:"c"`
					} `json:"prevDay"`
				} `json:"ticker"`
				Results []struct {
					C float64 `json:"c"`
				} `json:"results"`
			}
			if err := json.Unmarshal([]byte(output), &snap); err == nil {
				var price float64
				if snap.Ticker != nil {
					if snap.Ticker.Day != nil && snap.Ticker.Day.C > 0 {
						price = snap.Ticker.Day.C
					} else if snap.Ticker.PrevDay != nil && snap.Ticker.PrevDay.C > 0 {
						price = snap.Ticker.PrevDay.C
					}
				} else if len(snap.Results) > 0 && snap.Results[0].C > 0 {
					price = snap.Results[0].C
				}
				if price > 0 && e.ledger.LatestPrice == 0 {
					e.ledger.LatestPrice = price
				}
			}
		}
	case "get_ticker_overview":
		if matchesTarget {
			var ov struct {
				Results *struct {
					MarketCap float64 `json:"market_cap"`
				} `json:"results"`
			}
			if err := json.Unmarshal([]byte(output), &ov); err == nil && ov.Results != nil && ov.Results.MarketCap > 0 {
				if e.ledger.MarketCap == 0 {
					e.ledger.MarketCap = ov.Results.MarketCap
				}
			}
		}
	case "guidance_brief", "capital_structure_brief":
		if matchesTarget {
			lines := strings.Split(strings.TrimSpace(output), "\n")
			var compactLines []string
			for _, l := range lines {
				l = strings.TrimSpace(l)
				if l != "" {
					compactLines = append(compactLines, l)
				}
				if len(compactLines) >= 6 {
					break
				}
			}
			e.ledger.Entries = append(e.ledger.Entries, fmt.Sprintf("%s: %s", toolName, strings.Join(compactLines, " | ")))
		}
	case "get_related_tickers":
		if matchesTarget {
			var rel struct {
				Results []struct {
					Ticker string `json:"ticker"`
				} `json:"results"`
			}
			if err := json.Unmarshal([]byte(output), &rel); err == nil && len(rel.Results) > 0 {
				seen := make(map[string]struct{}, len(e.ledger.RelatedTickers))
				for _, rt := range e.ledger.RelatedTickers {
					seen[rt] = struct{}{}
				}
				for _, item := range rel.Results {
					nt := normalizeTicker(item.Ticker)
					if nt == "" || nt == e.targetTicker {
						continue
					}
					if _, ok := seen[nt]; !ok {
						seen[nt] = struct{}{}
						e.ledger.RelatedTickers = append(e.ledger.RelatedTickers, nt)
					}
				}
			}
		}
	case "get_valuation_analysis":
		va := parseValuationAnchors(output)
		valTicker := va.ticker
		if valTicker == "" {
			valTicker = argTicker
		}
		if e.isTargetTicker(valTicker) {
			if va.marketCap != nil && *va.marketCap > 0 {
				e.ledger.MarketCap = *va.marketCap
			}
			if va.enterpriseValue != nil && *va.enterpriseValue > 0 {
				e.ledger.EnterpriseValue = *va.enterpriseValue
			}
			if va.wacc != nil {
				e.ledger.WACCPct = va.wacc
			}
			if va.revCAGR != nil {
				e.ledger.ReverseDCFImpliedCAGRPct = va.revCAGR
			} else if va.revCAGR10Y != nil {
				e.ledger.ReverseDCFImpliedCAGRPct = va.revCAGR10Y
			}
			if va.dcfBase != nil {
				e.ledger.DCFBaseValue = va.dcfBase
			}
		}
		if va.wacc != nil || va.revCAGR != nil || va.revCAGR10Y != nil || va.dcfBase != nil || va.tg0 != nil || va.tg15 != nil || va.tg25 != nil || va.gaapPE != nil || va.peStatus != "" || va.gaapEVEBITDA != nil || va.proFormaEVEBITDA != nil || va.isFinancialSector || va.gaapTTMPretaxMargin != nil || va.priceToSales != nil || va.priceToBook != nil || va.priceToTangibleBook != nil || (va.netCash != nil && *va.netCash > 0) || va.enterpriseValue != nil || va.alignedPeersSummary != "" || va.peerRowsSummary != "" || (va.gaapTTMNetIncome != nil && *va.gaapTTMNetIncome <= 1e-6) || (va.financialCurrency != "" && va.tradingCurrency != "" && va.financialCurrency != va.tradingCurrency) || va.earningsDistortionFlag || va.roeDistorted || va.capexCycleFlag || va.ttmStockIssuance != nil || va.activeEquityDilutionFlag || va.lastQCapex != nil || len(va.quarterlyNonOpGaps) > 0 || va.preferredStockBS != nil || va.commonAPIC4QDelta != nil || va.grossCommonAPIC4QDelta != nil || va.equityIssuanceAuditWarning || va.commonIssuanceTruncated || va.issuanceFeedIncomplete || len(va.zeroBuybackQuarters) > 0 {
			var extras []string
			if !va.isFinancialSector && va.enterpriseValue != nil && *va.enterpriseValue > 0 {
				extras = append(extras, fmt.Sprintf("ev=%s", fmtTrillionOrBillion(*va.enterpriseValue)))
			}
			if va.currentPrice != nil && *va.currentPrice > 0 && va.forwardPE != nil && *va.forwardPE > 0 {
				extras = append(extras, fmt.Sprintf("implied_fwd_eps=$%.2f", *va.currentPrice / *va.forwardPE))
			}
			if va.betaBlume != nil {
				extras = append(extras, fmt.Sprintf("5y_blume_beta=%.2f", *va.betaBlume))
			}
			if va.rf10YTreasury != nil {
				extras = append(extras, fmt.Sprintf("rf_10y_treasury=%.2f%%", *va.rf10YTreasury))
			}
			if va.financialCurrency != "" && va.tradingCurrency != "" && va.financialCurrency != va.tradingCurrency {
				rate := 1.0
				if va.fxRateApplied != nil {
					rate = *va.fxRateApplied
				}
				extras = append(extras, fmt.Sprintf("fx=%s->%s (rate=%.4f; valuation normalized to %s, raw quarterly statements in %s)",
					va.financialCurrency, va.tradingCurrency, rate, va.tradingCurrency, va.financialCurrency))
			}
			if va.isFinancialSector {
				extras = append(extras, "sector=FinancialServices (EV/NetCash suppressed)")
			}
			if va.earningsDistortionFlag {
				if va.earningsDistortionReason != "" {
					extras = append(extras, fmt.Sprintf("earnings_distortion=TRUE (%s)", va.earningsDistortionReason))
				} else {
					extras = append(extras, "earnings_distortion=TRUE")
				}
			}
			if va.roeDistorted {
				extras = append(extras, "roe_distorted=TRUE")
			}
			if va.capexCycleFlag {
				normVal := firstFloatPtr(va.twoStageCapexDCFBase, va.normalizedCapexDCFBase)
				capexNote := fmt.Sprintf("capex_cycle=TRUE (capex/rev=%s%%, two_stage_capex_dcf_base=$%s",
					formatOptFloat(va.capexToRevenuePct), formatOptFloat(normVal))
				if va.twoStageCapexAssumptions != "" {
					capexNote += "; " + va.twoStageCapexAssumptions
				}
				capexNote += ")"
				extras = append(extras, capexNote)
			}
			if va.dcf10YFadeBase != nil {
				fadeNote := fmt.Sprintf("dcf_10y_fade_base=$%s", formatOptFloat(va.dcf10YFadeBase))
				if va.dcf10YFadeAssumptions != "" {
					fadeNote += " (" + va.dcf10YFadeAssumptions + ")"
				}
				extras = append(extras, fadeNote)
			}
			if va.liquidityCompositionWarning && !va.isFinancialSector {
				ce := "n/a"
				if va.cashAndEquivalents != nil {
					ce = formatUSDCompact(*va.cashAndEquivalents)
				}
				sti := "n/a"
				if va.shortTermInvestments != nil {
					sti = formatUSDCompact(*va.shortTermInvestments)
				}
				pcnd := "n/a"
				if va.pureCashNetDebt != nil {
					pcnd = formatUSDCompact(*va.pureCashNetDebt)
				}
				extras = append(extras, fmt.Sprintf("liquidity_split: cash_equiv=%s vs st_inv=%s (%s%% of cash); pure_cash_net_debt=%s",
					ce, sti, formatOptFloat(va.stInvestmentsPctOfCash), pcnd))
			}
			if va.tg0 != nil {
				extras = append(extras, fmt.Sprintf("tg0=$%.2f", *va.tg0))
			}
			if va.tg15 != nil {
				extras = append(extras, fmt.Sprintf("tg1.5=$%.2f", *va.tg15))
			}
			if va.tg25 != nil {
				extras = append(extras, fmt.Sprintf("tg2.5=$%.2f", *va.tg25))
			}
			if !va.isFinancialSector && va.netCash != nil && *va.netCash > 0 {
				nd := -*va.netCash
				if va.netDebt != nil {
					nd = *va.netDebt
				}
				extras = append(extras, fmt.Sprintf("net_cash=+%s (net_debt=%s)", formatUSDCompact(*va.netCash), formatUSDCompact(nd)))
			}
			if va.gaapTTMPretaxMargin != nil {
				extras = append(extras, fmt.Sprintf("gaap_pretax_margin=%.2f%%", *va.gaapTTMPretaxMargin))
			}
			if va.yfInfoEVSales != nil {
				extras = append(extras, fmt.Sprintf("yf_info_ev_sales=%.2fx", *va.yfInfoEVSales))
			}
			if va.gaapFCFToNIPct != nil || va.sbcAdjFCFToNIPct != nil {
				extras = append(extras, fmt.Sprintf("fcf_conv: gaap=%s%%, sbc_adj=%s%%",
					formatOptFloat(va.gaapFCFToNIPct), formatOptFloat(va.sbcAdjFCFToNIPct)))
			}
			if va.epsFeedAnomalyFlag {
				epsNote := "eps_feed_anomaly=TRUE"
				if va.reconciledTTMEPS != nil {
					epsNote += fmt.Sprintf(" (reconciled_ttm_eps=$%.2f", *va.reconciledTTMEPS)
					if va.epsFeedAnomalyNote != "" {
						epsNote += "; " + va.epsFeedAnomalyNote
					}
					epsNote += ")"
				} else if va.epsFeedAnomalyNote != "" {
					epsNote += " (" + va.epsFeedAnomalyNote + ")"
				}
				extras = append(extras, epsNote)
			}
			if va.peStatus != "" && va.gaapPE == nil {
				extras = append(extras, fmt.Sprintf("gaap_pe=%s", va.peStatus))
			} else if va.gaapTTMNetIncome != nil && *va.gaapTTMNetIncome <= 1e-6 {
				extras = append(extras, "gaap_pe=N/A (negative or near-zero TTM GAAP net income)")
			} else if va.gaapPE != nil {
				extras = append(extras, fmt.Sprintf("gaap_pe=%.2f", *va.gaapPE))
			}
			if va.priceToSales != nil {
				extras = append(extras, fmt.Sprintf("p_s=%.2fx", *va.priceToSales))
			}
			if va.priceToBook != nil {
				extras = append(extras, fmt.Sprintf("p_b=%.2fx", *va.priceToBook))
			}
			if va.priceToTangibleBook != nil {
				extras = append(extras, fmt.Sprintf("p_tbv=%.2fx", *va.priceToTangibleBook))
			}
			if !va.isFinancialSector {
				if va.gaapEVEBITDA != nil {
					extras = append(extras, fmt.Sprintf("gaap_ev_ebitda=%.2fx", *va.gaapEVEBITDA))
				}
				if va.proFormaEVEBITDA != nil {
					extras = append(extras, fmt.Sprintf("pro_forma_ev_ebitda=%.2fx", *va.proFormaEVEBITDA))
				}
			}
			if va.revCAGR != nil {
				extras = append(extras, fmt.Sprintf("rev_dcf_cagr=%.2f%%", *va.revCAGR))
			} else if va.revCAGR10Y != nil {
				extras = append(extras, fmt.Sprintf("rev_dcf_10y=%.2f%%", *va.revCAGR10Y))
			} else {
				extras = append(extras, "rev_dcf_cagr=n/a")
			}
			if va.lastQCapex != nil {
				capexRun := fmt.Sprintf("last_q_capex=%s", formatUSDCompact(*va.lastQCapex))
				if va.qoqCapexGrowthPct != nil {
					sign := ""
					if *va.qoqCapexGrowthPct > 0 {
						sign = "+"
					}
					capexRun += fmt.Sprintf(" (%s%.1f%% QoQ)", sign, *va.qoqCapexGrowthPct)
				}
				extras = append(extras, capexRun)
			}
			if len(va.quarterlyNonOpGaps) > 0 {
				var swings []string
				for _, g := range va.quarterlyNonOpGaps {
					if g.NonOpGap == nil {
						continue
					}
					valStr := formatUSDCompact(*g.NonOpGap)
					if *g.NonOpGap > 0 {
						valStr = "+" + valStr
					}
					swings = append(swings, fmt.Sprintf("%s:%s", g.Period, valStr))
				}
				if len(swings) > 0 {
					extras = append(extras, "non_op_swings: "+strings.Join(swings, ", "))
				}
			}
			if va.ttmStockIssuance != nil || va.ttmStockRepurchase != nil || va.netEquityIssuance != nil || va.ttmDebtIssuance != nil || va.activeEquityDilutionFlag {
				issued := "$0"
				if va.ttmStockIssuance != nil {
					issued = formatUSDCompact(*va.ttmStockIssuance)
				}
				var issuedBreakdown string
				if va.ttmCommonIssuance != nil || va.ttmPreferredIssuance != nil {
					cStr := "$0"
					if va.ttmCommonIssuance != nil {
						cStr = formatUSDCompact(*va.ttmCommonIssuance)
					}
					pStr := "$0"
					if va.ttmPreferredIssuance != nil {
						pStr = formatUSDCompact(*va.ttmPreferredIssuance)
					}
					issuedBreakdown = fmt.Sprintf(" (common=%s, pref=%s)", cStr, pStr)
				}
				repurch := "$0"
				if va.ttmStockRepurchase != nil {
					repurch = formatUSDCompact(*va.ttmStockRepurchase)
				}
				netDil := "$0"
				if va.netEquityIssuance != nil {
					netDil = formatUSDCompact(*va.netEquityIssuance)
				}
				debtIss := "$0"
				if va.ttmDebtIssuance != nil {
					debtIss = formatUSDCompact(*va.ttmDebtIssuance)
				}
				issuedLabel := "issued"
				if va.issuanceFeedIncomplete {
					issuedLabel = "PARTIAL_CF_SUBTOTAL"
				}
				eqNote := fmt.Sprintf("equity_issuance: %s=%s%s, repurchased=%s, net_dilution=%s, debt_issued=%s",
					issuedLabel, issued, issuedBreakdown, repurch, netDil, debtIss)
				if va.issuanceFeedIncomplete {
					eqNote += " [ISSUANCE_FEED_INCOMPLETE]"
				}
				if va.activeEquityDilutionFlag {
					eqNote += " [ACTIVE_DILUTION]"
				}
				extras = append(extras, eqNote)
			}
			if va.preferredStockBS != nil || va.preferredStockBS4QDelta != nil || va.commonAPIC4QDelta != nil || va.grossCommonAPIC4QDelta != nil || va.equityIssuanceAuditWarning || va.commonIssuanceTruncated || va.issuanceFeedIncomplete {
				var parts []string
				if va.preferredStockBS != nil {
					p := fmt.Sprintf("bs_pref=%s", formatUSDCompact(*va.preferredStockBS))
					if va.preferredStockBS4QDelta != nil {
						p += fmt.Sprintf(" (+%s 4Q)", formatUSDCompact(*va.preferredStockBS4QDelta))
					}
					if va.preferredIssuanceSource != "" {
						p += fmt.Sprintf(" [src=%s]", va.preferredIssuanceSource)
					}
					parts = append(parts, p)
				}
				if va.grossCommonAPIC4QDelta != nil {
					p := fmt.Sprintf("gross_apic_4q_delta=%s", formatUSDCompact(*va.grossCommonAPIC4QDelta))
					if va.commonAPIC4QDeltaExSBC != nil {
						p += fmt.Sprintf(" (ex_sbc=%s)", formatUSDCompact(*va.commonAPIC4QDeltaExSBC))
					}
					parts = append(parts, p)
				} else if va.commonAPIC4QDelta != nil {
					parts = append(parts, fmt.Sprintf("apic_4q_delta=%s", formatUSDCompact(*va.commonAPIC4QDelta)))
				}
				if va.commonIssuanceTruncated {
					parts = append(parts, fmt.Sprintf("common_issuance_truncated=TRUE (nonzero_qs=%d)", va.commonIssuanceNonzeroQs))
				}
				note := strings.Join(parts, ", ")
				if va.commonIssuanceAuditNote != "" {
					note += fmt.Sprintf(" [%s]", va.commonIssuanceAuditNote)
				} else if va.equityIssuanceAuditWarning {
					note += " [VERIFY_FULL_YTD_EQUITY_ISSUANCE_IN_10Q_8K]"
				}
				extras = append(extras, strings.TrimSpace(note))
			}
			if len(va.zeroBuybackQuarters) > 0 {
				extras = append(extras, fmt.Sprintf("zero_buyback_qs=[%s]", strings.Join(va.zeroBuybackQuarters, ", ")))
			}
			if va.alignedPeersSummary != "" {
				if len(va.alignedPeersList) > 0 {
					extras = append(extras, fmt.Sprintf("aligned_peers(%s)=[%s]", strings.Join(va.alignedPeersList, ","), va.alignedPeersSummary))
				} else {
					extras = append(extras, fmt.Sprintf("aligned_peers=[%s]", va.alignedPeersSummary))
				}
			}
			if va.peerRowsSummary != "" {
				extras = append(extras, fmt.Sprintf("peer_rows: %s", va.peerRowsSummary))
			}
			e.appendEntryLocked(fmt.Sprintf("%s(%s): wacc=%s%%, dcf_base=$%s, %s",
				toolName, normalizeTicker(valTicker), formatOptFloat(va.wacc), formatOptFloat(va.dcfBase), strings.Join(extras, ", ")))
			return
		}
	case "get_options_iv":
		var opt struct {
			Ticker                string   `json:"ticker"`
			Available             *bool    `json:"available"`
			ATMIVPct              *float64 `json:"atm_iv_pct"`
			IVToGarchRatio        *float64 `json:"iv_to_garch_ratio"`
			IVRegime              string   `json:"iv_regime"`
			SuggestedStrategy      string   `json:"suggested_strategy"`
			PreferWideCollar       bool     `json:"prefer_wide_collar"`
			CollarSuppressedReason string   `json:"collar_suppressed_reason"`
			ImpliedMovePct        *float64 `json:"implied_move_pct"`
			PutCallSkewPct        *float64 `json:"put_call_skew_pct"`
			PutCallSkewUnit       string   `json:"put_call_skew_unit"`
			PutCallSkewDefinition string   `json:"put_call_skew_definition"`
			OTMPutIVPct           *float64 `json:"otm_put_iv_pct"`
			OTMCallIVPct          *float64 `json:"otm_call_iv_pct"`
			SkewDirection         string   `json:"skew_direction"`
			PutCallOIRatio        *float64 `json:"put_call_oi_ratio"`
			SuggestedCollar *struct {
				Expiry           string   `json:"expiry"`
				DTE              *int     `json:"dte"`
				PutStrike        *float64 `json:"put_strike"`
				PutMid           *float64 `json:"put_mid"`
				PutAsk           *float64 `json:"put_ask"`
				PutPriceUsed     *float64 `json:"put_price_used"`
				CallStrike       *float64 `json:"call_strike"`
				CallMid          *float64 `json:"call_mid"`
				CallBid          *float64 `json:"call_bid"`
				CallPriceUsed    *float64 `json:"call_price_used"`
				PricingBasis     string   `json:"pricing_basis"`
				WideCallStrike   *float64 `json:"wide_call_strike"`
				NetCost          *float64 `json:"net_cost"`
				NaturalNetCost   *float64 `json:"natural_net_cost"`
				DownsideFloorPct *float64 `json:"downside_floor_pct"`
				UpsideCapPct     *float64 `json:"upside_cap_pct"`
			} `json:"suggested_collar"`
			SuggestedWideCollar *struct {
				Expiry           string   `json:"expiry"`
				DTE              *int     `json:"dte"`
				PutStrike        *float64 `json:"put_strike"`
				PutMid           *float64 `json:"put_mid"`
				PutAsk           *float64 `json:"put_ask"`
				PutPriceUsed     *float64 `json:"put_price_used"`
				CallStrike       *float64 `json:"call_strike"`
				CallMid          *float64 `json:"call_mid"`
				CallBid          *float64 `json:"call_bid"`
				CallPriceUsed    *float64 `json:"call_price_used"`
				PricingBasis     string   `json:"pricing_basis"`
				NetCost          *float64 `json:"net_cost"`
				NaturalNetCost   *float64 `json:"natural_net_cost"`
				DownsideFloorPct *float64 `json:"downside_floor_pct"`
				UpsideCapPct     *float64 `json:"upside_cap_pct"`
			} `json:"suggested_wide_collar"`
			GEXProfile *struct {
				TotalNetGEXM     *float64 `json:"total_net_gex_m"`
				GammaRegime      string   `json:"gamma_regime"`
				GammaFlip        *float64 `json:"gamma_flip"`
				CallWall         *float64 `json:"call_wall"`
				PutWall          *float64 `json:"put_wall"`
				ExpiriesIncluded []string `json:"expiries_included"`
			} `json:"gex_profile"`
			GEXVolumeConfluence *struct {
				RegimeConfluence string `json:"regime_confluence"`
				ConfluenceZones  []struct {
					LevelType      string   `json:"level_type"`
					Price          *float64 `json:"price"`
					VolumeFeature  string   `json:"volume_feature"`
					GEXFeature     string   `json:"gex_feature"`
					Interpretation string   `json:"interpretation"`
				} `json:"confluence_zones"`
			} `json:"gex_volume_confluence"`
		}
		if err := json.Unmarshal([]byte(output), &opt); err == nil && opt.ATMIVPct != nil {
			optTicker := opt.Ticker
			if optTicker == "" {
				optTicker = argTicker
			}
			if e.isTargetTicker(optTicker) {
				e.ledger.ATMIVPct = opt.ATMIVPct
				if opt.IVToGarchRatio != nil {
					e.ledger.IVToGarchRatio = opt.IVToGarchRatio
				}
				if opt.IVRegime != "" {
					e.ledger.IVRegime = opt.IVRegime
				}
				if opt.ImpliedMovePct != nil {
					e.ledger.ImpliedMovePct = opt.ImpliedMovePct
				}
				if opt.PutCallSkewPct != nil {
					e.ledger.PutCallSkewPct = opt.PutCallSkewPct
				}
			}
			var stratNote string
			if opt.SuggestedStrategy != "" {
				stratNote = fmt.Sprintf(", strat=%s", opt.SuggestedStrategy)
			}
			if opt.PreferWideCollar {
				stratNote += ", prefer_wide_collar=true"
			}
			if opt.CollarSuppressedReason != "" {
				stratNote += fmt.Sprintf(", collar_suppressed=%q", opt.CollarSuppressedReason)
			}
			skewVal := formatOptFloat(opt.PutCallSkewPct)
			if opt.PutCallSkewPct != nil && *opt.PutCallSkewPct > 0 {
				skewVal = "+" + skewVal
			}
			var skewMeta []string
			if opt.SkewDirection != "" {
				skewMeta = append(skewMeta, opt.SkewDirection)
			}
			if opt.OTMPutIVPct != nil && opt.OTMCallIVPct != nil {
				skewMeta = append(skewMeta, fmt.Sprintf("OTM Put %.2f%% - OTM Call %.2f%%", *opt.OTMPutIVPct, *opt.OTMCallIVPct))
			}
			skewNote := skewVal + "pp"
			if len(skewMeta) > 0 {
				skewNote += fmt.Sprintf(" (%s)", strings.Join(skewMeta, "; "))
			}
			var collarNote string
			if c := opt.SuggestedCollar; c != nil && c.PutStrike != nil && c.CallStrike != nil {
				pUsed := firstFloatPtr(c.PutPriceUsed, c.PutMid)
				cUsed := firstFloatPtr(c.CallPriceUsed, c.CallMid)
				midCostStr := "n/a"
				if c.NetCost != nil {
					midCostStr = formatCollarCost(*c.NetCost, "mid-to-mid")
				}
				if pUsed != nil && cUsed != nil {
					collarNote = fmt.Sprintf(", collar=$%.2fP/$%.2fC exp=%s (mid_to_mid: $%.2f mid - $%.2f mid = %s)",
						*c.PutStrike, *c.CallStrike, c.Expiry, *pUsed, *cUsed, midCostStr)
					if c.PutAsk != nil && c.CallBid != nil && c.NaturalNetCost != nil {
						collarNote += fmt.Sprintf(" [natural: $%.2f ask - $%.2f bid = %s]", *c.PutAsk, *c.CallBid, formatCollarCost(*c.NaturalNetCost, "natural"))
					}
				} else {
					collarNote = fmt.Sprintf(", collar=$%.2fP/$%.2fC exp=%s (%s)",
						*c.PutStrike, *c.CallStrike, c.Expiry, midCostStr)
				}
			}
			if wc := opt.SuggestedWideCollar; wc != nil && wc.PutStrike != nil && wc.CallStrike != nil {
				pUsed := firstFloatPtr(wc.PutPriceUsed, wc.PutMid)
				cUsed := firstFloatPtr(wc.CallPriceUsed, wc.CallMid)
				midCostStr := "n/a"
				if wc.NetCost != nil {
					midCostStr = formatCollarCost(*wc.NetCost, "mid-to-mid")
				}
				if pUsed != nil && cUsed != nil {
					collarNote += fmt.Sprintf(", wide_collar=$%.2fP/$%.2fC (mid_to_mid: $%.2f mid - $%.2f mid = %s) cap=+%s%%",
						*wc.PutStrike, *wc.CallStrike, *pUsed, *cUsed, midCostStr, formatOptFloat(wc.UpsideCapPct))
					if wc.PutAsk != nil && wc.CallBid != nil && wc.NaturalNetCost != nil {
						collarNote += fmt.Sprintf(" [natural: $%.2f ask - $%.2f bid = %s]", *wc.PutAsk, *wc.CallBid, formatCollarCost(*wc.NaturalNetCost, "natural"))
					}
				} else {
					collarNote += fmt.Sprintf(", wide_collar=$%.2fP/$%.2fC (%s) cap=+%s%%",
						*wc.PutStrike, *wc.CallStrike, midCostStr, formatOptFloat(wc.UpsideCapPct))
				}
			}
			if g := opt.GEXProfile; g != nil {
				collarNote += fmt.Sprintf(", net_gex=$%sM/1%%, gamma_regime=%s, gamma_flip=$%s, call_wall=$%s, put_wall=$%s",
					formatOptFloat(g.TotalNetGEXM), g.GammaRegime, formatOptFloat(g.GammaFlip), formatOptFloat(g.CallWall), formatOptFloat(g.PutWall))
				if len(g.ExpiriesIncluded) > 0 {
					collarNote += fmt.Sprintf(" [expiries=%s]", strings.Join(g.ExpiriesIncluded, ","))
				}
			}
			if gc := opt.GEXVolumeConfluence; gc != nil {
				if gc.RegimeConfluence != "" {
					collarNote += fmt.Sprintf(", confluence_regime=%q", gc.RegimeConfluence)
				}
				if len(gc.ConfluenceZones) > 0 {
					var zParts []string
					for _, z := range gc.ConfluenceZones {
						zParts = append(zParts, fmt.Sprintf("%s@$%s(%s+%s)", z.LevelType, formatOptFloat(z.Price), z.VolumeFeature, z.GEXFeature))
					}
					collarNote += fmt.Sprintf(", confluence_zones=[%s]", strings.Join(zParts, "; "))
				}
			}
			e.appendEntryLocked(fmt.Sprintf("%s(%s): atm_iv=%.2f%%, iv_garch=%s, regime=%s%s, otm_skew=%s, implied_move=±%s%%%s",
				toolName, normalizeTicker(optTicker), *opt.ATMIVPct,
				formatOptFloat(opt.IVToGarchRatio), opt.IVRegime, stratNote,
				skewNote, formatOptFloat(opt.ImpliedMovePct), collarNote))
			return
		}
	case "get_financials":
		var fin struct {
			Ticker          string `json:"ticker"`
			IncomeStatement []struct {
				PeriodEnd string             `json:"period_end"`
				Metrics   map[string]float64 `json:"metrics"`
			} `json:"income_statement"`
			CashFlow []struct {
				PeriodEnd string             `json:"period_end"`
				Metrics   map[string]float64 `json:"metrics"`
			} `json:"cash_flow"`
		}
		if err := json.Unmarshal([]byte(output), &fin); err == nil && len(fin.IncomeStatement) > 0 {
			finTicker := fin.Ticker
			if finTicker == "" {
				finTicker = argTicker
			}
			cfByPeriod := make(map[string]map[string]float64, len(fin.CashFlow))
			for _, cf := range fin.CashFlow {
				cfByPeriod[cf.PeriodEnd] = cf.Metrics
			}
			sort.Slice(fin.IncomeStatement, func(i, j int) bool {
				return fin.IncomeStatement[i].PeriodEnd < fin.IncomeStatement[j].PeriodEnd
			})
			var qParts []string
			for _, inc := range fin.IncomeStatement {
				m := inc.Metrics
				cf := cfByPeriod[inc.PeriodEnd]
				rev := m["Total Revenue"]
				if rev == 0 {
					rev = m["Operating Revenue"]
				}
				gp := m["Gross Profit"]
				oi := m["Operating Income"]
				ni := m["Net Income"]
				if ni == 0 {
					ni = m["Net Income Common Stockholders"]
				}
				eps := m["Diluted EPS"]
				if eps == 0 {
					eps = m["Basic EPS"]
				}
				gm := 0.0
				om := 0.0
				if rev != 0 {
					gm = gp / rev * 100.0
					om = oi / rev * 100.0
				}
				ocf := cf["Operating Cash Flow"]
				capex := math.Abs(cf["Capital Expenditure"])
				fcf := cf["Free Cash Flow"]
				if fcf == 0 && ocf != 0 {
					fcf = ocf - capex
				}
				buyback := math.Abs(cf["Repurchase Of Capital Stock"])
				qParts = append(qParts, fmt.Sprintf("%s(rev=$%.2fB gm=%.1f%% oi=$%.2fB om=%.1f%% ni=$%.2fB eps=$%.2f ocf=$%.2fB capex=$%.2fB fcf=$%.2fB buyback=$%.2fB)",
					inc.PeriodEnd, rev/1e9, gm, oi/1e9, om, ni/1e9, eps, ocf/1e9, capex/1e9, fcf/1e9, buyback/1e9))
			}
			e.appendEntryLocked(fmt.Sprintf("%s(%s): 4q_table: %s", toolName, normalizeTicker(finTicker), strings.Join(qParts, "; ")))
			return
		}
	}

	compact := strings.Join(strings.Fields(output), " ")
	if len(compact) > 220 {
		compact = compact[:220] + "..."
	}
	e.appendEntryLocked(fmt.Sprintf("%s(%v): %s", toolName, args, compact))
}

func (e *evidenceCollector) appendEntryLocked(entry string) {
	const maxEntries = 24
	if len(e.ledger.Entries) >= maxEntries {
		return
	}
	e.ledger.Entries = append(e.ledger.Entries, entry)
}

type quarterlyNonOpGap struct {
	Period          string   `json:"period"`
	OperatingIncome *float64 `json:"operating_income"`
	PretaxIncome    *float64 `json:"pretax_income"`
	NonOpGap        *float64 `json:"non_op_gap"`
}

type valuationAnchors struct {
	ticker                      string
	isFinancialSector           bool
	financialCurrency           string
	tradingCurrency             string
	fxRateApplied               *float64
	peerSource                  string
	earningsDistortionFlag      bool
	earningsDistortionReason    string
	roeDistorted                bool
	capexCycleFlag              bool
	capexToRevenuePct           *float64
	normalizedCapexDCFBase      *float64
	twoStageCapexDCFBase        *float64
	twoStageCapexAssumptions    string
	dcf10YFadeBase              *float64
	dcf10YFadeAssumptions       string
	lastQCapex                  *float64
	qoqCapexGrowthPct           *float64
	quarterlyNonOpGaps          []quarterlyNonOpGap
	liquidityCompositionWarning bool
	cashAndEquivalents          *float64
	shortTermInvestments        *float64
	stInvestmentsPctOfCash      *float64
	pureCashNetDebt             *float64
	marketCap                   *float64
	enterpriseValue             *float64
	currentPrice                *float64
	forwardPE                   *float64
	ttmStockIssuance            *float64
	ttmCommonIssuance           *float64
	ttmPreferredIssuance        *float64
	preferredStockBS            *float64
	preferredStockBS4QDelta     *float64
	grossCommonAPIC4QDelta      *float64
	commonAPIC4QDeltaExSBC      *float64
	commonAPIC4QDelta           *float64
	commonIssuanceNonzeroQs     int
	commonIssuanceTruncated     bool
	issuanceFeedIncomplete      bool
	commonIssuanceAuditNote     string
	preferredIssuanceSource     string
	equityIssuanceAuditWarning  bool
	zeroBuybackQuarters         []string
	ttmStockRepurchase          *float64
	netEquityIssuance           *float64
	ttmDebtIssuance             *float64
	activeEquityDilutionFlag    bool
	betaBlume                   *float64
	rf10YTreasury               *float64
	wacc                     *float64
	revCAGR             *float64
	revCAGR10Y          *float64
	dcfBase             *float64
	tg0                 *float64
	tg15                *float64
	tg25                *float64
	gaapPE              *float64
	yfInfoPE            *float64
	peStatus            string
	epsFeedAnomalyFlag  bool
	epsFeedAnomalyNote  string
	reconciledTTMEPS    *float64
	yfInfoEVSales       *float64
	gaapFCFToNIPct      *float64
	sbcAdjFCFToNIPct    *float64
	gaapTTMNetIncome    *float64
	gaapTTMPretaxIncome *float64
	gaapTTMPretaxMargin *float64
	gaapTTMEBITDA       *float64
	gaapEVEBITDA        *float64
	proFormaEVEBITDA    *float64
	priceToSales        *float64
	priceToBook         *float64
	priceToTangibleBook *float64
	netDebt             *float64
	netCash             *float64
	alignedPeersList    []string
	alignedPeersSummary string
	peerRowsSummary     string
}

func formatUSDCompact(v float64) string {
	sign := ""
	absV := v
	if absV < 0 {
		sign = "-"
		absV = -absV
	}
	switch {
	case absV >= 1e9:
		return fmt.Sprintf("%s$%.2fB", sign, absV/1e9)
	case absV >= 1e6:
		return fmt.Sprintf("%s$%.2fM", sign, absV/1e6)
	default:
		return fmt.Sprintf("%s$%.0f", sign, absV)
	}
}

func parseValuationAnchors(output string) valuationAnchors {
	var raw struct {
		Ticker                      string   `json:"ticker"`
		IsFinancialSector           bool     `json:"is_financial_sector"`
		FinancialCurrency           string   `json:"financial_currency"`
		TradingCurrency             string   `json:"trading_currency"`
		FXRateApplied               *float64 `json:"fx_rate_applied"`
		EarningsDistortionFlag      bool     `json:"earnings_distortion_flag"`
		EarningsDistortionReason    string   `json:"earnings_distortion_reason"`
		ROEDistorted                bool     `json:"roe_distorted"`
		CapexCycleFlag              bool     `json:"capex_cycle_flag"`
		CapexToRevenuePct           *float64 `json:"capex_to_revenue_pct"`
		NormalizedCapexDCFBase      *float64 `json:"normalized_capex_dcf_base"`
		TwoStageCapexDCFBase        *float64 `json:"two_stage_capex_dcf_base"`
		TwoStageCapexAssumptions    string              `json:"two_stage_capex_assumptions"`
		DCF10YFadeBase              *float64            `json:"dcf_10y_fade_base"`
		DCF10YFadeAssumptions       string              `json:"dcf_10y_fade_assumptions"`
		LastQCapex                  *float64            `json:"last_q_capex"`
		QoQCapexGrowthPct           *float64            `json:"qoq_capex_growth_pct"`
		QuarterlyNonOpGaps          []quarterlyNonOpGap `json:"quarterly_non_op_gaps"`
		LiquidityCompositionWarning bool                `json:"liquidity_composition_warning"`
		CashAndEquivalents          *float64            `json:"cash_and_equivalents"`
		ShortTermInvestments        *float64            `json:"short_term_investments"`
		STInvestmentsPctOfCash      *float64            `json:"st_investments_pct_of_cash"`
		PureCashNetDebt             *float64            `json:"pure_cash_net_debt"`
		MarketCap                   *float64            `json:"market_cap"`
		EnterpriseValue             *float64            `json:"enterprise_value"`
		CurrentPrice                *float64            `json:"current_price"`
		TTMStockIssuance            *float64            `json:"ttm_stock_issuance"`
		TTMCommonIssuance           *float64            `json:"ttm_common_issuance"`
		TTMPreferredIssuance        *float64            `json:"ttm_preferred_issuance"`
		PreferredStockBS            *float64            `json:"preferred_stock_bs"`
		PreferredStockBS4QDelta     *float64            `json:"preferred_stock_bs_4q_delta"`
		GrossCommonAPIC4QDelta      *float64            `json:"gross_common_apic_4q_delta"`
		CommonAPIC4QDeltaExSBC      *float64            `json:"common_apic_4q_delta_ex_sbc"`
		CommonAPIC4QDelta           *float64            `json:"common_apic_4q_delta"`
		CommonIssuanceNonzeroQs     int                 `json:"common_issuance_nonzero_qs"`
		CommonIssuanceTruncated     bool                `json:"common_issuance_truncated"`
		IssuanceFeedIncomplete      bool                `json:"issuance_feed_incomplete"`
		CommonIssuanceAuditNote     string              `json:"common_issuance_audit_note"`
		PreferredIssuanceSource     string              `json:"preferred_issuance_source"`
		EquityIssuanceAuditWarning  bool                `json:"equity_issuance_audit_warning"`
		ZeroBuybackQuarters         []string            `json:"zero_buyback_quarters"`
		TTMStockRepurchase          *float64            `json:"ttm_stock_repurchase"`
		NetEquityIssuance           *float64 `json:"net_equity_issuance"`
		TTMDebtIssuance             *float64 `json:"ttm_debt_issuance"`
		ActiveEquityDilutionFlag    bool     `json:"active_equity_dilution_flag"`
		WACCPct                     *float64 `json:"wacc_pct"`
		GAAPTtmPE                   *float64 `json:"gaap_ttm_pe"`
		YFInfoPE                    *float64 `json:"yf_info_pe"`
		PEStatus                    string   `json:"pe_status"`
		EPSFeedAnomalyFlag          bool     `json:"eps_feed_anomaly_flag"`
		EPSFeedAnomalyNote          string   `json:"eps_feed_anomaly_note"`
		ReconciledTTMEPS            *float64 `json:"reconciled_ttm_eps"`
		YFInfoEVSales               *float64 `json:"yf_info_ev_sales"`
		GAAPFCFToNIPct              *float64 `json:"gaap_fcf_to_ni_pct"`
		SBCAdjFCFToNIPct            *float64 `json:"sbc_adj_fcf_to_ni_pct"`
		GAAPTtmNetIncome            *float64 `json:"gaap_ttm_net_income"`
		GAAPTtmPretaxIncome         *float64 `json:"gaap_ttm_pretax_income"`
		GAAPTtmPretaxMargin         *float64 `json:"gaap_ttm_pretax_margin"`
		GAAPTtmEBITDA               *float64 `json:"gaap_ttm_ebitda"`
		GAAPTtmEVEBITDA             *float64 `json:"gaap_ttm_ev_ebitda"`
		ProFormaEVEBITDA            *float64 `json:"pro_forma_ev_ebitda"`
		PriceToSales                *float64 `json:"price_to_sales"`
		PriceToBook                 *float64 `json:"price_to_book"`
		PriceToTangibleBook         *float64 `json:"price_to_tangible_book"`
		NetDebtUsed                 *float64 `json:"net_debt_used"`
		InfoNetDebt                 *float64 `json:"info_net_debt"`
		NetCash                     *float64 `json:"net_cash"`
		ReverseDCFImpliedCAGRPct    *float64 `json:"reverse_dcf_implied_cagr_pct"`
		ReverseDCF10YImpliedCAGRPct *float64 `json:"reverse_dcf_10y_implied_cagr_pct"`
		ImpliedFCFCAGRPct           *float64 `json:"implied_fcf_cagr_pct"`
		DCFBaseValue                *float64 `json:"dcf_base_value"`
		DCFZeroTerminalValue        *float64 `json:"dcf_zero_terminal_value"`
		BaseIntrinsicValue          *float64 `json:"base_intrinsic_value"`
		WACC                        *struct {
			WACCPct     *float64 `json:"wacc_pct"`
			BetaBlume   *float64 `json:"beta_blume"`
			BetaUsed    *float64 `json:"beta_used"`
			RiskFreePct *float64 `json:"risk_free_pct"`
		} `json:"wacc"`
		ReverseDCF *struct {
			ImpliedFCFCAGRPct        *float64 `json:"implied_fcf_cagr_pct"`
			ImpliedCAGRPct           *float64 `json:"implied_cagr_pct"`
			ReverseDCFImpliedCAGRPct *float64 `json:"reverse_dcf_implied_cagr_pct"`
		} `json:"reverse_dcf"`
		DCF *struct {
			NetDebt              *float64 `json:"net_debt"`
			DCFBaseValue         *float64 `json:"dcf_base_value"`
			DCFZeroTerminalValue *float64 `json:"dcf_zero_terminal_value"`
			BaseValue            *float64 `json:"base_value"`
			BasePerShare         *float64 `json:"base_per_share"`
			IntrinsicValueBase   *float64 `json:"intrinsic_value_base"`
			BaseIntrinsicValue   *float64 `json:"base_intrinsic_value"`
			TerminalGrowthMatrix *struct {
				BaseWACC *struct {
					TG0  *float64 `json:"tg_0.0"`
					TG15 *float64 `json:"tg_1.5"`
					TG25 *float64 `json:"tg_2.5"`
				} `json:"base_wacc"`
			} `json:"terminal_growth_matrix"`
			Scenarios *struct {
				Base *struct {
					IntrinsicValuePerShare *float64 `json:"intrinsic_value_per_share"`
					ValuePerShare          *float64 `json:"value_per_share"`
					PerShare               *float64 `json:"per_share"`
				} `json:"base"`
			} `json:"scenarios"`
		} `json:"dcf"`
		PeerMultiples *struct {
			Target *struct {
				ForwardPE           *float64 `json:"forward_pe"`
				PriceToSales        *float64 `json:"price_to_sales"`
				PriceToBook         *float64 `json:"price_to_book"`
				PriceToTangibleBook *float64 `json:"price_to_tangible_book"`
			} `json:"target"`
			Peers []struct {
				Ticker             string   `json:"ticker"`
				PE                 *float64 `json:"pe"`
				ForwardPE          *float64 `json:"forward_pe"`
				EVToEBITDA         *float64 `json:"ev_to_ebitda"`
				EVToSales          *float64 `json:"ev_to_sales"`
				PriceToSales       *float64 `json:"price_to_sales"`
				PriceToBook        *float64 `json:"price_to_book"`
				GrossMarginPct     *float64 `json:"gross_margin_pct"`
				OperatingMarginPct    *float64 `json:"operating_margin_pct"`
				ROEPct                *float64 `json:"roe_pct"`
				PeerEarningsDistorted bool     `json:"peer_earnings_distorted"`
			} `json:"peers"`
			PeerSource         string             `json:"peer_source"`
			AlignedPeers       []string           `json:"aligned_peers"`
			AlignedPeerMedians map[string]float64 `json:"aligned_peer_medians"`
		} `json:"peer_multiples"`
	}
	if err := json.Unmarshal([]byte(output), &raw); err != nil {
		return valuationAnchors{}
	}
	va := valuationAnchors{
		ticker:                   raw.Ticker,
		isFinancialSector:        raw.IsFinancialSector,
		financialCurrency:        raw.FinancialCurrency,
		tradingCurrency:          raw.TradingCurrency,
		fxRateApplied:            raw.FXRateApplied,
		earningsDistortionFlag:   raw.EarningsDistortionFlag,
		earningsDistortionReason: raw.EarningsDistortionReason,
		roeDistorted:             raw.ROEDistorted,
		capexCycleFlag:              raw.CapexCycleFlag,
		capexToRevenuePct:           raw.CapexToRevenuePct,
		normalizedCapexDCFBase:      raw.NormalizedCapexDCFBase,
		twoStageCapexDCFBase:        raw.TwoStageCapexDCFBase,
		twoStageCapexAssumptions:    raw.TwoStageCapexAssumptions,
		dcf10YFadeBase:              raw.DCF10YFadeBase,
		dcf10YFadeAssumptions:       raw.DCF10YFadeAssumptions,
		lastQCapex:                  raw.LastQCapex,
		qoqCapexGrowthPct:           raw.QoQCapexGrowthPct,
		quarterlyNonOpGaps:          raw.QuarterlyNonOpGaps,
		liquidityCompositionWarning: raw.LiquidityCompositionWarning,
		cashAndEquivalents:          raw.CashAndEquivalents,
		shortTermInvestments:        raw.ShortTermInvestments,
		stInvestmentsPctOfCash:      raw.STInvestmentsPctOfCash,
		pureCashNetDebt:             raw.PureCashNetDebt,
		marketCap:                   raw.MarketCap,
		enterpriseValue:             raw.EnterpriseValue,
		currentPrice:                raw.CurrentPrice,
		ttmStockIssuance:            raw.TTMStockIssuance,
		ttmCommonIssuance:           raw.TTMCommonIssuance,
		ttmPreferredIssuance:        raw.TTMPreferredIssuance,
		preferredStockBS:            raw.PreferredStockBS,
		preferredStockBS4QDelta:     raw.PreferredStockBS4QDelta,
		grossCommonAPIC4QDelta:      raw.GrossCommonAPIC4QDelta,
		commonAPIC4QDeltaExSBC:      raw.CommonAPIC4QDeltaExSBC,
		commonAPIC4QDelta:           raw.CommonAPIC4QDelta,
		commonIssuanceNonzeroQs:     raw.CommonIssuanceNonzeroQs,
		commonIssuanceTruncated:     raw.CommonIssuanceTruncated,
		issuanceFeedIncomplete:      raw.IssuanceFeedIncomplete,
		commonIssuanceAuditNote:     raw.CommonIssuanceAuditNote,
		preferredIssuanceSource:     raw.PreferredIssuanceSource,
		equityIssuanceAuditWarning:  raw.EquityIssuanceAuditWarning,
		zeroBuybackQuarters:         raw.ZeroBuybackQuarters,
		ttmStockRepurchase:          raw.TTMStockRepurchase,
		netEquityIssuance:           raw.NetEquityIssuance,
		ttmDebtIssuance:             raw.TTMDebtIssuance,
		activeEquityDilutionFlag:    raw.ActiveEquityDilutionFlag,
		wacc:                     firstFloatPtr(raw.WACCPct),
		revCAGR:                  firstFloatPtr(raw.ReverseDCFImpliedCAGRPct, raw.ImpliedFCFCAGRPct),
		revCAGR10Y:               raw.ReverseDCF10YImpliedCAGRPct,
		dcfBase:                  firstFloatPtr(raw.DCFBaseValue, raw.BaseIntrinsicValue),
		tg0:                      firstFloatPtr(raw.DCFZeroTerminalValue),
		gaapPE:                   raw.GAAPTtmPE,
		yfInfoPE:                 raw.YFInfoPE,
		peStatus:                 raw.PEStatus,
		epsFeedAnomalyFlag:       raw.EPSFeedAnomalyFlag,
		epsFeedAnomalyNote:       raw.EPSFeedAnomalyNote,
		reconciledTTMEPS:         raw.ReconciledTTMEPS,
		yfInfoEVSales:            raw.YFInfoEVSales,
		gaapFCFToNIPct:           raw.GAAPFCFToNIPct,
		sbcAdjFCFToNIPct:         raw.SBCAdjFCFToNIPct,
		gaapTTMNetIncome:         raw.GAAPTtmNetIncome,
		gaapTTMPretaxIncome:      raw.GAAPTtmPretaxIncome,
		gaapTTMPretaxMargin:      raw.GAAPTtmPretaxMargin,
		gaapTTMEBITDA:            raw.GAAPTtmEBITDA,
		gaapEVEBITDA:             raw.GAAPTtmEVEBITDA,
		proFormaEVEBITDA:         raw.ProFormaEVEBITDA,
		priceToSales:             raw.PriceToSales,
		priceToBook:              raw.PriceToBook,
		priceToTangibleBook:      raw.PriceToTangibleBook,
		netDebt:                  firstFloatPtr(raw.NetDebtUsed, raw.InfoNetDebt),
		netCash:                  raw.NetCash,
	}
	if raw.WACC != nil {
		if va.wacc == nil {
			va.wacc = raw.WACC.WACCPct
		}
		va.betaBlume = firstFloatPtr(raw.WACC.BetaBlume, raw.WACC.BetaUsed)
		va.rf10YTreasury = raw.WACC.RiskFreePct
	}
	if va.revCAGR == nil && raw.ReverseDCF != nil {
		va.revCAGR = firstFloatPtr(raw.ReverseDCF.ReverseDCFImpliedCAGRPct, raw.ReverseDCF.ImpliedFCFCAGRPct, raw.ReverseDCF.ImpliedCAGRPct)
	}
	if raw.DCF != nil {
		if va.netDebt == nil {
			va.netDebt = raw.DCF.NetDebt
		}
		if va.dcfBase == nil {
			va.dcfBase = firstFloatPtr(raw.DCF.DCFBaseValue, raw.DCF.BaseValue, raw.DCF.BasePerShare, raw.DCF.IntrinsicValueBase, raw.DCF.BaseIntrinsicValue)
			if va.dcfBase == nil && raw.DCF.Scenarios != nil && raw.DCF.Scenarios.Base != nil {
				b := raw.DCF.Scenarios.Base
				va.dcfBase = firstFloatPtr(b.IntrinsicValuePerShare, b.ValuePerShare, b.PerShare)
			}
		}
		if raw.DCF.TerminalGrowthMatrix != nil && raw.DCF.TerminalGrowthMatrix.BaseWACC != nil {
			bw := raw.DCF.TerminalGrowthMatrix.BaseWACC
			if va.tg0 == nil {
				va.tg0 = bw.TG0
			}
			va.tg15 = bw.TG15
			va.tg25 = bw.TG25
		}
		if va.tg0 == nil {
			va.tg0 = raw.DCF.DCFZeroTerminalValue
		}
	}
	if va.netCash == nil && va.netDebt != nil && *va.netDebt < 0 {
		pos := -*va.netDebt
		va.netCash = &pos
	}
	if raw.PeerMultiples != nil {
		va.peerSource = raw.PeerMultiples.PeerSource
		if raw.PeerMultiples.Target != nil {
			va.forwardPE = raw.PeerMultiples.Target.ForwardPE
			if va.priceToSales == nil {
				va.priceToSales = raw.PeerMultiples.Target.PriceToSales
			}
			if va.priceToBook == nil {
				va.priceToBook = raw.PeerMultiples.Target.PriceToBook
			}
			if va.priceToTangibleBook == nil {
				va.priceToTangibleBook = raw.PeerMultiples.Target.PriceToTangibleBook
			}
		}
		va.alignedPeersList = raw.PeerMultiples.AlignedPeers
		if len(raw.PeerMultiples.AlignedPeerMedians) > 0 {
			keys := make([]string, 0, len(raw.PeerMultiples.AlignedPeerMedians))
			for k := range raw.PeerMultiples.AlignedPeerMedians {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			parts := make([]string, 0, len(keys))
			for _, k := range keys {
				parts = append(parts, fmt.Sprintf("%s=%.2f", k, raw.PeerMultiples.AlignedPeerMedians[k]))
			}
			va.alignedPeersSummary = strings.Join(parts, " ")
		}
		if len(raw.PeerMultiples.Peers) > 0 {
			var peerParts []string
			for _, p := range raw.PeerMultiples.Peers {
				if p.Ticker == "" {
					continue
				}
				var m []string
				if p.EVToEBITDA != nil {
					m = append(m, fmt.Sprintf("ev_ebitda=%.2fx", *p.EVToEBITDA))
				}
				if p.ForwardPE != nil {
					m = append(m, fmt.Sprintf("fwd_pe=%.2f", *p.ForwardPE))
				}
				if p.PE != nil {
					m = append(m, fmt.Sprintf("pe=%.2f", *p.PE))
				}
				if p.PriceToBook != nil {
					m = append(m, fmt.Sprintf("p_b=%.2fx", *p.PriceToBook))
				}
				if p.GrossMarginPct != nil {
					m = append(m, fmt.Sprintf("gm=%.1f%%", *p.GrossMarginPct))
				}
				if p.OperatingMarginPct != nil {
					m = append(m, fmt.Sprintf("om=%.1f%%", *p.OperatingMarginPct))
				}
				if p.ROEPct != nil {
					m = append(m, fmt.Sprintf("roe=%.1f%%", *p.ROEPct))
				}
				if p.PeerEarningsDistorted {
					m = append(m, "peer_earnings_distorted=TRUE*")
				}
				peerParts = append(peerParts, fmt.Sprintf("%s(%s)", p.Ticker, strings.Join(m, ", ")))
			}
			va.peerRowsSummary = strings.Join(peerParts, "; ")
		}
	}
	return va
}

func parseTopRelatedTickers(output, targetTicker string, maxPeers int) []string {
	var rel struct {
		Results []struct {
			Ticker string `json:"ticker"`
		} `json:"results"`
	}
	if err := json.Unmarshal([]byte(output), &rel); err != nil || len(rel.Results) == 0 {
		return nil
	}
	normTarget := normalizeTicker(targetTicker)
	seen := make(map[string]struct{})
	var peers []string
	for _, item := range rel.Results {
		nt := normalizeTicker(item.Ticker)
		if nt == "" || nt == normTarget {
			continue
		}
		if _, ok := seen[nt]; ok {
			continue
		}
		seen[nt] = struct{}{}
		peers = append(peers, nt)
		if maxPeers > 0 && len(peers) >= maxPeers {
			break
		}
	}
	return peers
}

func firstFloatPtr(ptrs ...*float64) *float64 {
	for _, p := range ptrs {
		if p != nil {
			return p
		}
	}
	return nil
}

func parseTreasuryYields(output string) (yield3M, yield10Y *float64) {
	var raw struct {
		Results []struct {
			Yield3Month *float64 `json:"yield_3_month"`
			Yield10Year *float64 `json:"yield_10_year"`
		} `json:"results"`
	}
	if err := json.Unmarshal([]byte(output), &raw); err != nil || len(raw.Results) == 0 {
		return nil, nil
	}
	r := raw.Results[0]
	if r.Yield3Month != nil && *r.Yield3Month >= 0.05 && *r.Yield3Month <= 25.0 {
		v := *r.Yield3Month
		yield3M = &v
	}
	if r.Yield10Year != nil && *r.Yield10Year >= 0.05 && *r.Yield10Year <= 25.0 {
		v := *r.Yield10Year
		yield10Y = &v
	}
	return yield3M, yield10Y
}

func formatInteractionErrors(errs []ix.Error) string {
	if len(errs) == 0 {
		return "none"
	}
	parts := make([]string, 0, len(errs))
	for _, e := range errs {
		code := ""
		if e.Code != nil {
			code = *e.Code
		}
		msg := ""
		if e.Message != nil {
			msg = *e.Message
		}
		if code != "" && msg != "" {
			parts = append(parts, fmt.Sprintf("%s: %s", code, msg))
		} else if msg != "" {
			parts = append(parts, msg)
		} else if code != "" {
			parts = append(parts, code)
		}
	}
	if len(parts) == 0 {
		return "unknown interaction error"
	}
	return strings.Join(parts, "; ")
}

func fetchBenchmarkClose(ctx context.Context, c *rest.Client, ticker string, timeout time.Duration) (string, float64) {
	if c == nil || ticker == "" {
		return "", 0
	}
	if timeout < 30*time.Second {
		timeout = 30 * time.Second
	}
	bCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	resp, err := c.GetPreviousStocksAggregatesWithResponse(
		bCtx,
		ticker,
		&gen.GetPreviousStocksAggregatesParams{Adjusted: rest.Ptr(true)},
	)
	if err != nil || resp == nil || resp.StatusCode() < 200 || resp.StatusCode() >= 300 || resp.JSON200 == nil || resp.JSON200.Results == nil {
		return "", 0
	}
	results := *resp.JSON200.Results
	if len(results) == 0 || results[0].C <= 0 {
		return "", 0
	}
	return ticker, results[0].C
}
