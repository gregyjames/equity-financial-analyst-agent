package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/massive-com/client-go/v3/rest"
	"github.com/massive-com/client-go/v3/rest/gen"
	"google.golang.org/genai"
	ix "google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
)

// RubricCheck represents the outcome of a single deterministic report quality check.
type RubricCheck struct {
	Name    string `json:"name"`
	Passed  bool   `json:"passed"`
	Details string `json:"details,omitempty"`
}

// RubricResult aggregates deterministic structural and quantitative checks on a draft report.
type RubricResult struct {
	Passed       bool          `json:"passed"`
	Score        int           `json:"score"`
	Checks       []RubricCheck `json:"checks"`
	MissingItems []string      `json:"missing_items,omitempty"`
	Summary      string        `json:"summary"`
}

// EvidenceLedger holds tool-grounded numeric anchors and concise tool summaries
// collected during the agent's research loop for verification during critique.
type EvidenceLedger struct {
	LatestPrice              float64  `json:"latest_price,omitempty"`
	AnnualizedVolPct         float64  `json:"annualized_vol_pct,omitempty"`
	MarketCap                float64  `json:"market_cap,omitempty"`
	EnterpriseValue          float64  `json:"enterprise_value,omitempty"`
	HMMRegime                string   `json:"hmm_regime,omitempty"`
	HMMRegimeProbPct         *float64 `json:"hmm_regime_prob_pct,omitempty"`
	BenchmarkTicker          string   `json:"benchmark_ticker,omitempty"`
	BenchmarkPrice           float64  `json:"benchmark_price,omitempty"`
	WACCPct                  *float64 `json:"wacc_pct,omitempty"`
	ReverseDCFImpliedCAGRPct *float64 `json:"reverse_dcf_implied_cagr_pct,omitempty"`
	DCFBaseValue             *float64 `json:"dcf_base_value,omitempty"`
	ATMIVPct                 *float64 `json:"atm_iv_pct,omitempty"`
	IVToGarchRatio           *float64 `json:"iv_to_garch_ratio,omitempty"`
	IVRegime                 string   `json:"iv_regime,omitempty"`
	ImpliedMovePct           *float64 `json:"implied_move_pct,omitempty"`
	PutCallSkewPct           *float64 `json:"put_call_skew_pct,omitempty"`
	RelatedTickers           []string `json:"related_tickers,omitempty"`
	Entries                  []string `json:"entries,omitempty"`
}

// CritiqueResult holds the LLM Reflexion critique and distilled procedural lessons.
type CritiqueResult struct {
	Pass                 bool     `json:"pass"`
	Score                int      `json:"score"`
	EvidenceMismatches   []string `json:"evidence_mismatches,omitempty"`
	AdversarialRisks     []string `json:"adversarial_risks,omitempty"`
	RevisionInstructions string   `json:"revision_instructions"`
	Lessons              []string `json:"lessons,omitempty"`
}

// ThesisSnapshot captures structured thesis metadata extracted from a Markdown report.
type ThesisSnapshot struct {
	Ticker        string   `json:"ticker"`
	Rating        string   `json:"rating"`
	Conviction    string   `json:"conviction"`
	Price         float64  `json:"price"`
	ThesisSummary string   `json:"thesis_summary"`
	Sector        string   `json:"sector,omitempty"`
	Tags          []string `json:"tags,omitempty"`
	Catalysts     []string `json:"catalysts,omitempty"`
	RiskTriggers  []string `json:"risk_triggers,omitempty"`
}

// OutcomeEvaluation records the post-hoc price calibration of a single past episode.
type OutcomeEvaluation struct {
	EpisodeID       string   `json:"episode_id"`
	Ticker          string   `json:"ticker"`
	Rating          string   `json:"rating"`
	Horizon         string   `json:"horizon,omitempty"`
	PriceAtAnalysis float64  `json:"price_at_analysis"`
	EvaluatedPrice  float64  `json:"evaluated_price"`
	ActualReturnPct float64  `json:"actual_return_pct"`
	ExcessReturnPct *float64 `json:"excess_return_pct,omitempty"`
	OutcomeStatus   string   `json:"outcome_status"`
	LessonDistilled string   `json:"lesson_distilled,omitempty"`
}

// RatingStats summarizes calibration accuracy and returns for a specific rating bucket.
type RatingStats struct {
	Total     int     `json:"total"`
	Hits      int     `json:"hits"`
	Misses    int     `json:"misses"`
	Neutrals  int     `json:"neutrals"`
	HitRate   float64 `json:"hit_rate"`
	AvgReturn float64 `json:"avg_return_pct"`
}

// ConvictionStats summarizes calibration accuracy and implied probability by conviction tier.
type ConvictionStats struct {
	Total       int     `json:"total"`
	Hits        int     `json:"hits"`
	Misses      int     `json:"misses"`
	Neutrals    int     `json:"neutrals"`
	HitRate     float64 `json:"hit_rate"`
	AvgReturn   float64 `json:"avg_return_pct"`
	ImpliedProb float64 `json:"implied_prob"`
}

// CalibrationReport summarizes outcome review across pending episodes and overall hit rates.
type CalibrationReport struct {
	EvaluatedCount      int                        `json:"evaluated_count"`
	SkippedCount        int                        `json:"skipped_count"`
	CheckpointsRecorded int                        `json:"checkpoints_recorded,omitempty"`
	OverallHitRate      float64                    `json:"overall_hit_rate"`
	BrierScore          float64                    `json:"brier_score"`
	ByRating            map[string]RatingStats     `json:"by_rating"`
	ByConviction        map[string]ConvictionStats `json:"by_conviction,omitempty"`
	Evaluations         []OutcomeEvaluation        `json:"evaluations"`
	LessonsAdded        int                        `json:"lessons_added"`
	LessonsMerged       int                        `json:"lessons_merged,omitempty"`
	LessonsDeprecated   int                        `json:"lessons_deprecated,omitempty"`
	Summary             string                     `json:"summary"`
}

type rubricSectionSpec struct {
	name     string
	patterns []*regexp.Regexp
}

var requiredRubricSections = []rubricSectionSpec{
	{
		name:     "Executive Summary & Verdict",
		patterns: []*regexp.Regexp{regexp.MustCompile(`executive summary`), regexp.MustCompile(`verdict`)},
	},
	{
		name:     "Performance Analysis",
		patterns: []*regexp.Regexp{regexp.MustCompile(`performance analysis`), regexp.MustCompile(`financial.{0,12}performance`), regexp.MustCompile(`price performance`)},
	},
	{
		name:     "Competitive Moat Analysis",
		patterns: []*regexp.Regexp{regexp.MustCompile(`competitive moat`), regexp.MustCompile(`moat analysis`)},
	},
	{
		name:     "Volatility Profile & Navigation Playbook",
		patterns: []*regexp.Regexp{regexp.MustCompile(`volatility profile`), regexp.MustCompile(`navigation playbook`), regexp.MustCompile(`volatility.{0,15}playbook`)},
	},
	{
		name:     "Risk Matrix & Plan of Action",
		patterns: []*regexp.Regexp{regexp.MustCompile(`risk matrix`), regexp.MustCompile(`plan of action`), regexp.MustCompile(`risk.{0,15}action`)},
	},
	{
		name:     "Actionable Decision Plan & Scenarios",
		patterns: []*regexp.Regexp{regexp.MustCompile(`actionable decision`), regexp.MustCompile(`decision plan`), regexp.MustCompile(`scenarios`), regexp.MustCompile(`buy.{0,10}sell.{0,10}triggers`)},
	},
}

var (
	reVerdictToken     = regexp.MustCompile(`\b(BUY|HOLD|SELL)\b`)
	reQuantFigure      = regexp.MustCompile(`(\$[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?%)`)
	rePlaceholderToken = regexp.MustCompile(`(?i)(\bTBD\b|\bTODO\b|\bPLACEHOLDER\b|\[insert[^\]]*\]|<insert[^>]*>)`)
	reMarkdownHeading  = regexp.MustCompile(`(?m)^(#{1,6})\s+(.+?)\s*$`)
	reExplicitRating   = regexp.MustCompile(`(?im)(?:clear\s+rating|rating|verdict)\*{0,2}\s*[:\-]\*{0,2}\s*\*{0,2}(BUY|HOLD|SELL)\*{0,2}`)
	reExplicitConv     = regexp.MustCompile(`(?im)conviction\*{0,2}\s*[:\-]\*{0,2}\s*\*{0,2}(Medium-High|Medium-Low|High|Medium|Low)\*{0,2}`)
	reExplicitPrice    = regexp.MustCompile(`(?im)(?:current\s+share\s+price|current\s+price|latest\s+close|share\s+price|price)\*{0,2}\s*[:\-]\*{0,2}\s*\*{0,2}\$([0-9,]+(?:\.[0-9]+)?)\*{0,2}`)
	reExplicitSector   = regexp.MustCompile(`(?im)(?:sector|industry)\*{0,2}\s*[:\-]\*{0,2}\s*\*{0,2}([^\n|*]+)\*{0,2}`)
	reDollarAmount     = regexp.MustCompile(`\$([0-9,]+(?:\.[0-9]+)?)(?:\s*([KMBTkmbt])\b)?`)
	reHeadingTicker    = regexp.MustCompile(`\(([A-Z]{1,5})\)`)
	reMoatRatingCheck  = regexp.MustCompile(`(?i)(?:moat(?:\s+rating)?\s*[*_]*\s*[:\-]?\s*[*_]*\s*[*_]*(?:wide|narrow|none)[*_]*|\*{2}(?:wide|narrow|none)\*{2}\s*moat)`)
	reVolatilityCheck  = regexp.MustCompile(`(?i)\b(?:atr(?:-?14)?|var\b|drawdown|annualized\s+vol(?:atility)?|volatility\s+regime)\b`)
	reScenarioBull     = regexp.MustCompile(`(?i)\bbull\b`)
	reScenarioBase     = regexp.MustCompile(`(?i)\bbase\b`)
	reScenarioBear     = regexp.MustCompile(`(?i)\bbear\b`)
	reInvalidationRule = regexp.MustCompile(`(?i)\b(?:invalidation|stop[\s-]*loss|stop\s+alert|trim\s*/\s*sell|exit\s+trigger)\b`)
)

// EvaluateReportRubric runs deterministic structural, completeness, and quantitative checks
// on a generated equity research report.
func EvaluateReportRubric(report string) RubricResult {
	return EvaluateReportRubricWithEvidence(report, EvidenceLedger{})
}

// EvaluateReportRubricWithEvidence runs deterministic structural, completeness, quantitative,
// and tool-grounded price-anchor checks on a generated equity research report.
func EvaluateReportRubricWithEvidence(report string, ledger EvidenceLedger) RubricResult {
	trimmed := strings.TrimSpace(report)
	if trimmed == "" {
		return RubricResult{
			Passed:       false,
			Score:        0,
			MissingItems: []string{"empty report"},
			Summary:      "Report is empty (0/100).",
		}
	}

	lower := strings.ToLower(trimmed)
	sections := parseMarkdownSections(trimmed)

	var checks []RubricCheck
	var missing []string

	// 1. Check required sections and verify none are empty.
	for _, spec := range requiredRubricSections {
		found, nonEmpty := matchSection(spec, sections, lower)
		passed := found && nonEmpty
		detail := ""
		if !found {
			detail = "missing required section"
			missing = append(missing, spec.name)
		} else if !nonEmpty {
			detail = "section has no substantive content"
			missing = append(missing, spec.name+" (empty)")
		}
		checks = append(checks, RubricCheck{
			Name:    spec.name,
			Passed:  passed,
			Details: detail,
		})
	}

	// 2. Explicit BUY / HOLD / SELL verdict.
	hasVerdict := reVerdictToken.MatchString(trimmed)
	if !hasVerdict {
		missing = append(missing, "Explicit BUY/HOLD/SELL verdict")
	}
	checks = append(checks, RubricCheck{
		Name:   "Explicit BUY/HOLD/SELL Verdict",
		Passed: hasVerdict,
		Details: func() string {
			if !hasVerdict {
				return "no explicit BUY, HOLD, or SELL verdict found"
			}
			return ""
		}(),
	})

	// 3. Quantitative figures (prices, percentages) and no placeholders.
	quantMatches := reQuantFigure.FindAllString(trimmed, -1)
	hasQuant := len(quantMatches) >= 3
	if !hasQuant {
		missing = append(missing, "Quantitative figures (prices/percentages)")
	}
	checks = append(checks, RubricCheck{
		Name:   "Quantitative Figures",
		Passed: hasQuant,
		Details: func() string {
			if !hasQuant {
				return fmt.Sprintf("found only %d quantitative figures; expected at least 3", len(quantMatches))
			}
			return fmt.Sprintf("found %d quantitative figures", len(quantMatches))
		}(),
	})

	hasPlaceholder := rePlaceholderToken.MatchString(trimmed)
	if hasPlaceholder {
		missing = append(missing, "Placeholder text detected (TBD/TODO/insert)")
	}
	checks = append(checks, RubricCheck{
		Name:   "No Placeholder Content",
		Passed: !hasPlaceholder,
		Details: func() string {
			if hasPlaceholder {
				return "contains placeholder markers such as TBD/TODO/[insert...]"
			}
			return ""
		}(),
	})

	// 3b. Domain-specific analytical completeness checks.
	hasMoat := reMoatRatingCheck.MatchString(trimmed)
	if !hasMoat {
		missing = append(missing, "Moat Rating (Wide/Narrow/None)")
	}
	checks = append(checks, RubricCheck{Name: "Moat Rating", Passed: hasMoat})

	hasVolMetrics := reVolatilityCheck.MatchString(trimmed)
	if !hasVolMetrics {
		missing = append(missing, "Volatility Metrics (ATR/VaR/Drawdown)")
	}
	checks = append(checks, RubricCheck{Name: "Volatility Metrics", Passed: hasVolMetrics})

	hasScenarios := reScenarioBull.MatchString(trimmed) && reScenarioBase.MatchString(trimmed) && reScenarioBear.MatchString(trimmed)
	if !hasScenarios {
		missing = append(missing, "Bull/Base/Bear Scenarios")
	}
	checks = append(checks, RubricCheck{Name: "Bull/Base/Bear Scenarios", Passed: hasScenarios})

	hasInvalidation := reInvalidationRule.MatchString(trimmed)
	if !hasInvalidation {
		missing = append(missing, "Invalidation / Stop Triggers")
	}
	checks = append(checks, RubricCheck{Name: "Invalidation / Stop Triggers", Passed: hasInvalidation})

	// 4. Deterministic price-anchor check against EvidenceLedger when LatestPrice > 0.
	if ledger.LatestPrice > 0 {
		snapPrice := extractReportPrice(trimmed)
		priceOK := true
		detail := fmt.Sprintf("report price $%.2f within 5%% of tool price $%.2f", snapPrice, ledger.LatestPrice)
		if snapPrice <= 0 {
			priceOK = false
			detail = fmt.Sprintf("no report price found to verify against tool latest price $%.2f", ledger.LatestPrice)
			missing = append(missing, "Price Anchor Check (missing price)")
		} else {
			dev := math.Abs(snapPrice-ledger.LatestPrice) / ledger.LatestPrice
			if dev > 0.05 {
				priceOK = false
				detail = fmt.Sprintf("report price $%.2f deviates %.1f%% from tool latest price $%.2f", snapPrice, dev*100, ledger.LatestPrice)
				missing = append(missing, fmt.Sprintf("Price Anchor Check (%.1f%% deviation vs $%.2f)", dev*100, ledger.LatestPrice))
			}
		}
		checks = append(checks, RubricCheck{
			Name:    "Price Anchor Check",
			Passed:  priceOK,
			Details: detail,
		})
	}

	passedCount := 0
	for _, c := range checks {
		if c.Passed {
			passedCount++
		}
	}
	score := int(math.Round(float64(passedCount) / float64(len(checks)) * 100))
	allPassed := len(missing) == 0

	summary := fmt.Sprintf("Rubric score %d/100 (%d/%d checks passed)", score, passedCount, len(checks))
	if len(missing) > 0 {
		summary += "; gaps: " + strings.Join(missing, ", ")
	}

	return RubricResult{
		Passed:       allPassed,
		Score:        score,
		Checks:       checks,
		MissingItems: missing,
		Summary:      summary,
	}
}

type mdSection struct {
	level int
	title string
	body  string
}

func parseMarkdownSections(report string) []mdSection {
	locs := reMarkdownHeading.FindAllStringSubmatchIndex(report, -1)
	if len(locs) == 0 {
		return nil
	}
	sections := make([]mdSection, 0, len(locs))
	for i, loc := range locs {
		level := loc[3] - loc[2]
		title := strings.TrimSpace(report[loc[4]:loc[5]])
		bodyStart := loc[1]
		bodyEnd := len(report)
		if i+1 < len(locs) {
			bodyEnd = locs[i+1][0]
		}
		body := strings.TrimSpace(report[bodyStart:bodyEnd])
		sections = append(sections, mdSection{level: level, title: title, body: body})
	}
	return sections
}

func extractReportPrice(report string) float64 {
	if m := reExplicitPrice.FindStringSubmatch(report); len(m) > 1 {
		return parseDollarFloat(m[1])
	}
	for _, m := range reDollarAmount.FindAllStringSubmatch(report, -1) {
		if len(m) > 2 && strings.TrimSpace(m[2]) != "" {
			// Skip market-cap / revenue magnitudes like $3.48T or $391B.
			continue
		}
		if len(m) > 1 {
			if p := parseDollarFloat(m[1]); p > 0 {
				return p
			}
		}
	}
	return 0
}

func extractTickerFromReport(report string) string {
	for _, line := range strings.Split(report, "\n") {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "#") {
			if m := reHeadingTicker.FindStringSubmatch(t); len(m) > 1 {
				return normalizeTicker(m[1])
			}
		}
	}
	return ""
}

func matchSection(spec rubricSectionSpec, sections []mdSection, lowerReport string) (found bool, nonEmpty bool) {
	for i, sec := range sections {
		titleLower := strings.ToLower(sec.title)
		for _, re := range spec.patterns {
			if re.MatchString(titleLower) {
				found = true
				combinedLen := len(strings.TrimSpace(sec.body))
				for j := i + 1; j < len(sections) && sections[j].level > sec.level && combinedLen < 20; j++ {
					combinedLen += len(strings.TrimSpace(sections[j].body))
				}
				if combinedLen >= 20 {
					return true, true
				}
			}
		}
	}
	if found {
		return true, false
	}
	// Fallback: check if section heading appears as bold text or plain label in report.
	for _, re := range spec.patterns {
		if re.MatchString(lowerReport) {
			return true, len(lowerReport) >= 120
		}
	}
	return false, false
}

const critiqueSystemInstruction = `You are a dual-role institutional equity research verifier and adversarial Risk Manager performing a strict 6-Point Institutional Arithmetic, Quote-Sanity, Cross-Table Reconciliation & Peer-Relevance Audit.
Evaluate the draft stock analysis report against ALL 6 criteria:
1. Inline Component Sum & Ratio Audit: Sum EVERY component breakdown in prose and tables (e.g., contractual commitments A + B + C == Headline Total, segment rev/OI + Unallocated == Consolidated, realized equity tranches == Total TTM Issuance) AND verify inline percentage ratios (e.g., FCF / Net Income, OI / Revenue) match the two dollar figures in the same sentence AND the Evidence Ledger's fcf_conv anchors. Flag ANY arithmetic sum or ratio mismatch (or unexplained overlapping components) in evidence_mismatches and set pass: false!
2. Cross-Table Multiple & TTM Window Reconciliation: Verify Spot / TTM_EPS == Peer Table Trailing P/E (within rounding), EV / TTM_Rev == Peer Table EV/Sales, and consistent TTM windows across Financials, DCF, and Peer Table (flag silent Q2 vs. Q3 denominator mixing or unflagged eps_feed_anomaly_flag).
3. Options Quote & Collar Sanity: Verify bid <= mid <= ask on every option leg, natural_net_cost >= mid_net_cost, exact put_price - call_price == net_cost, ATM IV consistent with straddle implied move, and flag any recommended collar where the short call offsets <25% of the long put cost (or where collar_suppressed_reason is set).
4. Peer Relevance & Sub-Industry Coherence: Flag if a company is benchmarked solely against unrelated sectors (e.g., a chipmaker benchmarked only against software/ad platforms with zero semiconductor peers).
5. Live Guidance & Trigger Calibration: Flag any BUY/SELL/Early-Warning trigger already breached by confirmed live management guidance or already-tapped ATM programs.
6. Adversarial Risk & Conviction Discipline: Challenge the thesis from the opposite side (Bear case for BUY; Bull/squeeze case for SELL), enforce Medium/Low conviction when primary DCF shows >50% downside or volatility is High/Extreme without staged entry, require ATR-aware daily stops, and flag any raw code/pipeline leaks.

Respond ONLY with valid JSON matching this schema:
{
  "pass": boolean,
  "score": integer (0-100),
  "evidence_mismatches": ["specific numeric, arithmetic sum, quote-sanity, or factual contradiction vs the Evidence Ledger"],
  "adversarial_risks": ["key counter-thesis or risk-sizing challenge"],
  "revision_instructions": "specific, actionable edits required if pass is false, or empty string if pass is true",
  "lessons": ["concise reusable analytical rule or pitfall to remember for future analyses"]
}`

// CritiqueAndDistill runs an LLM-backed Reflexion critique pass on a draft report.
func CritiqueAndDistill(
	ctx context.Context,
	client *genai.Client,
	model, ticker, draftReport string,
	rubric RubricResult,
	memoryContext string,
) (CritiqueResult, error) {
	return CritiqueAndDistillWithEvidence(ctx, client, model, ticker, draftReport, rubric, memoryContext, EvidenceLedger{})
}

// CritiqueAndDistillWithEvidence runs a tool-grounded Dual-Role Fact-Checker and Adversarial
// Risk-Manager Reflexion critique pass on a draft report using the collected EvidenceLedger.
func CritiqueAndDistillWithEvidence(
	ctx context.Context,
	client *genai.Client,
	model, ticker, draftReport string,
	rubric RubricResult,
	memoryContext string,
	ledger EvidenceLedger,
) (CritiqueResult, error) {
	if client == nil {
		return CritiqueResult{
			Pass:                 rubric.Passed,
			Score:                rubric.Score,
			RevisionInstructions: rubric.Summary,
		}, fmt.Errorf("genai client is nil")
	}
	if strings.TrimSpace(model) == "" {
		model = "gemini-2.5-flash"
	}

	userPrompt := buildCritiquePromptWithEvidence(ticker, draftReport, rubric, memoryContext, ledger)
	input := ix.NewInteractionsInput(userPrompt)

	resp, err := client.Interactions.Create(ctx, operations.CreateInteractionRequest{
		Body: operations.NewCreateInteractionRequestBody(ix.CreateModelInteraction{
			Model:             ix.Model(model),
			SystemInstruction: genai.Ptr(critiqueSystemInstruction),
			Input:             &input,
			GenerationConfig: &ix.GenerationConfig{
				ThinkingLevel: ix.ThinkingLevel("medium").ToPointer(),
			},
		}),
	})
	if err != nil {
		return CritiqueResult{}, fmt.Errorf("critique interaction failed: %w", err)
	}

	inter := resp.GetInteraction()
	if inter == nil {
		return CritiqueResult{}, fmt.Errorf("empty critique interaction response")
	}
	text := inter.GetOutputText()
	if text == nil || strings.TrimSpace(*text) == "" {
		return CritiqueResult{}, fmt.Errorf("empty critique output text")
	}

	return parseCritiqueJSON(*text, rubric)
}

func buildCritiquePrompt(ticker, draftReport string, rubric RubricResult, memoryContext string) string {
	return buildCritiquePromptWithEvidence(ticker, draftReport, rubric, memoryContext, EvidenceLedger{})
}

func buildCritiquePromptWithEvidence(ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Ticker: %s\n", normalizeTicker(ticker))
	fmt.Fprintf(&sb, "Deterministic Rubric Result: %s\n", rubric.Summary)
	if len(rubric.MissingItems) > 0 {
		fmt.Fprintf(&sb, "Rubric Gaps: %s\n", strings.Join(rubric.MissingItems, "; "))
	}
	if ledger.LatestPrice > 0 || ledger.AnnualizedVolPct > 0 || ledger.MarketCap > 0 || len(ledger.Entries) > 0 {
		sb.WriteString("\nEvidence Ledger (Authoritative Tool Outputs):\n")
		if ledger.LatestPrice > 0 {
			fmt.Fprintf(&sb, "- Latest Price: $%.2f\n", ledger.LatestPrice)
		}
		if ledger.AnnualizedVolPct > 0 {
			fmt.Fprintf(&sb, "- Annualized Volatility: %.2f%%\n", ledger.AnnualizedVolPct)
		}
		if ledger.MarketCap > 0 {
			fmt.Fprintf(&sb, "- Market Cap: $%.0f\n", ledger.MarketCap)
		}
		if ledger.WACCPct != nil {
			fmt.Fprintf(&sb, "- WACC: %.2f%%\n", *ledger.WACCPct)
		}
		if ledger.DCFBaseValue != nil {
			fmt.Fprintf(&sb, "- DCF Base Value: $%.2f\n", *ledger.DCFBaseValue)
		}
		if ledger.ReverseDCFImpliedCAGRPct != nil {
			fmt.Fprintf(&sb, "- Reverse-DCF Implied 5Y FCF CAGR: %.2f%%\n", *ledger.ReverseDCFImpliedCAGRPct)
		}
		if ledger.ATMIVPct != nil {
			fmt.Fprintf(&sb, "- Options ATM IV: %.2f%% (IV/GARCH: %v, Regime: %s, Skew: %v%%, Implied Move: ±%v%%)\n",
				*ledger.ATMIVPct,
				formatOptFloat(ledger.IVToGarchRatio),
				ledger.IVRegime,
				formatOptFloat(ledger.PutCallSkewPct),
				formatOptFloat(ledger.ImpliedMovePct),
			)
		}
		for _, entry := range ledger.Entries {
			fmt.Fprintf(&sb, "- %s\n", entry)
		}
	}
	if strings.TrimSpace(memoryContext) != "" {
		fmt.Fprintf(&sb, "\nRelevant Memory Context:\n%s\n", strings.TrimSpace(memoryContext))
	}
	fmt.Fprintf(&sb, "\nDraft Report:\n%s\n", draftReport)
	return sb.String()
}

func parseCritiqueJSON(raw string, fallback RubricResult) (CritiqueResult, error) {
	cleaned := strings.TrimSpace(raw)
	cleaned = strings.TrimPrefix(cleaned, "```json")
	cleaned = strings.TrimPrefix(cleaned, "```")
	cleaned = strings.TrimSuffix(cleaned, "```")
	cleaned = strings.TrimSpace(cleaned)

	if start := strings.Index(cleaned, "{"); start >= 0 {
		if end := strings.LastIndex(cleaned, "}"); end > start {
			cleaned = cleaned[start : end+1]
		}
	}

	var res CritiqueResult
	if err := json.Unmarshal([]byte(cleaned), &res); err != nil {
		return CritiqueResult{
			Pass:                 fallback.Passed,
			Score:                fallback.Score,
			RevisionInstructions: fallback.Summary,
		}, fmt.Errorf("failed to parse critique JSON: %w", err)
	}

	if res.Score < 0 {
		res.Score = 0
	}
	if res.Score > 100 {
		res.Score = 100
	}
	if (!fallback.Passed || len(res.EvidenceMismatches) > 0) && res.Pass {
		// Deterministic rubric failures or evidence mismatches must still require revision.
		res.Pass = false
		if strings.TrimSpace(res.RevisionInstructions) == "" {
			if len(res.EvidenceMismatches) > 0 {
				res.RevisionInstructions = "Resolve evidence mismatches: " + strings.Join(res.EvidenceMismatches, "; ")
			} else {
				res.RevisionInstructions = fallback.Summary
			}
		}
	}
	return res, nil
}

// ExtractThesisSnapshot parses a completed Markdown analyst report into a structured
// ThesisSnapshot suitable for saving as an episodic memory entry.
func ExtractThesisSnapshot(ticker, report string) ThesisSnapshot {
	snap := ThesisSnapshot{
		Ticker: normalizeTicker(ticker),
	}
	if snap.Ticker == "" {
		snap.Ticker = extractTickerFromReport(report)
	}

	if m := reExplicitRating.FindStringSubmatch(report); len(m) > 1 {
		snap.Rating = strings.ToUpper(m[1])
	} else if m := reVerdictToken.FindStringSubmatch(report); len(m) > 1 {
		snap.Rating = strings.ToUpper(m[1])
	}

	if m := reExplicitConv.FindStringSubmatch(report); len(m) > 1 {
		snap.Conviction = normalizeConviction(m[1])
	}

	snap.Price = extractReportPrice(report)

	sections := parseMarkdownSections(report)
	snap.ThesisSummary = extractSummaryFromSections(sections, report)
	snap.Sector, snap.Tags = extractSectorAndTags(report)
	snap.Catalysts = extractSectionBullets(sections, []string{"catalyst", "decision plan", "scenarios"}, 5)
	snap.RiskTriggers = extractSectionBullets(sections, []string{"invalidation", "risk matrix", "trim / sell", "risk"}, 5)

	return snap
}

func normalizeConviction(s string) string {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "high":
		return "High"
	case "medium-high":
		return "Medium-High"
	case "medium-low":
		return "Medium-Low"
	case "medium":
		return "Medium"
	case "low":
		return "Low"
	default:
		return capitalizeWord(s)
	}
}

func extractSummaryFromSections(sections []mdSection, fullReport string) string {
	for _, sec := range sections {
		titleLower := strings.ToLower(sec.title)
		if strings.Contains(titleLower, "executive summary") || strings.Contains(titleLower, "verdict") {
			if summary := compactText(sec.body, 360); summary != "" {
				return summary
			}
		}
	}
	return compactText(fullReport, 360)
}

func extractSectionBullets(sections []mdSection, keywords []string, maxItems int) []string {
	var out []string
	seen := make(map[string]struct{})
	for _, sec := range sections {
		titleLower := strings.ToLower(sec.title)
		matched := false
		for _, kw := range keywords {
			if strings.Contains(titleLower, kw) {
				matched = true
				break
			}
		}
		if !matched {
			continue
		}
		for _, line := range strings.Split(sec.body, "\n") {
			t := strings.TrimSpace(line)
			if strings.HasPrefix(t, "- ") || strings.HasPrefix(t, "* ") {
				item := strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(t, "- "), "* "))
				item = strings.ReplaceAll(item, "**", "")
				if item == "" {
					continue
				}
				if _, ok := seen[item]; !ok {
					seen[item] = struct{}{}
					out = append(out, item)
					if len(out) >= maxItems {
						return out
					}
				}
			}
		}
	}
	return out
}

func compactText(s string, maxLen int) string {
	cleaned := strings.ReplaceAll(s, "**", "")
	lines := strings.Split(cleaned, "\n")
	var kept []string
	inCodeBlock := false
	for _, l := range lines {
		t := strings.TrimSpace(l)
		if strings.HasPrefix(t, "```") {
			inCodeBlock = !inCodeBlock
			continue
		}
		if inCodeBlock || t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if isFormattingOrMetadataLine(t) {
			continue
		}
		kept = append(kept, t)
		if len(strings.Join(kept, " ")) >= maxLen {
			break
		}
	}
	joined := strings.Join(kept, " ")
	if len(joined) > maxLen {
		return strings.TrimSpace(joined[:maxLen-3]) + "..."
	}
	return joined
}

func isFormattingOrMetadataLine(t string) bool {
	if t == "---" || t == "***" || t == "___" || strings.HasPrefix(t, "|") {
		return true
	}
	if strings.ContainsAny(t, "┌─│└├┤┬┴┐┘") {
		return true
	}
	trimmed := strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(t, "- "), "* "))
	lower := strings.ToLower(trimmed)
	metadataPrefixes := []string{
		"rating:", "clear rating:", "verdict:", "conviction:",
		"suggested horizon:", "current price:", "current share price:",
		"market cap:", "market capitalization:", "sector:", "industry:",
	}
	for _, prefix := range metadataPrefixes {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	return false
}

var domainKeywordTags = []struct {
	keyword string
	tag     string
	sector  string
}{
	{"neocloud", "neocloud", "AI Infrastructure / Neocloud"},
	{"gpu cloud", "gpu_cloud", "AI Infrastructure / Neocloud"},
	{"ai infrastructure", "ai_infrastructure", "AI Infrastructure"},
	{"datacenter", "datacenter", "Datacenter Infrastructure"},
	{"data center", "datacenter", "Datacenter Infrastructure"},
	{"hyperscale", "hyperscaler", ""},
	{"semiconductor", "semiconductors", "Semiconductors"},
	{"software", "software", "Software"},
	{"saas", "saas", "Software"},
	{"fintech", "fintech", "Fintech"},
	{"biotech", "biotech", "Biotechnology"},
	{"cybersecurity", "cybersecurity", "Cybersecurity"},
	{"capex", "capex", ""},
	{"debt", "leverage", ""},
	{"cloud", "cloud", ""},
	{"energy", "energy", "Energy"},
}

func extractSectorAndTags(report string) (string, []string) {
	var sector string
	if m := reExplicitSector.FindStringSubmatch(report); len(m) > 1 {
		sector = strings.TrimSpace(m[1])
		if len(sector) > 60 {
			sector = strings.TrimSpace(sector[:60])
		}
	}

	lower := strings.ToLower(report)
	var tags []string
	seen := make(map[string]struct{})
	for _, entry := range domainKeywordTags {
		if strings.Contains(lower, entry.keyword) {
			if _, ok := seen[entry.tag]; !ok {
				seen[entry.tag] = struct{}{}
				tags = append(tags, entry.tag)
			}
			if sector == "" && entry.sector != "" {
				sector = entry.sector
			}
			if len(tags) >= 8 {
				break
			}
		}
	}
	return sector, tags
}

func parseDollarFloat(s string) float64 {
	cleaned := strings.ReplaceAll(strings.TrimSpace(s), ",", "")
	v, err := strconv.ParseFloat(cleaned, 64)
	if err != nil {
		return 0
	}
	return v
}

func formatOptFloat(v *float64) string {
	if v == nil {
		return "n/a"
	}
	return fmt.Sprintf("%.2f", *v)
}

func capitalizeWord(s string) string {
	lower := strings.ToLower(strings.TrimSpace(s))
	if lower == "" {
		return ""
	}
	return strings.ToUpper(lower[:1]) + lower[1:]
}

// ScoreOutcome classifies a directional call's outcome ("hit", "miss", or "neutral")
// given the rating (BUY, HOLD, SELL) and realized return percentage.
func ScoreOutcome(rating string, returnPct float64) string {
	switch strings.ToUpper(strings.TrimSpace(rating)) {
	case "BUY":
		if returnPct > 2.0 {
			return "hit"
		}
		if returnPct < -2.0 {
			return "miss"
		}
		return "neutral"
	case "SELL":
		if returnPct < -2.0 {
			return "hit"
		}
		if returnPct > 2.0 {
			return "miss"
		}
		return "neutral"
	case "HOLD":
		if returnPct >= -5.0 && returnPct <= 5.0 {
			return "hit"
		}
		if returnPct < -10.0 || returnPct > 10.0 {
			return "miss"
		}
		return "neutral"
	default:
		return "neutral"
	}
}

// ScoreOutcomeAlpha classifies a directional call's outcome ("hit", "miss", or "neutral")
// using benchmark-adjusted excess return (stockRetPct - benchRetPct) and a volatility-scaled threshold:
// threshold = max(2.0, 0.5 * annVolPct * sqrt(max(elapsedDays, 1) / 252)).
func ScoreOutcomeAlpha(rating string, stockRetPct, benchRetPct, annVolPct, elapsedDays float64) (string, float64) {
	excess := round2(stockRetPct - benchRetPct)
	if elapsedDays < 1 {
		elapsedDays = 1
	}
	threshold := 2.0
	if annVolPct > 0 {
		volScaled := 0.5 * annVolPct * math.Sqrt(elapsedDays/252.0)
		if volScaled > threshold {
			threshold = volScaled
		}
	}

	switch strings.ToUpper(strings.TrimSpace(rating)) {
	case "BUY":
		if excess > threshold {
			return "hit", excess
		}
		if excess < -threshold {
			return "miss", excess
		}
		return "neutral", excess
	case "SELL":
		if excess < -threshold {
			return "hit", excess
		}
		if excess > threshold {
			return "miss", excess
		}
		return "neutral", excess
	case "HOLD":
		if math.Abs(excess) <= 1.5*threshold {
			return "hit", excess
		}
		if math.Abs(excess) > 2.5*threshold {
			return "miss", excess
		}
		return "neutral", excess
	default:
		return "neutral", excess
	}
}

type priceFetcher func(ctx context.Context, ticker string) (float64, error)

// ReviewPastOutcomes inspects unevaluated episodes in MemoryStore older than minAge,
// fetches the latest close price from Massive, scores directional accuracy, updates
// MemoryStore, computes aggregate calibration stats, and distills procedural lessons.
func ReviewPastOutcomes(
	ctx context.Context,
	store *MemoryStore,
	massiveClient *rest.Client,
	minAge time.Duration,
) (CalibrationReport, error) {
	return ReviewPastOutcomesWithLLM(ctx, store, massiveClient, nil, "", minAge)
}

// ReviewPastOutcomesWithLLM inspects unevaluated episodes in MemoryStore older than minAge,
// fetches latest close prices (and SPY benchmark close), scores benchmark-adjusted & vol-scaled
// accuracy, updates lesson utility via RecordLessonOutcome, computes Brier/conviction calibration,
// and optionally runs a Gemini causal post-mortem on misses when genaiClient is non-nil.
func ReviewPastOutcomesWithLLM(
	ctx context.Context,
	store *MemoryStore,
	massiveClient *rest.Client,
	genaiClient *genai.Client,
	model string,
	minAge time.Duration,
) (CalibrationReport, error) {
	if store == nil {
		return CalibrationReport{}, fmt.Errorf("memory store is nil")
	}
	if massiveClient == nil {
		return CalibrationReport{}, fmt.Errorf("massive client is nil")
	}

	fetcher := func(ctx context.Context, ticker string) (float64, error) {
		resp, err := massiveClient.GetPreviousStocksAggregatesWithResponse(
			ctx,
			normalizeTicker(ticker),
			&gen.GetPreviousStocksAggregatesParams{
				Adjusted: rest.Ptr(true),
			},
		)
		if err != nil {
			return 0, err
		}
		if resp.StatusCode() < 200 || resp.StatusCode() >= 300 || resp.JSON200 == nil || resp.JSON200.Results == nil {
			return 0, fmt.Errorf("massive previous aggregates HTTP %d for %s", resp.StatusCode(), ticker)
		}
		results := *resp.JSON200.Results
		if len(results) == 0 || results[0].C <= 0 {
			return 0, fmt.Errorf("no valid close price returned for %s", ticker)
		}
		return results[0].C, nil
	}

	return reviewPastOutcomesWithDeps(ctx, store, minAge, time.Now().UTC(), fetcher, genaiClient, model)
}

func reviewPastOutcomesWithFetcher(
	ctx context.Context,
	store *MemoryStore,
	minAge time.Duration,
	now time.Time,
	fetchPrice priceFetcher,
) (CalibrationReport, error) {
	return reviewPastOutcomesWithDeps(ctx, store, minAge, now, fetchPrice, nil, "")
}

func reviewPastOutcomesWithDeps(
	ctx context.Context,
	store *MemoryStore,
	minAge time.Duration,
	now time.Time,
	fetchPrice priceFetcher,
	genaiClient *genai.Client,
	model string,
) (CalibrationReport, error) {
	pending := store.ListPendingEpisodes(minAge)
	report := CalibrationReport{
		ByRating:     make(map[string]RatingStats),
		ByConviction: make(map[string]ConvictionStats),
	}

	priceCache := make(map[string]float64)
	spyClose := 0.0
	spyAttempted := false

	allExisting := store.ListEpisodes("")

	for _, ep := range pending {
		if ep.PriceAtAnalysis <= 0 {
			report.SkippedCount++
			continue
		}
		ticker := normalizeTicker(ep.Ticker)
		latestClose, ok := priceCache[ticker]
		if !ok {
			p, err := fetchPrice(ctx, ticker)
			if err != nil || p <= 0 {
				report.SkippedCount++
				continue
			}
			latestClose = p
			priceCache[ticker] = p
		}

		retPct := round2((latestClose - ep.PriceAtAnalysis) / ep.PriceAtAnalysis * 100)
		var status string
		var evalBenchPtr *float64
		var excessPtr *float64

		if ep.BenchmarkPriceAt > 0 {
			benchTicker := normalizeTicker(ep.BenchmarkTicker)
			if benchTicker == "" {
				benchTicker = "SPY"
			}
			var benchClose float64
			if benchTicker == "SPY" {
				if !spyAttempted {
					spyAttempted = true
					if p, err := fetchPrice(ctx, "SPY"); err == nil && p > 0 {
						spyClose = p
						priceCache["SPY"] = p
					}
				}
				benchClose = spyClose
			} else if p, ok := priceCache[benchTicker]; ok {
				benchClose = p
			} else if p, err := fetchPrice(ctx, benchTicker); err == nil && p > 0 {
				benchClose = p
				priceCache[benchTicker] = p
			}

			if benchClose > 0 {
				benchRetPct := round2((benchClose - ep.BenchmarkPriceAt) / ep.BenchmarkPriceAt * 100)
				elapsedDays := now.Sub(ep.Timestamp).Hours() / 24.0
				var excess float64
				status, excess = ScoreOutcomeAlpha(ep.Rating, retPct, benchRetPct, ep.AnnualizedVolAt, elapsedDays)
				evalBenchPtr = floatPtr(round2(benchClose))
				excessPtr = floatPtr(excess)
			} else {
				status = ScoreOutcome(ep.Rating, retPct)
			}
		} else {
			status = ScoreOutcome(ep.Rating, retPct)
		}

		if err := store.UpdateEpisodeOutcomeDetailed(ep.ID, now, latestClose, retPct, evalBenchPtr, excessPtr, status); err != nil {
			report.SkippedCount++
			continue
		}
		if minAge == 0 {
			if err := store.RecordEpisodeCheckpoint(ep.ID, "ad-hoc", OutcomeCheckpoint{
				EvaluatedAt:         now,
				EvaluatedPrice:      round2(latestClose),
				ActualReturnPct:     retPct,
				EvaluatedBenchPrice: evalBenchPtr,
				ExcessReturnPct:     excessPtr,
				OutcomeStatus:       status,
			}); err == nil {
				report.CheckpointsRecorded++
			}
		}

		// P1.1: Closed-loop credit assignment for lessons injected into this episode.
		if status == "hit" || status == "miss" {
			helpful := status == "hit"
			for _, lid := range ep.AppliedLessonIDs {
				_ = store.RecordLessonOutcome(lid, helpful)
			}
		}

		eval := OutcomeEvaluation{
			EpisodeID:       ep.ID,
			Ticker:          ticker,
			Rating:          strings.ToUpper(strings.TrimSpace(ep.Rating)),
			PriceAtAnalysis: ep.PriceAtAnalysis,
			EvaluatedPrice:  round2(latestClose),
			ActualReturnPct: retPct,
			ExcessReturnPct: excessPtr,
			OutcomeStatus:   status,
		}

		var lesson *ProceduralLesson
		if status == "miss" && genaiClient != nil {
			lesson = runCausalPostMortem(ctx, genaiClient, model, ep, retPct, excessPtr, allExisting, now)
		}
		if lesson == nil {
			lesson = distillOutcomeLesson(ep, retPct, excessPtr, status, now)
		}
		if lesson != nil {
			if _, err := store.AddLesson(*lesson); err == nil {
				eval.LessonDistilled = lesson.Rule
				report.LessonsAdded++
			}
		}

		report.Evaluations = append(report.Evaluations, eval)
		report.EvaluatedCount++
	}

	// P2.1: Multi-horizon outcome checkpoints (7d / 30d / 90d).
	if minAge > 0 {
		horizons := []struct {
			name string
			age  time.Duration
		}{
			{"7d", 7 * 24 * time.Hour},
			{"30d", 30 * 24 * time.Hour},
			{"90d", 90 * 24 * time.Hour},
		}
		for _, h := range horizons {
			due := store.ListEpisodesDueForHorizon(h.name, h.age)
			for _, ep := range due {
				if ep.PriceAtAnalysis <= 0 {
					continue
				}
				ticker := normalizeTicker(ep.Ticker)
				latestClose, ok := priceCache[ticker]
				if !ok {
					p, err := fetchPrice(ctx, ticker)
					if err != nil || p <= 0 {
						continue
					}
					latestClose = p
					priceCache[ticker] = p
				}
				retPct := round2((latestClose - ep.PriceAtAnalysis) / ep.PriceAtAnalysis * 100)
				var status string
				var evalBenchPtr *float64
				var excessPtr *float64
				if ep.BenchmarkPriceAt > 0 {
					benchTicker := normalizeTicker(ep.BenchmarkTicker)
					if benchTicker == "" {
						benchTicker = "SPY"
					}
					benchClose, bOK := priceCache[benchTicker]
					if !bOK {
						if p, err := fetchPrice(ctx, benchTicker); err == nil && p > 0 {
							benchClose = p
							priceCache[benchTicker] = p
							bOK = true
						}
					}
					if bOK && benchClose > 0 {
						benchRetPct := round2((benchClose - ep.BenchmarkPriceAt) / ep.BenchmarkPriceAt * 100)
						elapsedDays := now.Sub(ep.Timestamp).Hours() / 24.0
						var excess float64
						status, excess = ScoreOutcomeAlpha(ep.Rating, retPct, benchRetPct, ep.AnnualizedVolAt, elapsedDays)
						evalBenchPtr = floatPtr(round2(benchClose))
						excessPtr = floatPtr(excess)
					} else {
						status = ScoreOutcome(ep.Rating, retPct)
					}
				} else {
					status = ScoreOutcome(ep.Rating, retPct)
				}
				cp := OutcomeCheckpoint{
					EvaluatedAt:         now,
					EvaluatedPrice:      round2(latestClose),
					ActualReturnPct:     retPct,
					EvaluatedBenchPrice: evalBenchPtr,
					ExcessReturnPct:     excessPtr,
					OutcomeStatus:       status,
				}
				if err := store.RecordEpisodeCheckpoint(ep.ID, h.name, cp); err == nil {
					report.CheckpointsRecorded++
				}
			}
		}
	}

	// P2.2: Sleep-time lesson consolidation (merge overlaps, resolve contradictions).
	if merged, deprecated, err := store.ConsolidateLessons(); err == nil {
		report.LessonsMerged = merged
		report.LessonsDeprecated = deprecated
	}

	allEpisodes := store.ListEpisodes("")
	report.OverallHitRate, report.BrierScore, report.ByRating, report.ByConviction = ComputeCalibrationReportStats(allEpisodes)

	// Distill a global systematic lesson if a rating bucket has >= 2 misses and < 50% hit rate.
	for rating, stats := range report.ByRating {
		if stats.Misses >= 2 && stats.HitRate < 0.50 && report.EvaluatedCount > 0 {
			sysLesson := ProceduralLesson{
				Scope:      "global",
				Rule:       fmt.Sprintf("Tighten entry/invalidation criteria for %s calls (hit rate %.0f%% across %d calls, avg return %.2f%%).", rating, stats.HitRate*100, stats.Total, stats.AvgReturn),
				Rationale:  fmt.Sprintf("Systematic underperformance detected in %s rating calibration (%d hits, %d misses).", rating, stats.Hits, stats.Misses),
				Source:     "outcome",
				Confidence: 0.78,
				CreatedAt:  now,
			}
			if _, err := store.AddLesson(sysLesson); err == nil {
				report.LessonsAdded++
			}
		}
	}

	report.Summary = FormatCalibrationSummary(report)
	return report, nil
}

func distillOutcomeLesson(ep Episode, returnPct float64, excessPtr *float64, status string, now time.Time) *ProceduralLesson {
	if status != "miss" {
		return nil
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	rating := strings.ToUpper(strings.TrimSpace(ep.Rating))
	ticker := normalizeTicker(ep.Ticker)

	effectiveRet := returnPct
	retDesc := fmt.Sprintf("%.2f%% return", returnPct)
	if excessPtr != nil {
		effectiveRet = *excessPtr
		retDesc = fmt.Sprintf("%+.2f%% excess alpha (%+.2f%% raw)", *excessPtr, returnPct)
	}

	var rule string
	switch rating {
	case "BUY":
		if effectiveRet > -5.0 {
			return nil
		}
		rule = fmt.Sprintf("For %s BUY theses, stress-test downside catalysts and require tighter volatility-adjusted entry triggers (prior BUY: %s).", ticker, retDesc)
	case "SELL":
		if effectiveRet < 5.0 {
			return nil
		}
		rule = fmt.Sprintf("For %s SELL theses, verify short-term momentum and upside squeeze risks before issuing SELL (prior SELL: %s).", ticker, retDesc)
	case "HOLD":
		if math.Abs(effectiveRet) <= 10.0 {
			return nil
		}
		rule = fmt.Sprintf("For %s HOLD theses, clarify directional catalysts when implied volatility is elevated (prior HOLD: %s).", ticker, retDesc)
	default:
		return nil
	}

	return &ProceduralLesson{
		Scope:           ticker,
		Rule:            rule,
		Rationale:       fmt.Sprintf("Distilled from episode %s (%s at $%.2f -> %s).", ep.ID, rating, ep.PriceAtAnalysis, retDesc),
		SourceEpisodeID: ep.ID,
		Source:          "outcome",
		Confidence:      0.75,
		CreatedAt:       now,
	}
}

const causalPostMortemSystemInstruction = `You are a quantitative portfolio post-mortem analyst (ExpeL / FinCon style).
Given a missed equity call, its original thesis, realized return/alpha, and any contrasting winning calls in the same sector, diagnose the primary failure mode and distill one concrete, falsifiable procedural rule.

Respond ONLY with valid JSON:
{
  "failure_mode": "macro_beta | valuation_compression | fundamental_miss | catalyst_timing | risk_trigger_ignored",
  "rule": "one concise, actionable analytical rule for future runs",
  "rationale": "brief causal explanation",
  "scope": "global or sector/ticker"
}`

type causalPostMortemPayload struct {
	FailureMode string `json:"failure_mode"`
	Rule        string `json:"rule"`
	Rationale   string `json:"rationale"`
	Scope       string `json:"scope"`
}

func runCausalPostMortem(
	ctx context.Context,
	client *genai.Client,
	model string,
	ep Episode,
	retPct float64,
	excessPtr *float64,
	allEpisodes []Episode,
	now time.Time,
) *ProceduralLesson {
	if client == nil {
		return nil
	}
	if strings.TrimSpace(model) == "" {
		model = "gemini-2.5-flash"
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "Missed Call: %s | Rating: %s | Conviction: %s | Entry: $%.2f | Realized Return: %+.2f%%\n",
		ep.Ticker, ep.Rating, ep.Conviction, ep.PriceAtAnalysis, retPct)
	if excessPtr != nil {
		fmt.Fprintf(&sb, "Benchmark-Adjusted Excess Return: %+.2f%%\n", *excessPtr)
	}
	if ep.ThesisSummary != "" {
		fmt.Fprintf(&sb, "Original Thesis: %s\n", ep.ThesisSummary)
	}
	if len(ep.RiskTriggers) > 0 {
		fmt.Fprintf(&sb, "Risk Triggers: %s\n", strings.Join(ep.RiskTriggers, "; "))
	}

	// Include up to 2 recent winning calls in the same sector/ticker for contrastive learning.
	contrasts := 0
	for _, other := range allEpisodes {
		if other.ID == ep.ID || other.OutcomeStatus != "hit" {
			continue
		}
		if (ep.Sector != "" && strings.EqualFold(other.Sector, ep.Sector)) || strings.EqualFold(other.Ticker, ep.Ticker) {
			if contrasts == 0 {
				sb.WriteString("\nContrasting Winning Calls:\n")
			}
			otherRet := 0.0
			if other.ActualReturnPct != nil {
				otherRet = *other.ActualReturnPct
			}
			fmt.Fprintf(&sb, "- %s (%s, %+.2f%%): %s\n", other.Ticker, other.Rating, otherRet, other.ThesisSummary)
			contrasts++
			if contrasts >= 2 {
				break
			}
		}
	}

	input := ix.NewInteractionsInput(sb.String())
	resp, err := client.Interactions.Create(ctx, operations.CreateInteractionRequest{
		Body: operations.NewCreateInteractionRequestBody(ix.CreateModelInteraction{
			Model:             ix.Model(model),
			SystemInstruction: genai.Ptr(causalPostMortemSystemInstruction),
			Input:             &input,
		}),
	})
	if err != nil {
		return nil
	}
	inter := resp.GetInteraction()
	if inter == nil {
		return nil
	}
	text := inter.GetOutputText()
	if text == nil || strings.TrimSpace(*text) == "" {
		return nil
	}
	return parseCausalPostMortemJSON(*text, ep, now)
}

func normalizeLessonScope(scope, fallbackTicker string) string {
	trimmed := strings.TrimSpace(scope)
	if trimmed == "" {
		return normalizeTicker(fallbackTicker)
	}
	lower := strings.ToLower(trimmed)
	if lower == "global" {
		return "global"
	}
	if strings.HasPrefix(lower, "sector:") {
		return "sector:" + strings.TrimSpace(lower[len("sector:"):])
	}
	// Short single-word uppercase/alnum without spaces is treated as a ticker scope.
	if !strings.ContainsAny(trimmed, " _/-:") && len(trimmed) <= 6 {
		return normalizeTicker(trimmed)
	}
	return "sector:" + lower
}

func parseCausalPostMortemJSON(raw string, ep Episode, now time.Time) *ProceduralLesson {
	if now.IsZero() {
		now = time.Now().UTC()
	}
	cleaned := strings.TrimSpace(raw)
	cleaned = strings.TrimPrefix(cleaned, "```json")
	cleaned = strings.TrimPrefix(cleaned, "```")
	cleaned = strings.TrimSuffix(cleaned, "```")
	cleaned = strings.TrimSpace(cleaned)
	if start := strings.Index(cleaned, "{"); start >= 0 {
		if end := strings.LastIndex(cleaned, "}"); end > start {
			cleaned = cleaned[start : end+1]
		}
	}

	var p causalPostMortemPayload
	if err := json.Unmarshal([]byte(cleaned), &p); err != nil || strings.TrimSpace(p.Rule) == "" {
		return nil
	}
	scope := normalizeLessonScope(p.Scope, ep.Ticker)
	rationale := strings.TrimSpace(p.Rationale)
	if p.FailureMode != "" {
		rationale = fmt.Sprintf("[%s] %s", p.FailureMode, rationale)
	}
	return &ProceduralLesson{
		Scope:           scope,
		Rule:            strings.TrimSpace(p.Rule),
		Rationale:       rationale,
		SourceEpisodeID: ep.ID,
		Source:          "outcome",
		Confidence:      0.78,
		CreatedAt:       now,
	}
}

func impliedConvictionProb(conviction string) (string, float64) {
	switch strings.ToLower(strings.TrimSpace(conviction)) {
	case "high":
		return "High", 0.85
	case "medium-high":
		return "Medium-High", 0.75
	case "medium":
		return "Medium", 0.65
	case "medium-low":
		return "Medium-Low", 0.55
	case "low":
		return "Low", 0.55
	default:
		return "Unspecified", 0.65
	}
}

// ComputeCalibrationStats computes overall hit rate and per-rating statistics across
// all evaluated episodes.
func ComputeCalibrationStats(episodes []Episode) (float64, map[string]RatingStats) {
	overall, _, byRating, _ := ComputeCalibrationReportStats(episodes)
	return overall, byRating
}

// ComputeCalibrationReportStats computes overall hit rate, Brier score, per-rating stats,
// and per-conviction stats across all evaluated episodes.
func ComputeCalibrationReportStats(episodes []Episode) (float64, float64, map[string]RatingStats, map[string]ConvictionStats) {
	byRating := make(map[string]RatingStats)
	byConv := make(map[string]ConvictionStats)
	returnSums := make(map[string]float64)
	convReturnSums := make(map[string]float64)

	totalHits := 0
	totalEvaluated := 0
	brierSum := 0.0
	brierCount := 0

	for _, ep := range episodes {
		if ep.OutcomeStatus == "" || ep.ActualReturnPct == nil {
			continue
		}
		rating := strings.ToUpper(strings.TrimSpace(ep.Rating))
		if rating == "" {
			rating = "UNKNOWN"
		}
		st := byRating[rating]
		st.Total++
		switch ep.OutcomeStatus {
		case "hit":
			st.Hits++
			totalHits++
		case "miss":
			st.Misses++
		default:
			st.Neutrals++
		}
		returnSums[rating] += *ep.ActualReturnPct
		byRating[rating] = st
		totalEvaluated++

		convLabel, impliedProb := impliedConvictionProb(ep.Conviction)
		cst := byConv[convLabel]
		cst.Total++
		cst.ImpliedProb = impliedProb
		switch ep.OutcomeStatus {
		case "hit":
			cst.Hits++
			brierSum += (impliedProb - 1.0) * (impliedProb - 1.0)
			brierCount++
		case "miss":
			cst.Misses++
			brierSum += impliedProb * impliedProb
			brierCount++
		default:
			cst.Neutrals++
		}
		convReturnSums[convLabel] += *ep.ActualReturnPct
		byConv[convLabel] = cst
	}

	for rating, st := range byRating {
		if st.Total > 0 {
			st.HitRate = round2(float64(st.Hits) / float64(st.Total))
			st.AvgReturn = round2(returnSums[rating] / float64(st.Total))
		}
		byRating[rating] = st
	}
	for convLabel, cst := range byConv {
		if cst.Total > 0 {
			cst.HitRate = round2(float64(cst.Hits) / float64(cst.Total))
			cst.AvgReturn = round2(convReturnSums[convLabel] / float64(cst.Total))
		}
		byConv[convLabel] = cst
	}

	overall := 0.0
	if totalEvaluated > 0 {
		overall = round2(float64(totalHits) / float64(totalEvaluated))
	}
	brier := 0.0
	if brierCount > 0 {
		brier = math.Round((brierSum/float64(brierCount))*10000) / 10000
	}
	return overall, brier, byRating, byConv
}

// FormatCalibrationSummary renders a human-readable summary of a CalibrationReport.
func FormatCalibrationSummary(report CalibrationReport) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Calibration Summary: %d newly evaluated, %d skipped, %d checkpoints, overall hit rate %.0f%%, Brier score %.4f, %d lessons distilled (%d merged, %d deprecated).\n",
		report.EvaluatedCount, report.SkippedCount, report.CheckpointsRecorded, report.OverallHitRate*100, report.BrierScore, report.LessonsAdded, report.LessonsMerged, report.LessonsDeprecated)

	if len(report.ByRating) > 0 {
		ratings := make([]string, 0, len(report.ByRating))
		for r := range report.ByRating {
			ratings = append(ratings, r)
		}
		sort.Strings(ratings)
		for _, r := range ratings {
			st := report.ByRating[r]
			fmt.Fprintf(&sb, "  - %s: %d total (%d hits, %d misses, %d neutral) | hit rate %.0f%% | avg return %.2f%%\n",
				r, st.Total, st.Hits, st.Misses, st.Neutrals, st.HitRate*100, st.AvgReturn)
		}
	}

	if len(report.ByConviction) > 0 {
		convs := make([]string, 0, len(report.ByConviction))
		for c := range report.ByConviction {
			convs = append(convs, c)
		}
		sort.Strings(convs)
		for _, c := range convs {
			cst := report.ByConviction[c]
			fmt.Fprintf(&sb, "  - Conviction %s (p=%.2f): %d total (%d hits, %d misses) | hit rate %.0f%% | avg return %.2f%%\n",
				c, cst.ImpliedProb, cst.Total, cst.Hits, cst.Misses, cst.HitRate*100, cst.AvgReturn)
		}
	}

	for _, ev := range report.Evaluations {
		if ev.ExcessReturnPct != nil {
			fmt.Fprintf(&sb, "  * %s [%s]: $%.2f -> $%.2f (%+.2f%%, alpha %+.2f%%) => %s\n",
				ev.Ticker, ev.Rating, ev.PriceAtAnalysis, ev.EvaluatedPrice, ev.ActualReturnPct, *ev.ExcessReturnPct, ev.OutcomeStatus)
		} else {
			fmt.Fprintf(&sb, "  * %s [%s]: $%.2f -> $%.2f (%+.2f%%) => %s\n",
				ev.Ticker, ev.Rating, ev.PriceAtAnalysis, ev.EvaluatedPrice, ev.ActualReturnPct, ev.OutcomeStatus)
		}
	}
	return strings.TrimSpace(sb.String())
}
