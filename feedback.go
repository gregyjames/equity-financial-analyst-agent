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
	LatestPrice      float64  `json:"latest_price,omitempty"`
	AnnualizedVolPct float64  `json:"annualized_vol_pct,omitempty"`
	MarketCap        float64  `json:"market_cap,omitempty"`
	Entries          []string `json:"entries,omitempty"`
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
	EvaluatedCount int                        `json:"evaluated_count"`
	SkippedCount   int                        `json:"skipped_count"`
	OverallHitRate float64                    `json:"overall_hit_rate"`
	BrierScore     float64                    `json:"brier_score"`
	ByRating       map[string]RatingStats     `json:"by_rating"`
	ByConviction   map[string]ConvictionStats `json:"by_conviction,omitempty"`
	Evaluations    []OutcomeEvaluation        `json:"evaluations"`
	LessonsAdded   int                        `json:"lessons_added"`
	Summary        string                     `json:"summary"`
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
	reDollarAmount     = regexp.MustCompile(`\$([0-9,]+(?:\.[0-9]+)?)`)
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
		title := strings.TrimSpace(report[loc[4]:loc[5]])
		bodyStart := loc[1]
		bodyEnd := len(report)
		if i+1 < len(locs) {
			bodyEnd = locs[i+1][0]
		}
		body := strings.TrimSpace(report[bodyStart:bodyEnd])
		sections = append(sections, mdSection{title: title, body: body})
	}
	return sections
}

func extractReportPrice(report string) float64 {
	if m := reExplicitPrice.FindStringSubmatch(report); len(m) > 1 {
		return parseDollarFloat(m[1])
	}
	if m := reDollarAmount.FindStringSubmatch(report); len(m) > 1 {
		return parseDollarFloat(m[1])
	}
	return 0
}

func matchSection(spec rubricSectionSpec, sections []mdSection, lowerReport string) (found bool, nonEmpty bool) {
	for _, sec := range sections {
		titleLower := strings.ToLower(sec.title)
		for _, re := range spec.patterns {
			if re.MatchString(titleLower) {
				found = true
				if len(strings.TrimSpace(sec.body)) >= 20 {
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

const critiqueSystemInstruction = `You are a dual-role institutional equity research verifier and adversarial Risk Manager performing a Reflexion critique pass.
Evaluate the draft stock analysis report against:
1. Fact-Check vs. Evidence Ledger: Flag any price, return, volatility, market cap, or financial metric in the draft that contradicts the Evidence Ledger.
2. Adversarial Bear / Risk-Manager Stress Test: Challenge the thesis from the opposite side (Bear case for BUY; Bull/squeeze case for SELL) and flag Conviction-vs-Volatility mismatches (e.g., High conviction on a High/Extreme volatility stock without staged entry or hard invalidation triggers).
3. Completeness & Memory Alignment: Verify all 6 required sections and alignment with past memory context/lessons.

Respond ONLY with valid JSON matching this schema:
{
  "pass": boolean,
  "score": integer (0-100),
  "evidence_mismatches": ["specific numeric or factual contradiction vs the Evidence Ledger"],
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
