package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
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
1. Always call get_current_time first before resolving relative dates (YTD, LTM, recent quarters, recent news).
2. Batch independent tool calls together in parallel to gather complete evidence efficiently:
   - Market profile & quantitative volatility: get_ticker_overview, get_stock_snapshot, analyze_price_volatility
   - Fundamentals & capital return: get_financials (income_statement, balance_sheet, cash_flow), get_financial_ratios, get_corporate_actions, get_related_tickers
   - Qualitative filings, news & insider signals: get_10k_sections (business and risk_factors), get_8k_filings, get_stock_news, get_insider_activity
   - Technicals, positioning & macro: get_technical_indicators (rsi, macd), get_short_interest, get_macro_context (treasury_yields)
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
   - Current Price, Market Cap, and 3–5 bullet investment thesis
2. **Performance Analysis**
   - Price returns (1W, 1M, 3M, 6M, 1Y) & trend vs 50D/200D SMA
   - Revenue, margin, EPS, free cash flow, and balance-sheet trajectory
   - Valuation & peer context using ratios and related tickers
3. **Competitive Moat Analysis**
   - Moat Rating (**Wide** / **Narrow** / **None**) and Moat Trend (**Widening** / **Stable** / **Eroding**)
   - Evidence-backed assessment across the 5 moat pillars: Switching Costs, Network Effects, Intangible Assets (Brand/IP/Patents), Cost Advantage, and Efficient Scale (citing 10-K business details and profitability ratios)
4. **Volatility Profile & Navigation Playbook**
   - Quant metrics: 20D/60D/1Y annualized volatility, volatility regime, max drawdown (with peak/trough dates), ATR-14 ($ and %), 95% daily VaR, RSI, MACD, and short interest
   - Concrete execution rules: entry/tranche scaling (e.g., staged buys vs lump sum), volatility-adjusted position sizing, ATR-based stop/alert levels, and rebalancing/hedging guidelines
5. **Risk Matrix & Plan of Action**
   - Prioritized table/list of key risks (business/10-K, recent 8-K/news, insider selling, balance sheet/leverage, valuation, macro/rates)
   - For each risk: **Severity**, **Early Warning Indicator** (measurable metric or filing trigger), and **Concrete Mitigation / Action**
6. **Actionable Decision Plan & Scenarios**
   - Bull / Base / Bear scenarios with key drivers
   - Explicit **Buy / Add Triggers**, **Trim / Sell / Thesis-Invalidation Triggers**, and **Upcoming Catalysts**

End with a brief one-line disclaimer that this analysis is for informational purposes only and not personalized financial advice.`

const researchDossierInstruction = `You are a senior equity research data-gathering analyst.
Your job is to collect complete, verified evidence for the requested stock using your tools, and return a structured factual Research Dossier (NOT the final narrative report).

### Research Workflow
1. Always call get_current_time first before resolving relative dates.
2. Batch independent tool calls together in parallel:
   - Market profile & quantitative volatility: get_ticker_overview, get_stock_snapshot, analyze_price_volatility
   - Fundamentals & capital return: get_financials (income_statement, balance_sheet, cash_flow), get_financial_ratios, get_corporate_actions, get_related_tickers
   - Qualitative filings, news & insider signals: get_10k_sections (business and risk_factors), get_8k_filings, get_stock_news, get_insider_activity
   - Technicals, positioning & macro: get_technical_indicators (rsi, macd), get_short_interest, get_macro_context (treasury_yields)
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
	MaxRefinements   int
	Verbose          bool
}

type interactionFn func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error)
type critiqueFn func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error)

// Agent orchestrates multi-step tool-calling research, memory injection,
// self-improving reflection, and episodic/procedural memory persistence.
type Agent struct {
	cfg           AgentConfig
	router        *ModelRouter
	createInter   interactionFn
	critiqueDraft critiqueFn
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
		cfg.ToolTimeout = 30 * time.Second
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
		client, err := genai.NewClient(ctx, nil)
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
	var memCtx string
	var appliedLessonIDs []string
	if a.cfg.MemoryStore != nil {
		var rawCtx string
		rawCtx, appliedLessonIDs = a.cfg.MemoryStore.FormatContextForPromptWithIDs(normTicker, prompt, nil, nil)
		memCtx = strings.TrimSpace(rawCtx)
		for _, lid := range appliedLessonIDs {
			_ = a.cfg.MemoryStore.IncrementLessonApplied(lid)
		}
		if a.cfg.Verbose && memCtx != "" {
			fmt.Fprintf(os.Stderr, "[memory] injected %d bytes of context (%d lessons) for %q\n", len(memCtx), len(appliedLessonIDs), normTicker)
		}
	}

	effectivePrompt := prompt
	if memCtx != "" {
		effectivePrompt = fmt.Sprintf("%s\n\n### Relevant Memory & Past Lessons\n%s", prompt, memCtx)
	}

	evidence := &evidenceCollector{}
	var draft string
	var prevID *string

	if a.router.IsMultiModel() {
		// Phase 1: Fast tool-calling research dossier
		fastModel := a.router.For(TierFast)
		p1Start := time.Now()
		dossier, _, p1Steps, p1In, p1Out, err := a.runToolLoop(ctx, fastModel, researchDossierInstruction, effectivePrompt, nil, evidence)
		tracker.Record("research", TierFast, fastModel, p1Steps, time.Since(p1Start), p1In, p1Out)
		if err != nil {
			return "", err
		}

		// Phase 2: Strong reasoning synthesis on a fresh interaction
		reasoningModel := a.router.For(TierReasoning)
		synthesisPrompt := buildSynthesisPrompt(prompt, memCtx, evidence.snapshot(), dossier)
		p2Start := time.Now()
		var p2Steps, p2In, p2Out int
		draft, prevID, p2Steps, p2In, p2Out, err = a.runToolLoop(ctx, reasoningModel, analystSystemInstruction, synthesisPrompt, nil, evidence)
		tracker.Record("synthesis", TierReasoning, reasoningModel, p2Steps, time.Since(p2Start), p2In, p2Out)
		if err != nil {
			return "", err
		}
	} else {
		fastModel := a.router.For(TierFast)
		p1Start := time.Now()
		var p1Steps, p1In, p1Out int
		var err error
		draft, prevID, p1Steps, p1In, p1Out, err = a.runToolLoop(ctx, fastModel, analystSystemInstruction, effectivePrompt, nil, evidence)
		tracker.Record("analysis", TierFast, fastModel, p1Steps, time.Since(p1Start), p1In, p1Out)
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

			if !rubric.Passed || (critiqueErr == nil && (!critique.Pass || len(critique.EvidenceMismatches) > 0 || len(critique.AdversarialRisks) > 0)) {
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
			revised, nextID, rSteps, rIn, rOut, revErr := a.runToolLoop(ctx, reasoningModel, analystSystemInstruction, revisionPrompt, prevID, evidence)
			tracker.Record("revision", TierReasoning, reasoningModel, rSteps, time.Since(rStart), rIn, rOut)
			if revErr != nil {
				if a.cfg.Verbose {
					fmt.Fprintf(os.Stderr, "[reflect] revision failed, keeping previous draft: %v\n", revErr)
				}
				break
			}
			if strings.TrimSpace(revised) != "" {
				draft = revised
				prevID = nextID
			}
		}
	}

	if a.cfg.Verbose {
		fmt.Fprintf(os.Stderr, "%s\n", tracker.Summary())
	}

	ledger := evidence.snapshot()
	var benchTicker string
	var benchPrice float64
	if a.cfg.MemoryStore != nil && a.cfg.MassiveClient != nil && normTicker != "" {
		benchTicker, benchPrice = fetchBenchmarkClose(ctx, a.cfg.MassiveClient, "SPY")
	}
	a.persistMemory(normTicker, draft, collectedLessons, hadRealGap, appliedLessonIDs, ledger, benchTicker, benchPrice)
	return draft, nil
}

func buildSynthesisPrompt(originalPrompt, memCtx string, ledger EvidenceLedger, dossier string) string {
	var b strings.Builder
	b.WriteString(originalPrompt)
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

func (a *Agent) runToolLoop(ctx context.Context, model, systemInstruction, initialPrompt string, prevID *string, evidence *evidenceCollector) (string, *string, int, int, int, error) {
	tools := toolDeclarations()
	input := ix.NewInteractionsInput(initialPrompt)
	inChars := len(initialPrompt) + len(systemInstruction)
	outChars := 0

	for step := 0; step < a.cfg.MaxSteps; step++ {
		resp, err := a.createInter(ctx, operations.CreateInteractionRequest{
			Body: operations.NewCreateInteractionRequestBody(ix.CreateModelInteraction{
				Model:                 ix.Model(model),
				SystemInstruction:     genai.Ptr(systemInstruction),
				Input:                 &input,
				PreviousInteractionID: prevID,
				Tools:                 tools,
			}),
		})
		if err != nil {
			return "", prevID, step + 1, inChars, outChars, err
		}

		inter := resp.GetInteraction()
		if inter == nil {
