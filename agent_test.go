package main

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	ix "google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
)

const sampleCompleteReport = `## 1. Executive Summary & Verdict
- **Rating**: **BUY**
- **Conviction**: High | **Suggested Horizon**: 12–18 months
- **Current Price**: $210.50 | **Market Cap**: $3.2T
- Thesis: Strong services margin expansion, resilient hardware ecosystem, and disciplined capital return.

## 2. Performance Analysis
- 1W: +1.2%, 1M: +4.5%, 3M: +8.1%, 6M: +14.0%, 1Y: +22.4% vs 50D SMA ($202.00) and 200D SMA ($190.00).
- Revenue grew 6% YoY with 46% gross margin and $105B free cash flow.

## 3. Competitive Moat Analysis
- **Moat Rating**: **Wide** | **Moat Trend**: **Stable**
- Switching costs across iOS/macOS, intangible brand value, and custom silicon cost advantages.

## 4. Volatility Profile & Navigation Playbook
- 20D annualized volatility: 19.5%, 60D: 21.0%, 1Y: 22.8% (moderate regime).
- Max drawdown: -14.2%, ATR-14: $3.80 (1.8%), 95% daily VaR: -2.1%, RSI: 58, MACD positive.
- Execution: Scale in over 2 tranches; size position for 1.5x ATR stop alert.

## 5. Risk Matrix & Plan of Action
- **China supply & demand concentration**: Severity High | Early Warning Indicator: >10% YoY Greater China revenue decline | Mitigation: Trim 25% if triggered.
- **Antitrust / App Store fee pressure**: Severity Medium | Early Warning Indicator: DOJ/EU margin impact >150 bps | Mitigation: Re-underwrite services multiple.

## 6. Actionable Decision Plan & Scenarios
- Bull ($250): AI upgrade cycle accelerates. Base ($230): Steady services growth. Bear ($175): Tariff & China headwind.
- Buy trigger: Pullback to 50D SMA ($202). Trim/Invalidation trigger: Gross margin <42% or break below $175.
- Upcoming catalysts: Q3 earnings, WWDC product cycle.

*Disclaimer: This analysis is for informational purposes only and does not constitute personalized financial advice.*`

func textInteractionResponse(id, text string) *operations.CreateInteractionResponse {
	idCopy := id
	textCopy := text
	return &operations.CreateInteractionResponse{
		Interaction: &ix.Interaction{
			ID:         &idCopy,
			OutputText: &textCopy,
		},
	}
}

func toolCallInteractionResponse(id string, calls ...ix.FunctionCallStep) *operations.CreateInteractionResponse {
	idCopy := id
	steps := make([]ix.Step, 0, len(calls))
	for i := range calls {
		c := calls[i]
		steps = append(steps, ix.Step{FunctionCallStep: &c})
	}
	return &operations.CreateInteractionResponse{
		Interaction: &ix.Interaction{
			ID:    &idCopy,
			Steps: steps,
		},
	}
}

func TestAgentRun_ToolLoopAndMemoryPersistence(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}
	if _, err := store.UpsertFact(SemanticFact{
		Ticker:     "AAPL",
		Category:   "moat",
		Content:    "High iOS ecosystem switching costs",
		Importance: 0.9,
	}); err != nil {
		t.Fatalf("UpsertFact: %v", err)
	}
	if _, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Always check FCF conversion alongside GAAP EPS.",
		Confidence: 0.8,
	}); err != nil {
		t.Fatalf("AddLesson: %v", err)
	}

	step := 0
	agent := NewAgent(AgentConfig{
		Model:            "gemini-2.5-flash",
		MemoryStore:      store,
		MaxSteps:         10,
		ToolTimeout:      5 * time.Second,
		EnableReflection: true,
		MaxRefinements:   1,
	})
	agent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		step++
		if step == 1 {
			if req.Body.CreateModelInteraction == nil || req.Body.CreateModelInteraction.Input == nil {
				t.Fatal("missing initial interaction input")
			}
			// Verify memory context was injected into prompt
			if req.Body.CreateModelInteraction.Input.Str == nil || !strings.Contains(*req.Body.CreateModelInteraction.Input.Str, "switching costs") {
				t.Fatalf("expected injected memory context in prompt, got %v", req.Body.CreateModelInteraction.Input.Str)
			}
			return toolCallInteractionResponse("inter-1",
				ix.FunctionCallStep{ID: "call-1", Name: "get_current_time"},
				ix.FunctionCallStep{ID: "call-2", Name: "recall_memory", Arguments: map[string]any{"ticker": "AAPL"}},
			), nil
		}
		if step == 2 {
			if req.Body.CreateModelInteraction.PreviousInteractionID == nil || *req.Body.CreateModelInteraction.PreviousInteractionID != "inter-1" {
				t.Fatalf("expected PreviousInteractionID inter-1, got %v", req.Body.CreateModelInteraction.PreviousInteractionID)
			}
			if req.Body.CreateModelInteraction.Input == nil || len(req.Body.CreateModelInteraction.Input.ArrayOfStep) != 2 {
				t.Fatalf("expected 2 tool result steps, got %v", req.Body.CreateModelInteraction.Input)
			}
			return textInteractionResponse("inter-2", sampleCompleteReport), nil
		}
		if step == 3 {
			return textInteractionResponse("inter-3", sampleCompleteReport), nil
		}
		t.Fatalf("unexpected interaction step %d", step)
		return nil, nil
	}
	critiqueStep := 0
	agent.critiqueDraft = func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error) {
		critiqueStep++
		if critiqueStep == 1 {
			return CritiqueResult{
				Pass:               false,
				Score:              75,
				EvidenceMismatches: []string{"Verify FCF figure against 10-K."},
				Lessons:            []string{"Always verify FCF conversion alongside net income."},
			}, nil
		}
		return CritiqueResult{Pass: true, Score: 96}, nil
	}

	out, err := agent.Run(context.Background(), "aapl", "Analyze AAPL")
	if err != nil {
		t.Fatalf("Agent.Run error: %v", err)
	}
	if !strings.Contains(out, "BUY") {
		t.Fatalf("expected report output, got %q", out)
	}

	episodes := store.ListEpisodes("AAPL")
	if len(episodes) != 1 {
		t.Fatalf("expected 1 recorded episode, got %d", len(episodes))
	}
	if episodes[0].Rating != "BUY" {
		t.Errorf("expected episode rating BUY, got %q", episodes[0].Rating)
	}
	if len(episodes[0].AppliedLessonIDs) == 0 {
		t.Errorf("expected AppliedLessonIDs to be recorded on episode")
	}

	lessons := store.ListLessons("AAPL")
	if len(lessons) != 1 {
		t.Fatalf("expected 1 AAPL-scoped distilled lesson to be persisted when real gap was flagged, got %d", len(lessons))
	}
	for _, l := range lessons {
		if l.Source == "critique" && l.Confidence > 0.45 {
			t.Errorf("expected critique lesson confidence capped <= 0.45, got %.2f", l.Confidence)
		}
	}
}

func TestAgentRun_EchoGapSkipsLessonWithoutRealGap(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}

	agent := NewAgent(AgentConfig{
		MemoryStore:      store,
		MaxSteps:         5,
		ToolTimeout:      5 * time.Second,
		EnableReflection: true,
		MaxRefinements:   1,
	})
	agent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		return textInteractionResponse("draft-ok", sampleCompleteReport), nil
	}
	agent.critiqueDraft = func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error) {
		// Even when AdversarialRisks is populated, Pass=true and no rubric/evidence gaps
		// must NOT bypass the Echo Gap guard.
		return CritiqueResult{
			Pass:             true,
			Score:            98,
			AdversarialRisks: []string{"Monitor macro rate sensitivity."},
			Lessons:          []string{"Generic unverified self-praise lesson."},
		}, nil
	}

	if _, err := agent.Run(context.Background(), "AAPL", "Analyze AAPL"); err != nil {
		t.Fatalf("Agent.Run error: %v", err)
	}

	if lessons := store.ListLessons("AAPL"); len(lessons) != 0 {
		t.Fatalf("expected Echo Gap guard to skip unverified critique lesson when no gap was caught, got %+v", lessons)
	}
}

func TestEvidenceCollector_CapturesPriceVolMarketCapAndIgnoresPeers(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "NBIS"}
	// Peer ticker lookup must NOT overwrite target scalar anchors
	ec.record("analyze_price_volatility", map[string]any{"ticker": "CRWV"}, `{"ticker":"CRWV","latest_close":52.00,"annualized_vol_20d_pct":75.0,"max_drawdown_pct":-30.0,"volatility_regime":"extreme","trend_signal":"mixed","benchmark_ticker":"SPY","benchmark_close":580.00}`)
	ec.record("get_ticker_overview", map[string]any{"ticker": "CRWV"}, `{"results":{"market_cap":25000000000}}`)
	// Target ticker lookups update scalar anchors and related tickers
	ec.record("analyze_price_volatility", map[string]any{"ticker": "NBIS"}, `{"ticker":"NBIS","latest_close":135.50,"annualized_vol_20d_pct":48.2,"max_drawdown_pct":-18.4,"volatility_regime":"extreme","hmm_regime":"calm","trend_signal":"bullish_above_50_200","benchmark_ticker":"SPY","benchmark_close":595.25,"volume_profile":{"poc":130.00,"vah":138.00,"val":122.00,"price_position":"inside_value_area","nearest_support":130.00,"nearest_resistance":138.00}}`)
	ec.record("get_ticker_overview", map[string]any{"ticker": "NBIS"}, `{"results":{"market_cap":3300000000000}}`)
	ec.record("get_related_tickers", map[string]any{"ticker": "NBIS"}, `{"results":[{"ticker":"CRWV"},{"ticker":"SMCI"}]}`)
	ec.record("get_valuation_analysis", map[string]any{"ticker": "NBIS"}, `{"ticker":"NBIS","gaap_ttm_pe":42.15,"wacc":{"wacc_pct":9.25},"dcf":{"dcf_applicable":true,"dcf_base_value":148.00,"dcf_zero_terminal_value":118.50,"terminal_growth_matrix":{"base_wacc":{"tg_0.0":118.50,"tg_1.5":134.20,"tg_2.5":148.00}}},"reverse_dcf_implied_cagr_pct":null,"reverse_dcf_10y_implied_cagr_pct":31.8,"peer_multiples":{"aligned_peer_medians":{"pe":28.50,"ev_to_ebitda":18.40}}}`)
	ec.record("get_options_iv", map[string]any{"ticker": "NBIS"}, `{"ticker":"NBIS","available":true,"atm_iv_pct":54.0,"iv_to_garch_ratio":1.22,"iv_regime":"rich_options","suggested_strategy":"cash_secured_put_or_wide_collar","put_call_skew_pct":4.15,"implied_move_pct":7.80,"suggested_collar":{"expiry":"2026-12-18","dte":26,"put_strike":120.00,"put_mid":3.40,"call_strike":150.00,"call_mid":3.30,"net_cost":0.10,"downside_floor_pct":-11.44,"upside_cap_pct":10.70}}`)

	snap := ec.snapshot()
	if snap.LatestPrice != 135.50 {
		t.Errorf("expected LatestPrice 135.50, got %.2f", snap.LatestPrice)
	}
	if snap.AnnualizedVolPct != 48.2 {
		t.Errorf("expected AnnualizedVolPct 48.2, got %.2f", snap.AnnualizedVolPct)
	}
	if snap.MarketCap != 3300000000000 {
		t.Errorf("expected MarketCap 3.3e12, got %.0f", snap.MarketCap)
	}
	if snap.BenchmarkTicker != "SPY" || snap.BenchmarkPrice != 595.25 {
		t.Errorf("expected Benchmark SPY @ 595.25, got %s @ %.2f", snap.BenchmarkTicker, snap.BenchmarkPrice)
	}
	if snap.WACCPct == nil || *snap.WACCPct != 9.25 {
		t.Errorf("expected WACCPct 9.25, got %v", snap.WACCPct)
	}
	if snap.ReverseDCFImpliedCAGRPct == nil || *snap.ReverseDCFImpliedCAGRPct != 31.8 {
		t.Errorf("expected ReverseDCFImpliedCAGRPct 31.8 (10Y fallback), got %v", snap.ReverseDCFImpliedCAGRPct)
	}
	if snap.DCFBaseValue == nil || *snap.DCFBaseValue != 148.00 {
		t.Errorf("expected DCFBaseValue 148.00, got %v", snap.DCFBaseValue)
	}
	if snap.ATMIVPct == nil || *snap.ATMIVPct != 54.0 || snap.IVRegime != "rich_options" {
		t.Errorf("expected ATMIVPct 54.0 and IVRegime rich_options, got %v %q", snap.ATMIVPct, snap.IVRegime)
	}
	if len(snap.RelatedTickers) != 2 || snap.RelatedTickers[0] != "CRWV" || snap.RelatedTickers[1] != "SMCI" {
		t.Errorf("expected RelatedTickers [CRWV SMCI], got %v", snap.RelatedTickers)
	}
	if len(snap.Entries) != 7 {
		t.Errorf("expected 7 evidence entries, got %d", len(snap.Entries))
	}
	foundRegimes := false
	for _, entry := range snap.Entries {
		if strings.Contains(entry, "NBIS") &&
			strings.Contains(entry, "regime=extreme") &&
			strings.Contains(entry, "hmm_rel=calm") &&
			strings.Contains(entry, "vp_poc=130.00") &&
			strings.Contains(entry, "vp_va=122.00-138.00") &&
			strings.Contains(entry, "sup=130.00") &&
			strings.Contains(entry, "res=138.00") {
			foundRegimes = true
			break
		}
	}
	if !foundRegimes {
		t.Errorf("expected NBIS entry to preserve regime=extreme and hmm_rel=calm, got %v", snap.Entries)
	}
	foundCollar := false
	foundTG0 := false
	for _, entry := range snap.Entries {
		if strings.Contains(entry, "get_options_iv(NBIS)") &&
			strings.Contains(entry, "strat=cash_secured_put_or_wide_collar") &&
			strings.Contains(entry, "collar=$120.00P/$150.00C exp=2026-12-18 (mid_to_mid: $3.40 mid - $3.30 mid = $0.10 mid-to-mid net debit)") {
			foundCollar = true
		}
		if strings.Contains(entry, "get_valuation_analysis(NBIS)") &&
			strings.Contains(entry, "tg0=$118.50") &&
			strings.Contains(entry, "tg1.5=$134.20") &&
			strings.Contains(entry, "tg2.5=$148.00") &&
			strings.Contains(entry, "gaap_pe=42.15") &&
			strings.Contains(entry, "rev_dcf_10y=31.80%") &&
			strings.Contains(entry, "aligned_peers=[ev_to_ebitda=18.40 pe=28.50]") {
			foundTG0 = true
		}
	}
	if !foundCollar {
		t.Errorf("expected NBIS get_options_iv entry to include strat and suggested_collar strikes, got %v", snap.Entries)
	}
	if !foundTG0 {
		t.Errorf("expected NBIS get_valuation_analysis entry to include tg0/tg1.5/tg2.5, gaap_pe, rev_dcf_10y, and aligned_peers, got %v", snap.Entries)
	}
}

func TestAgentRun_ReflectionRevisionPass(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}

	step := 0
	critiqueCalls := 0
	agent := NewAgent(AgentConfig{
		MemoryStore:      store,
		MaxSteps:         10,
		ToolTimeout:      5 * time.Second,
		EnableReflection: true,
		MaxRefinements:   1,
	})
	agent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		step++
		switch step {
		case 1:
			return textInteractionResponse("draft-1", "Short incomplete draft without sections."), nil
		case 2:
			if req.Body.CreateModelInteraction.PreviousInteractionID == nil || *req.Body.CreateModelInteraction.PreviousInteractionID != "draft-1" {
				t.Fatalf("expected revision to chain from draft-1")
			}
			return textInteractionResponse("draft-2", sampleCompleteReport), nil
		default:
			t.Fatalf("unexpected step %d", step)
			return nil, nil
		}
	}
	agent.critiqueDraft = func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error) {
		critiqueCalls++
		if critiqueCalls == 1 {
			return CritiqueResult{
				Pass:                 false,
				Score:                30,
				RevisionInstructions: "Include all 6 required sections and explicit BUY/HOLD/SELL rating.",
			}, nil
		}
		return CritiqueResult{Pass: true, Score: 92}, nil
	}

	out, err := agent.Run(context.Background(), "AAPL", "Analyze AAPL")
	if err != nil {
		t.Fatalf("Agent.Run error: %v", err)
	}
	if step != 2 {
		t.Fatalf("expected 2 interaction calls (draft + revision), got %d", step)
	}
	if !strings.Contains(out, "Executive Summary & Verdict") {
		t.Fatalf("expected revised report, got %q", out)
	}
}

func TestAgentRun_MaxStepsExceeded(t *testing.T) {
	agent := NewAgent(AgentConfig{
		MaxSteps:    2,
		ToolTimeout: 2 * time.Second,
	})
	agent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		return toolCallInteractionResponse("loop", ix.FunctionCallStep{
			ID:   "c1",
			Name: "get_current_time",
		}), nil
	}

	_, err := agent.Run(context.Background(), "AAPL", "Analyze AAPL")
	if err == nil || !strings.Contains(err.Error(), "exceeded max steps") {
		t.Fatalf("expected exceeded max steps error, got %v", err)
	}
}

func TestMemoryToolsExecution(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}
	ctx := context.Background()

	saveOut := executeToolWithMemory(ctx, nil, store, "save_memory_fact", map[string]any{
		"ticker":     "nvda",
		"category":   "moat",
		"content":    "CUDA software ecosystem lock-in",
		"tags":       []any{"gpu", "software"},
		"importance": 0.95,
	})
	if strings.Contains(saveOut, `"error"`) {
		t.Fatalf("save_memory_fact failed: %s", saveOut)
	}

	lessonOut := executeToolWithMemory(ctx, nil, store, "save_lesson", map[string]any{
		"scope":     "NVDA",
		"rule":      "Check hyperscaler capex guidance before revising AI GPU growth.",
		"rationale": "Capex cycles drive data center revenue.",
	})
	if strings.Contains(lessonOut, `"error"`) {
		t.Fatalf("save_lesson failed: %s", lessonOut)
	}

	recallOut := executeToolWithMemory(ctx, nil, store, "recall_memory", map[string]any{
		"ticker": "NVDA",
		"query":  "CUDA software",
		"top_k":  float64(5),
	})
	var recalled RecallResult
	if err := json.Unmarshal([]byte(recallOut), &recalled); err != nil {
		t.Fatalf("unmarshal recall_memory: %v (%s)", err, recallOut)
	}
	if len(recalled.Facts) == 0 {
		t.Fatal("expected at least 1 recalled fact")
	}

	ep, err := store.RecordEpisode(Episode{
		Ticker:          "NVDA",
		Timestamp:       time.Now().UTC().Add(-48 * time.Hour),
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 100.0,
		ThesisSummary:   "AI demand",
	})
	if err != nil {
		t.Fatalf("RecordEpisode: %v", err)
	}
	if err := store.UpdateEpisodeOutcome(ep.ID, time.Now().UTC(), 115.0, 15.0, "hit"); err != nil {
		t.Fatalf("UpdateEpisodeOutcome: %v", err)
	}

	statsOut := executeToolWithMemory(ctx, nil, store, "get_calibration_stats", map[string]any{
		"ticker": "NVDA",
	})
	var statsPayload map[string]any
	if err := json.Unmarshal([]byte(statsOut), &statsPayload); err != nil {
		t.Fatalf("unmarshal get_calibration_stats: %v", err)
	}
	if statsPayload["hits"] != float64(1) {
		t.Fatalf("expected 1 hit in calibration stats, got %v", statsPayload)
	}
	if _, ok := statsPayload["brier_score"]; !ok {
		t.Fatalf("expected brier_score in calibration stats, got %v", statsPayload)
	}
	if _, ok := statsPayload["by_conviction"]; !ok {
		t.Fatalf("expected by_conviction in calibration stats, got %v", statsPayload)
	}

	// Verify save_lesson sets Source: "manual"
	nvdaLessons := store.ListLessons("NVDA")
	if len(nvdaLessons) != 1 || nvdaLessons[0].Source != "manual" {
		t.Fatalf("expected manual source on save_lesson, got %+v", nvdaLessons)
	}

	// Verify save_memory_fact allows empty ticker for category=="macro" and defaults to "MACRO"
	macroOut := executeToolWithMemory(ctx, nil, store, "save_memory_fact", map[string]any{
		"category": "macro",
		"content":  "10Y US Treasury yield rose above 4.5%",
	})
	var macroFact SemanticFact
	if err := json.Unmarshal([]byte(macroOut), &macroFact); err != nil {
		t.Fatalf("unmarshal macro save_memory_fact: %v (%s)", err, macroOut)
	}
	if macroFact.Ticker != "MACRO" {
		t.Fatalf("expected macro fact ticker MACRO, got %q", macroFact.Ticker)
	}
}

func TestAgentRun_InjectsCalibrationOverconfidenceWarning(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}
	for i := 0; i < 2; i++ {
		ep, err := store.RecordEpisode(Episode{
			Ticker:          "MSFT",
			Timestamp:       time.Now().UTC().Add(-48 * time.Hour),
			Rating:          "BUY",
			Conviction:      "High",
			PriceAtAnalysis: 400.0,
		})
		if err != nil {
			t.Fatalf("RecordEpisode: %v", err)
		}
		if err := store.UpdateEpisodeOutcome(ep.ID, time.Now().UTC(), 350.0, -12.5, "miss"); err != nil {
			t.Fatalf("UpdateEpisodeOutcome: %v", err)
		}
	}

	var capturedPrompt string
	agent := NewAgent(AgentConfig{
		MemoryStore:      store,
		MaxSteps:         5,
		ToolTimeout:      5 * time.Second,
		EnableReflection: false,
	})
	agent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		if req.Body.CreateModelInteraction.Input != nil && req.Body.CreateModelInteraction.Input.Str != nil {
			capturedPrompt = *req.Body.CreateModelInteraction.Input.Str
		}
		return textInteractionResponse("cal-1", sampleCompleteReport), nil
	}

	if _, err := agent.Run(context.Background(), "AAPL", "Analyze AAPL"); err != nil {
		t.Fatalf("Agent.Run error: %v", err)
	}
	if !strings.Contains(capturedPrompt, "Self-Calibration Snapshot") || !strings.Contains(capturedPrompt, "Overconfidence warning on: High") {
		t.Fatalf("expected calibration snapshot & High overconfidence warning in prompt, got:\n%s", capturedPrompt)
	}
}

func TestMemoryToolsCrossTickerRecall(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}
	ctx := context.Background()

	if _, err := store.RecordEpisode(Episode{
		Ticker:          "CRWV",
		Timestamp:       time.Now().UTC().Add(-24 * time.Hour),
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 52.0,
		Sector:          "AI Infrastructure / Neocloud",
		Tags:            []string{"neocloud", "ai_infrastructure", "gpu_cloud"},
		ThesisSummary:   "Neocloud GPU cluster capacity expansion backed by hyperscaler contracts.",
	}); err != nil {
		t.Fatalf("RecordEpisode: %v", err)
	}

	if _, err := store.UpsertFact(SemanticFact{
		Ticker:     "CRWV",
		Category:   "risk",
		Content:    "Neocloud providers face high capex debt and customer concentration risk.",
		Tags:       []string{"neocloud", "capex", "ai_infrastructure"},
		Importance: 0.9,
	}); err != nil {
		t.Fatalf("UpsertFact: %v", err)
	}

	// Verify FormatContextForPromptWithQuery surfaces Previously Analyzed Tickers for NBIS
	promptCtx := store.FormatContextForPromptWithQuery("NBIS", "Analyze NBIS neocloud GPU infrastructure", nil, nil)
	if !strings.Contains(promptCtx, "CRWV") {
		t.Fatalf("expected cross-ticker context to mention CRWV, got:\n%s", promptCtx)
	}

	// Verify recall_memory tool with related_tickers + tags recalls CRWV for NBIS
	recallOut := executeToolWithMemory(ctx, nil, store, "recall_memory", map[string]any{
		"ticker":          "NBIS",
		"related_tickers": []any{"CRWV"},
		"query":           "neocloud gpu infrastructure",
		"tags":            []any{"neocloud"},
		"top_k":           float64(5),
	})
	var recalled RecallResult
	if err := json.Unmarshal([]byte(recallOut), &recalled); err != nil {
		t.Fatalf("unmarshal recall_memory: %v (%s)", err, recallOut)
	}
	if len(recalled.Episodes) == 0 || recalled.Episodes[0].Episode.Ticker != "CRWV" {
		t.Fatalf("expected CRWV episode in cross-ticker recall, got %+v", recalled.Episodes)
	}
	if len(recalled.Facts) == 0 || recalled.Facts[0].Fact.Ticker != "CRWV" {
		t.Fatalf("expected CRWV fact in cross-ticker recall, got %+v", recalled.Facts)
	}
}

func TestAgentRun_MultiModelTwoPhaseRouting(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}

	type recordedCall struct {
		model         string
		prevID        *string
		prompt        string
		toolCount     int
		thinkingLevel string
	}
	var calls []recordedCall

	agent := NewAgent(AgentConfig{
		Model:            "gemini-2.5-flash",
		FastModel:        "gemini-2.5-flash",
		ReasoningModel:   "gemini-2.5-pro",
		CriticModel:      "gemini-2.5-pro",
		MemoryStore:      store,
		MaxSteps:         10,
		ToolTimeout:      5 * time.Second,
		EnableReflection: true,
		MaxRefinements:   1,
	})

	step := 0
	agent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		step++
		inStr := ""
		if req.Body.CreateModelInteraction.Input != nil && req.Body.CreateModelInteraction.Input.Str != nil {
			inStr = *req.Body.CreateModelInteraction.Input.Str
		}
		var tLevel string
		if req.Body.CreateModelInteraction.GenerationConfig != nil && req.Body.CreateModelInteraction.GenerationConfig.ThinkingLevel != nil {
			tLevel = string(*req.Body.CreateModelInteraction.GenerationConfig.ThinkingLevel)
		}
		calls = append(calls, recordedCall{
			model:         string(req.Body.CreateModelInteraction.Model),
			prevID:        req.Body.CreateModelInteraction.PreviousInteractionID,
			prompt:        inStr,
			toolCount:     len(req.Body.CreateModelInteraction.Tools),
			thinkingLevel: tLevel,
		})

		switch step {
		case 1:
			// Phase 1 step 1 (fast): tool call with Usage
			resp := toolCallInteractionResponse("p1-1", ix.FunctionCallStep{
				ID:   "c1",
				Name: "get_current_time",
			})
			in1, cached1, out1, thought1 := 1200, 400, 80, 50
			resp.Interaction.Usage = &ix.Usage{
				TotalInputTokens:   &in1,
				TotalCachedTokens:  &cached1,
				TotalOutputTokens:  &out1,
				TotalThoughtTokens: &thought1,
			}
			return resp, nil
		case 2:
			// Phase 1 step 2 (fast): returns research dossier with Usage
			resp := textInteractionResponse("p1-2", "DOSSIER: AAPL latest close $210.50, 20D vol 19.5%.")
			in2, cached2, out2, thought2 := 1500, 900, 320, 110
			resp.Interaction.Usage = &ix.Usage{
				TotalInputTokens:   &in2,
				TotalCachedTokens:  &cached2,
				TotalOutputTokens:  &out2,
				TotalThoughtTokens: &thought2,
			}
			return resp, nil
		case 3:
			// Phase 2 (reasoning): fresh interaction (prevID == nil) returns draft failing rubric
			return textInteractionResponse("p2-1", "Incomplete draft"), nil
		case 4:
			// Phase 3 revision (reasoning): chains from p2-1
			return textInteractionResponse("p2-2", sampleCompleteReport), nil
		default:
			t.Fatalf("unexpected interaction call %d", step)
			return nil, nil
		}
	}

	var criticModels []string
	critiqueCount := 0
	agent.critiqueDraft = func(ctx context.Context, ticker, draftReport string, rubric RubricResult, memoryContext string, ledger EvidenceLedger) (CritiqueResult, error) {
		critiqueCount++
		criticModels = append(criticModels, agent.router.For(TierCritic))
		if critiqueCount == 1 {
			return CritiqueResult{
				Pass:                 false,
				Score:                40,
				RevisionInstructions: "Expand into all 6 required sections.",
			}, nil
		}
		return CritiqueResult{Pass: true, Score: 95}, nil
	}

	out, err := agent.Run(context.Background(), "AAPL", "Analyze AAPL")
	if err != nil {
		t.Fatalf("Agent.Run error: %v", err)
	}
	if !strings.Contains(out, "Executive Summary & Verdict") {
		t.Fatalf("expected revised 6-section report, got %q", out)
	}
	if len(calls) != 4 {
		t.Fatalf("expected 4 interaction calls across phases, got %d", len(calls))
	}
	if calls[0].model != "gemini-2.5-flash" || calls[1].model != "gemini-2.5-flash" {
		t.Errorf("expected Phase 1 on gemini-2.5-flash, got %q, %q", calls[0].model, calls[1].model)
	}
	if calls[0].thinkingLevel != "low" || calls[1].thinkingLevel != "low" {
		t.Errorf("expected Phase 1 thinkingLevel 'low', got %q, %q", calls[0].thinkingLevel, calls[1].thinkingLevel)
	}
	if calls[2].model != "gemini-2.5-pro" {
		t.Errorf("expected Phase 2 on gemini-2.5-pro, got %q", calls[2].model)
	}
	if calls[2].thinkingLevel != "medium" {
		t.Errorf("expected Phase 2 thinkingLevel 'medium', got %q", calls[2].thinkingLevel)
	}
	if calls[2].prevID != nil {
		t.Errorf("expected Phase 2 to start fresh interaction (prevID == nil), got %v", *calls[2].prevID)
	}
	if calls[2].toolCount != 0 {
		t.Errorf("expected Phase 2 synthesis to be tool-free (toolCount == 0), got %d", calls[2].toolCount)
	}
	if !strings.Contains(calls[2].prompt, "DOSSIER: AAPL") {
		t.Errorf("expected Phase 2 synthesis prompt to include Phase 1 dossier, got %q", calls[2].prompt)
	}
	if !strings.Contains(calls[2].prompt, "Phase 1 has already gathered tool data") {
		t.Errorf("expected Phase 2 synthesis directive in prompt, got %q", calls[2].prompt)
	}
	if calls[3].model != "gemini-2.5-pro" || calls[3].prevID == nil || *calls[3].prevID != "p2-1" {
		t.Errorf("expected Phase 3 revision on gemini-2.5-pro chaining from p2-1, got model=%q prevID=%v", calls[3].model, calls[3].prevID)
	}
	if calls[3].thinkingLevel != "medium" {
		t.Errorf("expected Phase 3 thinkingLevel 'medium', got %q", calls[3].thinkingLevel)
	}
	if len(criticModels) == 0 || criticModels[0] != "gemini-2.5-pro" {
		t.Errorf("expected TierCritic model gemini-2.5-pro, got %v", criticModels)
	}
}

func TestAgentRun_PrefetchInjectsCoreDataAndPopulatesLedger(t *testing.T) {
	store, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore: %v", err)
	}

	prefetchedTools := make(map[string]map[string]any)
	var mu prefetchMuHelper

	agent := NewAgent(AgentConfig{
		Model:            "gemini-2.5-flash",
		MemoryStore:      store,
		MaxSteps:         5,
		ToolTimeout:      5 * time.Second,
		EnableReflection: false,
	})
	agent.prefetchFn = func(ctx context.Context, toolName string, args map[string]any) string {
		mu.record(prefetchedTools, toolName, args)
		switch toolName {
		case "get_current_time":
			return `{"current_time_utc":"2026-11-22T12:00:00Z"}`
		case "get_ticker_overview":
			return `{"results":{"market_cap":3200000000000}}`
		case "get_stock_snapshot":
			return `{"ticker":{"day":{"c":210.50}}}`
		case "analyze_price_volatility":
			return `{"ticker":"AAPL","latest_close":210.50,"annualized_vol_20d_pct":19.5,"max_drawdown_pct":-14.2,"volatility_regime":"moderate","trend_signal":"bullish","benchmark_ticker":"SPY","benchmark_close":595.25}`
		case "get_financials":
			return `{"ticker":"AAPL","statement":"all","timeframe":"quarterly"}`
		case "get_financial_ratios":
			return `{"ticker":"AAPL","valuation":{"pe_trailing":31.5}}`
		case "get_valuation_analysis":
			return `{"ticker":"AAPL","wacc_pct":8.50,"reverse_dcf_implied_cagr_pct":12.4,"dcf_base_value":205.00}`
		case "get_options_iv":
			return `{"ticker":"AAPL","available":true,"atm_iv_pct":22.0,"iv_to_garch_ratio":1.05,"iv_regime":"fair","put_call_skew_pct":2.1,"implied_move_pct":3.4}`
		case "get_related_tickers":
			return `{"results":[{"ticker":"MSFT"},{"ticker":"GOOGL"}]}`
		case "get_macro_context":
			return `{"results":[{"date":"2026-11-20","yield_3_month":5.25,"yield_10_year":5.04}]}`
		default:
			return `{}`
		}
	}

	var capturedPrompt string
	agent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		if req.Body.CreateModelInteraction.Input != nil && req.Body.CreateModelInteraction.Input.Str != nil {
			capturedPrompt = *req.Body.CreateModelInteraction.Input.Str
		}
		return textInteractionResponse("pf-1", sampleCompleteReport), nil
	}

	if _, err := agent.Run(context.Background(), "aapl", "Analyze AAPL"); err != nil {
		t.Fatalf("Agent.Run error: %v", err)
	}

	expectedPrefetch := []string{
		"get_current_time",
		"get_ticker_overview",
		"get_stock_snapshot",
		"analyze_price_volatility",
		"get_financials",
		"get_financial_ratios",
		"get_valuation_analysis",
		"get_options_iv",
		"get_related_tickers",
		"get_macro_context",
	}
	for _, name := range expectedPrefetch {
		if _, ok := prefetchedTools[name]; !ok {
			t.Errorf("expected tool %q to be prefetched, got %v", name, prefetchedTools)
		}
	}
	if finArgs := prefetchedTools["get_financials"]; finArgs["statement"] != "all" {
		t.Errorf("expected get_financials prefetched with statement='all', got %v", finArgs)
	}
	if !strings.Contains(capturedPrompt, "### Prefetched Core Data (Do NOT re-call unless different parameters are needed)") {
		t.Fatalf("expected Prefetched Core Data block in Turn 1 prompt, got:\n%s", capturedPrompt)
	}

	episodes := store.ListEpisodes("AAPL")
	if len(episodes) != 1 {
		t.Fatalf("expected 1 saved AAPL episode, got %d", len(episodes))
	}
	if episodes[0].AnnualizedVolAt != 19.5 {
		t.Errorf("expected episode AnnualizedVolAt 19.5 from prefetched evidence ledger, got %.2f", episodes[0].AnnualizedVolAt)
	}
	if episodes[0].BenchmarkTicker != "SPY" || episodes[0].BenchmarkPriceAt != 595.25 {
		t.Errorf("expected episode Benchmark SPY @ 595.25 reused from volatility_quant without Massive call, got %q @ %.2f",
			episodes[0].BenchmarkTicker, episodes[0].BenchmarkPriceAt)
	}
	if len(episodes[0].RelatedTickers) != 2 || episodes[0].RelatedTickers[0] != "MSFT" {
		t.Errorf("expected episode RelatedTickers [MSFT GOOGL] from prefetched evidence ledger, got %v", episodes[0].RelatedTickers)
	}

	// Verify DisablePrefetch skips prefetching
	disabledCalled := false
	agentDisabled := NewAgent(AgentConfig{
		Model:            "gemini-2.5-flash",
		DisablePrefetch:  true,
		MaxSteps:         5,
		ToolTimeout:      5 * time.Second,
		EnableReflection: false,
	})
	agentDisabled.prefetchFn = func(ctx context.Context, toolName string, args map[string]any) string {
		disabledCalled = true
		return `{}`
	}
	var disabledPrompt string
	agentDisabled.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		if req.Body.CreateModelInteraction.Input != nil && req.Body.CreateModelInteraction.Input.Str != nil {
			disabledPrompt = *req.Body.CreateModelInteraction.Input.Str
		}
		return textInteractionResponse("pf-2", sampleCompleteReport), nil
	}
	if _, err := agentDisabled.Run(context.Background(), "AAPL", "Analyze AAPL"); err != nil {
		t.Fatalf("Agent.Run (DisablePrefetch) error: %v", err)
	}
	if disabledCalled {
		t.Errorf("expected prefetchFn not to be called when DisablePrefetch is true")
	}
	if strings.Contains(disabledPrompt, "### Prefetched Core Data") {
		t.Errorf("expected no Prefetched Core Data block when DisablePrefetch is true")
	}
}

type prefetchMuHelper struct {
	mu sync.Mutex
}

func (p *prefetchMuHelper) record(m map[string]map[string]any, name string, args map[string]any) {
	p.mu.Lock()
	defer p.mu.Unlock()
	m[name] = args
}

func TestAgentRun_EmptyOutputErrorsAndPhase2RetrySucceeds(t *testing.T) {
	// 1. Single-model run returning empty OutputText must return a descriptive error instead of "", nil.
	singleAgent := NewAgent(AgentConfig{
		Model:            "gemini-2.5-flash",
		MaxSteps:         3,
		ToolTimeout:      2 * time.Second,
		EnableReflection: false,
	})
	singleAgent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		return textInteractionResponse("empty-1", "   "), nil
	}
	if _, err := singleAgent.Run(context.Background(), "UBER", "Analyze UBER"); err == nil || !strings.Contains(err.Error(), "returned empty text response") {
		t.Fatalf("expected descriptive empty text error from runToolLoop, got %v", err)
	}

	// 2. Interaction with inter.Errors must return a descriptive error containing the error message.
	errAgent := NewAgent(AgentConfig{
		Model:            "gemini-2.5-flash",
		MaxSteps:         3,
		ToolTimeout:      2 * time.Second,
		EnableReflection: false,
	})
	errAgent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		resp := textInteractionResponse("err-1", "")
		code := "RESOURCE_EXHAUSTED"
		msg := "quota limit exceeded"
		resp.Interaction.Errors = []ix.Error{{Code: &code, Message: &msg}}
		return resp, nil
	}
	if _, err := errAgent.Run(context.Background(), "UBER", "Analyze UBER"); err == nil || !strings.Contains(err.Error(), "quota limit exceeded") {
		t.Fatalf("expected interaction error message to propagate, got %v", err)
	}

	// 3. Multi-model Phase 2 synthesis returning empty text on first attempt must retry once with tool-free synthesisSystemInstruction and succeed.
	multiAgent := NewAgent(AgentConfig{
		FastModel:        "gemini-4-hydrogen",
		ReasoningModel:   "gemini-4-neon",
		CriticModel:      "gemini-4-argon",
		MaxSteps:         5,
		ToolTimeout:      2 * time.Second,
		EnableReflection: false,
	})
	callCount := 0
	var phase2SysInstructions []string
	multiAgent.createInter = func(ctx context.Context, req operations.CreateInteractionRequest, opts ...operations.Option) (*operations.CreateInteractionResponse, error) {
		callCount++
		switch callCount {
		case 1:
			// Phase 1 dossier succeeds
			return textInteractionResponse("p1-ok", "DOSSIER: UBER close $72.50, WACC 9.1%."), nil
		case 2:
			// Phase 2 first attempt returns empty output
			if req.Body.CreateModelInteraction.SystemInstruction != nil {
				phase2SysInstructions = append(phase2SysInstructions, *req.Body.CreateModelInteraction.SystemInstruction)
			}
			return textInteractionResponse("p2-empty", ""), nil
		case 3:
			// Phase 2 automatic retry succeeds
			if req.Body.CreateModelInteraction.SystemInstruction != nil {
				phase2SysInstructions = append(phase2SysInstructions, *req.Body.CreateModelInteraction.SystemInstruction)
			}
			return textInteractionResponse("p2-retry-ok", sampleCompleteReport), nil
		default:
			t.Fatalf("unexpected call %d", callCount)
			return nil, nil
		}
	}
	report, err := multiAgent.Run(context.Background(), "UBER", "Analyze UBER")
	if err != nil {
		t.Fatalf("expected Phase 2 synthesis retry to succeed, got error: %v", err)
	}
	if callCount != 3 {
		t.Fatalf("expected 3 interaction calls (Phase 1 + Phase 2 empty + Phase 2 retry), got %d", callCount)
	}
	if !strings.Contains(report, "Executive Summary & Verdict") {
		t.Fatalf("expected complete report after retry, got %q", report)
	}
	if len(phase2SysInstructions) != 2 || !strings.Contains(phase2SysInstructions[0], "Do NOT attempt to call tools") {
		t.Fatalf("expected Phase 2 to use tool-free synthesisSystemInstruction, got %v", phase2SysInstructions)
	}
}

func TestParseTreasuryYields(t *testing.T) {
	y3m, y10y := parseTreasuryYields(`{"results":[{"date":"2026-11-20","yield_3_month":5.25,"yield_10_year":5.04}]}`)
	if y3m == nil || *y3m != 5.25 {
		t.Fatalf("expected yield_3_month=5.25, got %v", y3m)
	}
	if y10y == nil || *y10y != 5.04 {
		t.Fatalf("expected yield_10_year=5.04, got %v", y10y)
	}

	if a, b := parseTreasuryYields(`{"results":[]}`); a != nil || b != nil {
		t.Fatalf("expected nil yields on empty results, got %v, %v", a, b)
	}
	if a, b := parseTreasuryYields(`not-json`); a != nil || b != nil {
		t.Fatalf("expected nil yields on invalid JSON, got %v, %v", a, b)
	}
}

func TestParseTopRelatedTickers(t *testing.T) {
	raw := `{"results":[{"ticker":"tsla"},{"ticker":"F"},{"ticker":"gm"},{"ticker":"RIVN"},{"ticker":"F"},{"ticker":"LCID"},{"ticker":"NIO"},{"ticker":"XPEV"}]}`
	peers := parseTopRelatedTickers(raw, "TSLA", 5)
	want := []string{"F", "GM", "RIVN", "LCID", "NIO"}
	if len(peers) != len(want) {
		t.Fatalf("expected %d peers, got %v", len(want), peers)
	}
	for i := range want {
		if peers[i] != want[i] {
			t.Errorf("peer[%d] = %q, want %q", i, peers[i], want[i])
		}
	}
}

func TestEvidenceCollector_SPCXNegativeEarningsNetCashAndAlignedPeers(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "SPCX"}
	ec.record("get_valuation_analysis", map[string]any{"ticker": "SPCX"}, `{
		"ticker": "SPCX",
		"gaap_ttm_net_income": -1200000000.0,
		"gaap_ttm_pe": null,
		"gaap_ttm_ev_ebitda": 48.25,
		"net_debt_used": -50640000000.0,
		"net_cash": 50640000000.0,
		"wacc": {"wacc_pct": 10.10},
		"dcf": {"dcf_applicable": false},
		"peer_multiples": {
			"aligned_peers": ["RKLB", "ASTS"],
			"aligned_peer_medians": {"ev_sales": 12.50, "ev_to_ebitda": 32.10}
		}
	}`)

	snap := ec.snapshot()
	if len(snap.Entries) != 1 {
		t.Fatalf("expected 1 evidence entry, got %d", len(snap.Entries))
	}
	entry := snap.Entries[0]
	for _, want := range []string{
		"net_cash=+$50.64B (net_debt=-$50.64B)",
		"gaap_pe=N/A (negative or near-zero TTM GAAP net income)",
		"gaap_ev_ebitda=48.25x",
		"aligned_peers(RKLB,ASTS)=[ev_sales=12.50 ev_to_ebitda=32.10]",
	} {
		if !strings.Contains(entry, want) {
			t.Errorf("expected %q in EvidenceLedger entry, got: %s", want, entry)
		}
	}
}

func TestEvidenceCollector_EdgeGuardsDebtHeavyExtremePEProFormaAndSkewPP(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "DEBTCO"}
	ec.record("get_valuation_analysis", map[string]any{"ticker": "DEBTCO"}, `{
		"ticker": "DEBTCO",
		"gaap_ttm_net_income": 1000000.0,
		"gaap_ttm_pe": null,
		"yf_info_pe": 1450.2,
		"pe_status": "NM (>1000x)",
		"gaap_ttm_ebitda": 500000000.0,
		"gaap_ttm_ev_ebitda": 18.40,
		"pro_forma_ev_ebitda": 23.00,
		"net_debt_used": 4200000000.0,
		"net_cash": null,
		"wacc": {"wacc_pct": 8.75},
		"dcf": {"dcf_applicable": true, "dcf_base_value": 45.00}
	}`)
	ec.record("get_options_iv", map[string]any{"ticker": "DEBTCO"}, `{
		"ticker": "DEBTCO",
		"available": true,
		"atm_iv_pct": 38.50,
		"iv_to_garch_ratio": 1.08,
		"iv_regime": "fair",
		"suggested_strategy": "zero_cost_collar",
		"put_call_skew_pct": -3.16,
		"put_call_skew_unit": "iv_percentage_points",
		"skew_direction": "call_skewed",
		"implied_move_pct": 5.20
	}`)

	snap := ec.snapshot()
	if len(snap.Entries) != 2 {
		t.Fatalf("expected 2 evidence entries, got %d", len(snap.Entries))
	}
	valEntry := snap.Entries[0]
	if strings.Contains(valEntry, "net_cash=") {
		t.Errorf("expected debt-heavy company (net_cash=null) NOT to log net_cash, got: %s", valEntry)
	}
	for _, want := range []string{"gaap_pe=NM (>1000x)", "gaap_ev_ebitda=18.40x", "pro_forma_ev_ebitda=23.00x"} {
		if !strings.Contains(valEntry, want) {
			t.Errorf("expected %q in valuation entry, got: %s", want, valEntry)
		}
	}

	optEntry := snap.Entries[1]
	if !strings.Contains(optEntry, "otm_skew=-3.16pp (call_skewed)") {
		t.Errorf("expected options entry to include otm_skew=-3.16pp (call_skewed), got: %s", optEntry)
	}
}

func TestEvidenceCollector_BankModeAndOTMSkew(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "JPM"}
	ec.record("get_valuation_analysis", map[string]any{"ticker": "JPM"}, `{
		"ticker": "JPM",
		"is_financial_sector": true,
		"gaap_ttm_net_income": 55000000000.0,
		"gaap_ttm_pe": 12.80,
		"gaap_ttm_pretax_income": 71000000000.0,
		"gaap_ttm_pretax_margin": 41.25,
		"net_cash": null,
		"gaap_ttm_ev_ebitda": null,
		"wacc": {"wacc_pct": 9.80},
		"peer_multiples": {
			"target": {"price_to_sales": 3.95, "price_to_book": 2.15, "price_to_tangible_book": 2.65},
			"aligned_peers": ["BAC", "C", "WFC"],
			"aligned_peer_medians": {"pe": 11.40, "price_to_sales": 2.90, "price_to_book": 1.45}
		}
	}`)
	ec.record("get_options_iv", map[string]any{"ticker": "JPM"}, `{
		"ticker": "JPM",
		"available": true,
		"atm_iv_pct": 24.50,
		"iv_to_garch_ratio": 1.10,
		"iv_regime": "fair",
		"suggested_strategy": "zero_cost_collar",
		"put_call_skew_pct": 9.72,
		"put_call_skew_unit": "iv_percentage_points",
		"put_call_skew_definition": "OTM Put IV (~5-10% OTM) - OTM Call IV (~5-10% OTM), in IV percentage points",
		"otm_put_iv_pct": 29.80,
		"otm_call_iv_pct": 20.08,
		"skew_direction": "put_skewed",
		"implied_move_pct": 3.60
	}`)

	snap := ec.snapshot()
	if len(snap.Entries) != 2 {
		t.Fatalf("expected 2 evidence entries, got %d", len(snap.Entries))
	}
	valEntry := snap.Entries[0]
	for _, forbidden := range []string{"net_cash=", "gaap_ev_ebitda=", "pro_forma_ev_ebitda="} {
		if strings.Contains(valEntry, forbidden) {
			t.Errorf("expected bank mode NOT to log %q, got: %s", forbidden, valEntry)
		}
	}
	for _, want := range []string{
		"sector=FinancialServices (EV/NetCash suppressed)",
		"gaap_pretax_margin=41.25%",
		"gaap_pe=12.80",
		"p_s=3.95x",
		"p_b=2.15x",
		"p_tbv=2.65x",
		"aligned_peers(BAC,C,WFC)=[pe=11.40 price_to_book=1.45 price_to_sales=2.90]",
	} {
		if !strings.Contains(valEntry, want) {
			t.Errorf("expected %q in bank EvidenceLedger entry, got: %s", want, valEntry)
		}
	}

	optEntry := snap.Entries[1]
	if !strings.Contains(optEntry, "otm_skew=+9.72pp (put_skewed; OTM Put 29.80% - OTM Call 20.08%)") {
		t.Errorf("expected OTM skew label with component IVs, got: %s", optEntry)
	}
}

func TestEvidenceCollector_ADRCurrencyNormalizationAndFallbackPeers(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "NVO"}
	ec.record("get_valuation_analysis", map[string]any{"ticker": "NVO"}, `{
		"ticker": "NVO",
		"financial_currency": "DKK",
		"trading_currency": "USD",
		"fx_rate_applied": 0.145,
		"gaap_ttm_pe": 24.10,
		"gaap_ttm_ev_ebitda": 18.20,
		"wacc": {"wacc_pct": 8.40},
		"dcf": {"dcf_applicable": true, "dcf_base_value": 115.00},
		"reverse_dcf_implied_cagr_pct": 11.20,
		"peer_multiples": {
			"peer_source": "industry_fallback",
			"aligned_peers": ["LLY", "MRK", "ABBV", "PFE"],
			"aligned_peer_medians": {"pe": 22.50, "ev_to_ebitda": 16.40}
		}
	}`)

	snap := ec.snapshot()
	if len(snap.Entries) != 1 {
		t.Fatalf("expected 1 evidence entry, got %d", len(snap.Entries))
	}
	entry := snap.Entries[0]
	for _, want := range []string{
		"fx=DKK->USD (rate=0.1450; valuation normalized to USD, raw quarterly statements in DKK)",
		"aligned_peers(LLY,MRK,ABBV,PFE)=[ev_to_ebitda=16.40 pe=22.50]",
	} {
		if !strings.Contains(entry, want) {
			t.Errorf("expected %q in ADR EvidenceLedger entry, got: %s", want, entry)
		}
	}
}

func TestEvidenceCollector_GOOGLDistortionsCapexWideCollarAndBetaLabels(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "GOOGL"}
	ec.record("analyze_price_volatility", map[string]any{"ticker": "GOOGL"}, `{
		"ticker": "GOOGL",
		"latest_close": 175.50,
		"annualized_vol_20d_pct": 28.4,
		"max_drawdown_pct": -19.2,
		"volatility_regime": "moderate",
		"hmm_regime": "stressed",
		"hmm_regime_probs": {"calm": 0.01, "normal": 0.02, "stressed": 0.97},
		"var_95_daily_pct": -4.85,
		"cvar_95_daily_pct": -6.72,
		"tail_risk_method": "garch_t_fhs",
		"garch_nu": 6.42,
		"trend_signal": "bearish_below_50_200",
		"beta_spy": 1.18,
		"risk_free_rate_pct": 4.21
	}`)
	ec.record("get_valuation_analysis", map[string]any{"ticker": "GOOGL"}, `{
		"ticker": "GOOGL",
		"earnings_distortion_flag": true,
		"earnings_distortion_reason": "GAAP TTM net income exceeds 125% of operating income due to non-operating gains",
		"roe_distorted": true,
		"capex_cycle_flag": true,
		"capex_to_revenue_pct": 18.75,
		"normalized_capex_dcf_base": 189.60,
		"two_stage_capex_dcf_base": 189.60,
		"two_stage_capex_assumptions": "Y1-2 elevated Capex tapering to 18% by Y5",
		"dcf_10y_fade_base": 245.10,
		"dcf_10y_fade_assumptions": "Y1-5 @ 10.0% FCF CAGR, Y6-10 linear fade to 2.5% TG",
		"last_q_capex": 51360000000.0,
		"qoq_capex_growth_pct": 14.3,
		"quarterly_non_op_gaps": [
			{"period": "Q3", "operating_income": 32000000000.0, "pretax_income": 23300000000.0, "non_op_gap": -8700000000.0},
			{"period": "Q2", "operating_income": 30000000000.0, "pretax_income": 128000000000.0, "non_op_gap": 98000000000.0}
		],
		"liquidity_composition_warning": true,
		"cash_and_equivalents": 24000000000.0,
		"short_term_investments": 76000000000.0,
		"st_investments_pct_of_cash": 76.0,
		"pure_cash_net_debt": 5000000000.0,
		"ttm_stock_issuance": 62000000000.0,
		"ttm_common_issuance": 42900000000.0,
		"ttm_preferred_issuance": 19100000000.0,
		"preferred_stock_bs": 18020000000.0,
		"preferred_stock_bs_4q_delta": 18020000000.0,
		"common_apic_4q_delta": 42900000000.0,
		"preferred_issuance_source": "balance_sheet_4q_delta",
		"equity_issuance_audit_warning": true,
		"zero_buyback_quarters": ["2026-09-30", "2026-06-30", "2026-03-31"],
		"ttm_stock_repurchase": 12000000000.0,
		"net_equity_issuance": 50000000000.0,
		"ttm_debt_issuance": 15000000000.0,
		"active_equity_dilution_flag": true,
		"wacc": {"wacc_pct": 9.10, "beta_blume": 1.07, "risk_free_pct": 4.45},
		"yf_info_ev_sales": 12.18,
		"gaap_fcf_to_ni_pct": 102.9,
		"sbc_adj_fcf_to_ni_pct": 86.6,
		"eps_feed_anomaly_flag": true,
		"reconciled_ttm_eps": 4.66,
		"eps_feed_anomaly_note": "Q3 EPS $2.70 vs implied $1.31",
		"dcf": {"dcf_applicable": true, "dcf_base_value": 158.00},
		"peer_multiples": {
			"aligned_peers": ["META", "MSFT"],
			"aligned_peer_medians": {"ev_to_ebitda": 18.20, "forward_pe": 24.50},
			"peers": [
				{"ticker": "META", "ev_to_ebitda": 16.40, "forward_pe": 22.10, "pe": 25.30, "gross_margin_pct": 81.2, "operating_margin_pct": 41.5, "peer_earnings_distorted": true},
				{"ticker": "MSFT", "ev_to_ebitda": 20.00, "forward_pe": 26.90, "pe": 31.00, "gross_margin_pct": 69.5, "operating_margin_pct": 44.6}
			]
		}
	}`)
	ec.record("get_options_iv", map[string]any{"ticker": "GOOGL"}, `{
		"ticker": "GOOGL",
		"available": true,
		"atm_iv_pct": 33.20,
		"iv_to_garch_ratio": 1.21,
		"iv_regime": "rich_options",
		"suggested_strategy": "cash_secured_put_or_wide_collar",
		"prefer_wide_collar": true,
		"put_call_skew_pct": 2.40,
		"skew_direction": "put_skewed",
		"implied_move_pct": 4.80,
		"suggested_collar": {"expiry": "2026-12-18", "put_strike": 160.00, "call_strike": 190.00, "put_price_used": 6.03, "call_price_used": 5.63, "put_ask": 6.20, "call_bid": 5.50, "pricing_basis": "mid_to_mid", "net_cost": 0.40, "natural_net_cost": 0.70},
		"suggested_wide_collar": {"expiry": "2026-12-18", "put_strike": 160.00, "call_strike": 205.00, "put_price_used": 6.03, "call_price_used": 2.40, "put_ask": 6.20, "call_bid": 2.30, "pricing_basis": "mid_to_mid", "net_cost": 3.63, "natural_net_cost": 3.90, "upside_cap_pct": 16.81},
		"gex_profile": {"total_net_gex_m": -125.40, "gamma_regime": "negative_gamma", "gamma_flip": 182.50, "call_wall": 205.00, "put_wall": 160.00, "expiries_included": ["2026-12-18"]},
		"gex_volume_confluence": {"regime_confluence": "Double Air-Pocket", "confluence_zones": [{"level_type": "Support Floor", "price": 160.00, "volume_feature": "VAL", "gex_feature": "Put Wall", "interpretation": "Collar floor"}]}
	}`)

	snap := ec.snapshot()
	if len(snap.Entries) != 3 {
		t.Fatalf("expected 3 evidence entries, got %d", len(snap.Entries))
	}
	if snap.HMMRegime != "stressed" || snap.HMMRegimeProbPct == nil || *snap.HMMRegimeProbPct != 97.00 {
		t.Errorf("expected ledger HMMRegime=stressed and HMMRegimeProbPct=97.00, got regime=%q prob=%v", snap.HMMRegime, snap.HMMRegimeProbPct)
	}
	if !strings.Contains(snap.Entries[0], "1y_beta=1.18 (vs SPY)") || !strings.Contains(snap.Entries[0], "rf_3m_tbill=4.21%") || !strings.Contains(snap.Entries[0], "hmm_prob=97.00%") || !strings.Contains(snap.Entries[0], "var95=-4.85%, cvar95=-6.72% (garch_t_fhs), garch_nu=6.42") {
		t.Errorf("expected explicit 1y_beta, rf_3m_tbill, hmm_prob, and FHS tail labels in volatility entry, got: %s", snap.Entries[0])
	}
	for _, want := range []string{
		"5y_blume_beta=1.07",
		"rf_10y_treasury=4.45%",
		"earnings_distortion=TRUE (GAAP TTM net income exceeds 125% of operating income due to non-operating gains)",
		"roe_distorted=TRUE",
		"capex_cycle=TRUE (capex/rev=18.75%, two_stage_capex_dcf_base=$189.60; Y1-2 elevated Capex tapering to 18% by Y5)",
		"dcf_10y_fade_base=$245.10 (Y1-5 @ 10.0% FCF CAGR, Y6-10 linear fade to 2.5% TG)",
		"yf_info_ev_sales=12.18x",
		"fcf_conv: gaap=102.90%, sbc_adj=86.60%",
		"peer_earnings_distorted=TRUE*",
		"eps_feed_anomaly=TRUE (reconciled_ttm_eps=$4.66; Q3 EPS $2.70 vs implied $1.31)",
		"last_q_capex=$51.36B (+14.3% QoQ)",
		"non_op_swings: Q3:-$8.70B, Q2:+$98.00B",
		"liquidity_split: cash_equiv=$24.00B vs st_inv=$76.00B (76.00% of cash); pure_cash_net_debt=$5.00B",
		"equity_issuance: issued=$62.00B (common=$42.90B, pref=$19.10B), repurchased=$12.00B, net_dilution=$50.00B, debt_issued=$15.00B [ACTIVE_DILUTION]",
		"bs_pref=$18.02B (+$18.02B 4Q) [src=balance_sheet_4q_delta], apic_4q_delta=$42.90B [VERIFY_FULL_YTD_EQUITY_ISSUANCE_IN_10Q_8K]",
		"zero_buyback_qs=[2026-09-30, 2026-06-30, 2026-03-31]",
		"peer_rows: META(ev_ebitda=16.40x, fwd_pe=22.10, pe=25.30, gm=81.2%, om=41.5%, peer_earnings_distorted=TRUE*); MSFT(ev_ebitda=20.00x, fwd_pe=26.90, pe=31.00, gm=69.5%, om=44.6%)",
	} {
		if !strings.Contains(snap.Entries[1], want) {
			t.Errorf("expected %q in valuation entry, got: %s", want, snap.Entries[1])
		}
	}
	for _, want := range []string{
		"prefer_wide_collar=true",
		"collar=$160.00P/$190.00C exp=2026-12-18 (mid_to_mid: $6.03 mid - $5.63 mid = $0.40 mid-to-mid net debit) [natural: $6.20 ask - $5.50 bid = $0.70 natural net debit]",
		"wide_collar=$160.00P/$205.00C (mid_to_mid: $6.03 mid - $2.40 mid = $3.63 mid-to-mid net debit) cap=+16.81% [natural: $6.20 ask - $2.30 bid = $3.90 natural net debit]",
		"net_gex=$-125.40M/1%, gamma_regime=negative_gamma, gamma_flip=$182.50, call_wall=$205.00, put_wall=$160.00",
		"confluence_regime=\"Double Air-Pocket\"",
	} {
		if !strings.Contains(snap.Entries[2], want) {
			t.Errorf("expected %q in options entry, got: %s", want, snap.Entries[2])
		}
	}
}

func TestEvidenceCollector_Records4QTable(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "GOOGL"}
	ec.record("get_financials", map[string]any{"ticker": "GOOGL"}, `{
		"ticker": "GOOGL",
		"income_statement": [
			{"period_end": "2026-09-30", "metrics": {"Total Revenue": 127577000000, "Gross Profit": 77694000000, "Operating Income": 40576000000, "Net Income": 26300000000, "Diluted EPS": 2.12}},
			{"period_end": "2026-06-30", "metrics": {"Operating Revenue": 120000000000, "Gross Profit": 73000000000, "Operating Income": 40770000000, "Net Income Common Stockholders": 25000000000, "Basic EPS": 2.02}}
		],
		"cash_flow": [
			{"period_end": "2026-09-30", "metrics": {"Operating Cash Flow": 44100000000, "Capital Expenditure": -51360000000, "Free Cash Flow": -7260000000, "Repurchase Of Capital Stock": 0}},
			{"period_end": "2026-06-30", "metrics": {"Operating Cash Flow": 39070000000, "Capital Expenditure": -44920000000, "Repurchase Of Capital Stock": 0}}
		]
	}`)
	ec.record("get_options_iv", map[string]any{"ticker": "GOOGL"}, `{
		"ticker": "GOOGL",
		"available": true,
		"atm_iv_pct": 40.87,
		"suggested_collar": {"expiry": "2026-12-24", "put_strike": 245.0, "call_strike": 295.0, "put_price_used": 3.80, "call_price_used": 4.12, "put_ask": 4.10, "call_bid": 3.80, "net_cost": -0.32, "natural_net_cost": 0.30}
	}`)
	snap := ec.snapshot()
	if len(snap.Entries) != 2 ||
		!strings.Contains(snap.Entries[0], "4q_table: 2026-06-30(rev=$120.00B gm=60.8% oi=$40.77B om=34.0% ni=$25.00B eps=$2.02 ocf=$39.07B capex=$44.92B fcf=$-5.85B buyback=$0.00B); 2026-09-30(rev=$127.58B gm=60.9% oi=$40.58B om=31.8% ni=$26.30B eps=$2.12 ocf=$44.10B capex=$51.36B fcf=$-7.26B buyback=$0.00B)") {
		t.Fatalf("unexpected 4q_table entry: %v", snap.Entries)
	}
	if !strings.Contains(snap.Entries[1], "+$0.32 mid-to-mid net credit") || !strings.Contains(snap.Entries[1], "$0.30 natural net debit") {
		t.Fatalf("expected signed collar credit/debit in options entry, got: %s", snap.Entries[1])
	}
}

func TestMarketDateString_EasternTime(t *testing.T) {
	// 2026-11-24T01:30:00Z is 2026-11-23 20:30:00 EST in America/New_York
	utcTime, err := time.Parse(time.RFC3339, "2026-11-24T01:30:00Z")
	if err != nil {
		t.Fatalf("time.Parse error: %v", err)
	}
	got := marketDateString(utcTime)
	want := "2026-11-23"
	if got != want {
		t.Errorf("marketDateString(%v) = %q, want %q", utcTime, got, want)
	}
}

func TestEvidenceCollector_GrossAPICDeltaAndCommonIssuanceTruncation(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "GOOGL"}
	ec.record("analyze_price_volatility", map[string]any{"ticker": "GOOGL"}, `{
		"ticker": "GOOGL",
		"latest_close": 282.10,
		"annualized_vol_20d_pct": 61.35,
		"max_drawdown_pct": -30.88,
		"volatility_regime": "high",
		"trend_signal": "bearish_below_50_200",
		"returns_pct": {
			"one_week_pct": -2.10,
			"one_month_pct": -8.50,
			"three_month_pct": -15.20,
			"six_month_pct": -22.40,
			"one_year_pct": 4.10
		}
	}`)
	ec.record("get_ticker_overview", map[string]any{"ticker": "GOOGL"}, `{
		"results": {
			"market_cap": 3260000000000.0
		}
	}`)
	ec.record("get_valuation_analysis", map[string]any{"ticker": "GOOGL"}, `{
		"ticker": "GOOGL",
		"market_cap": 3470000000000.0,
		"ttm_stock_issuance": 30390000000.0,
		"ttm_common_issuance": 12370000000.0,
		"ttm_preferred_issuance": 18020000000.0,
		"ttm_stock_repurchase": 5500000000.0,
		"net_equity_issuance": 24890000000.0,
		"preferred_stock_bs": 18020000000.0,
		"preferred_stock_bs_4q_delta": 18020000000.0,
		"preferred_issuance_source": "balance_sheet_4q_delta",
		"gross_common_apic_4q_delta": 53940000000.0,
		"common_apic_4q_delta_ex_sbc": 23530000000.0,
		"common_apic_4q_delta": 23530000000.0,
		"common_issuance_nonzero_qs": 1,
		"common_issuance_truncated": true,
		"issuance_feed_incomplete": true,
		"common_issuance_audit_note": "Cash flow feed captured only 1 quarter(s) of common issuance ($12.37B) while balance sheet Common+APIC expanded +$53.94B gross (+$23.53B ex-SBC); cumulative YTD common/ATM offerings should be cross-checked in SEC filings",
		"equity_issuance_audit_warning": true,
		"zero_buyback_quarters": ["2026-09-30", "2026-06-30", "2026-03-31"]
	}`)

	snap := ec.snapshot()
	if snap.MarketCap != 3470000000000.0 {
		t.Errorf("expected live valuation market_cap 3470000000000, got %.0f", snap.MarketCap)
	}
	if len(snap.Entries) != 3 {
		t.Fatalf("expected 3 evidence entries, got %d", len(snap.Entries))
	}
	if !strings.Contains(snap.Entries[0], "returns_pct=[1w=-2.10%, 1m=-8.50%, 3m=-15.20%, 6m=-22.40%, 1y=4.10%]") {
		t.Errorf("expected returns_pct in volatility entry, got: %s", snap.Entries[0])
	}
	entry := snap.Entries[2]
	for _, want := range []string{
		"equity_issuance: PARTIAL_CF_SUBTOTAL=$30.39B (common=$12.37B, pref=$18.02B), repurchased=$5.50B, net_dilution=$24.89B, debt_issued=$0 [ISSUANCE_FEED_INCOMPLETE]",
		"bs_pref=$18.02B (+$18.02B 4Q) [src=balance_sheet_4q_delta]",
		"gross_apic_4q_delta=$53.94B (ex_sbc=$23.53B)",
		"common_issuance_truncated=TRUE (nonzero_qs=1)",
		"[Cash flow feed captured only 1 quarter(s) of common issuance ($12.37B) while balance sheet Common+APIC expanded +$53.94B gross (+$23.53B ex-SBC); cumulative YTD common/ATM offerings should be cross-checked in SEC filings]",
		"zero_buyback_qs=[2026-09-30, 2026-06-30, 2026-03-31]",
	} {
		if !strings.Contains(entry, want) {
			t.Errorf("expected %q in entry, got: %s", want, entry)
		}
	}
}

func TestEvidenceCollector_FHSHardeningFields(t *testing.T) {
	ec := &evidenceCollector{targetTicker: "NVDA"}
	ec.record("analyze_price_volatility", map[string]any{"ticker": "NVDA"}, `{
		"ticker": "NVDA",
		"latest_close": 142.50,
		"annualized_vol_20d_pct": 44.20,
		"garch_vol_annualized_pct": 46.80,
		"max_drawdown_pct": -24.50,
		"volatility_regime": "elevated",
		"trend_signal": "bullish_above_50_200",
		"var_95_daily_pct": -4.65,
		"cvar_95_daily_pct": -6.30,
		"tail_risk_method": "garch_t_fhs",
		"garch_model_type": "gjr_garch_111",
		"garch_gamma": 0.1425,
		"garch_nu": 6.85,
		"var_95_5d_fhs_pct": -10.85,
		"cvar_95_5d_fhs_pct": -14.40,
		"var_99_evt_pct": -7.90,
		"cvar_99_evt_pct": -9.85,
		"fhs_diagnostics_ok": true,
		"fhs_thin_99_tail": true,
		"fhs_bad_ticks_removed": 1,
		"fhs_stale_bars_removed": 2
	}`)

	snap := ec.snapshot()
	if len(snap.Entries) != 1 {
		t.Fatalf("expected 1 evidence entry, got %d", len(snap.Entries))
	}
	got := snap.Entries[0]
	for _, want := range []string{
		"var95=-4.65%, cvar95=-6.30% (garch_t_fhs)",
		"garch_model=gjr_garch_111",
		"garch_gamma=0.1425",
		"garch_nu=6.85",
		"var95_5d=-10.85%, cvar95_5d=-14.40%",
		"var99_evt=-7.90%, cvar99_evt=-9.85%",
		"fhs_diag_ok=true",
		"thin_99_tail=true",
		"fhs_hygiene=[bad_ticks=1, stale_bars=2]",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("expected %q in volatility evidence entry, got: %s", want, got)
		}
	}
}
