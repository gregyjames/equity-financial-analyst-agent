package main

import (
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestModelRouterFallbackChainsAndMultiModel(t *testing.T) {
	// Empty config defaults everything to gemini-2.5-flash and single-model mode.
	rDefault := NewModelRouter(ModelConfig{})
	if rDefault.For(TierFast) != "gemini-2.5-flash" ||
		rDefault.For(TierReasoning) != "gemini-2.5-flash" ||
		rDefault.For(TierCritic) != "gemini-2.5-flash" {
		t.Fatalf("unexpected default router resolution: %s", rDefault.Describe())
	}
	if rDefault.IsMultiModel() {
		t.Fatal("expected IsMultiModel()=false for empty config")
	}

	// ReasoningModel set, CriticModel unset -> Critic falls back to ReasoningModel.
	rMixed := NewModelRouter(ModelConfig{
		DefaultModel:   " gemini-2.5-flash ",
		ReasoningModel: " gemini-2.5-pro ",
	})
	if rMixed.For(TierFast) != "gemini-2.5-flash" {
		t.Fatalf("expected fast=gemini-2.5-flash, got %s", rMixed.For(TierFast))
	}
	if rMixed.For(TierReasoning) != "gemini-2.5-pro" {
		t.Fatalf("expected reasoning=gemini-2.5-pro, got %s", rMixed.For(TierReasoning))
	}
	if rMixed.For(TierCritic) != "gemini-2.5-pro" {
		t.Fatalf("expected critic fallback to reasoning=gemini-2.5-pro, got %s", rMixed.For(TierCritic))
	}
	if !rMixed.IsMultiModel() {
		t.Fatal("expected IsMultiModel()=true when fast != reasoning")
	}

	// Explicit overrides for all tiers.
	rFull := NewModelRouter(ModelConfig{
		DefaultModel:   "gemini-2.5-flash",
		FastModel:      "gemini-2.5-flash-lite",
		ReasoningModel: "gemini-2.5-pro",
		CriticModel:    "gemini-2.5-flash",
	})
	wantDesc := "fast=gemini-2.5-flash-lite, reasoning=gemini-2.5-pro, critic=gemini-2.5-flash"
	if rFull.Describe() != wantDesc {
		t.Fatalf("Describe() = %q, want %q", rFull.Describe(), wantDesc)
	}
	if !rFull.IsMultiModel() {
		t.Fatal("expected IsMultiModel()=true")
	}

	// ThinkingLevelFor defaults and overrides.
	if rDefault.ThinkingLevelFor(TierFast) != "low" ||
		rDefault.ThinkingLevelFor(TierReasoning) != "medium" ||
		rDefault.ThinkingLevelFor(TierCritic) != "medium" {
		t.Fatalf("unexpected default thinking levels")
	}
	rThink := NewModelRouter(ModelConfig{
		FastThinking:      "minimal",
		ReasoningThinking: "high",
		CriticThinking:    "low",
	})
	if rThink.ThinkingLevelFor(TierFast) != "minimal" ||
		rThink.ThinkingLevelFor(TierReasoning) != "high" ||
		rThink.ThinkingLevelFor(TierCritic) != "low" {
		t.Fatalf("unexpected overridden thinking levels")
	}
}

func TestPhaseTrackerConcurrencyAndSummary(t *testing.T) {
	tracker := NewPhaseTracker()
	if tracker.Summary() != "" {
		t.Fatalf("expected empty summary for new tracker, got %q", tracker.Summary())
	}

	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			tracker.Record(
				fmt.Sprintf("phase-%d", idx),
				TierFast,
				"gemini-2.5-flash",
				2,
				125*time.Millisecond,
				400,
				800,
			)
		}(i)
	}
	wg.Wait()

	metrics := tracker.Metrics()
	if len(metrics) != 8 {
		t.Fatalf("expected 8 recorded metrics, got %d", len(metrics))
	}
	for _, m := range metrics {
		if m.EstInputTokens != 100 || m.EstOutputTokens != 200 {
			t.Fatalf("unexpected token estimates: %+v", m)
		}
	}

	summary := tracker.Summary()
	if !strings.Contains(summary, "[telemetry] Phase summary:") ||
		!strings.Contains(summary, "TOTAL") ||
		!strings.Contains(summary, "steps=16") ||
		!strings.Contains(summary, "est_tokens=~800 in / ~1600 out") {
		t.Fatalf("unexpected Summary() output:\n%s", summary)
	}

	// Actual API usage telemetry via RecordWithUsage + USD cost telemetry.
	uTracker := NewPhaseTracker()
	uTracker.RecordWithUsage("research", TierFast, "gemini-2.5-flash", 3, 250*time.Millisecond, 1000, 2000, 1200, 300, 450, 80)
	uTracker.RecordWithUsage("synthesis", TierReasoning, "gemini-2.5-pro", 1, 500*time.Millisecond, 3000, 4000, 2500, 1000, 900, 400)
	uSummary := uTracker.Summary()
	if !strings.Contains(uSummary, "tokens: in=1200 cached=300 out=450 thought=80") ||
		!strings.Contains(uSummary, "tokens: in=3700 cached=1300 out=1350 thought=480") ||
		!strings.Contains(uSummary, "total ~$") {
		t.Fatalf("unexpected actual-usage Summary() output:\n%s", uSummary)
	}
}

func TestModelPricingAndCostEstimation(t *testing.T) {
	p, ok := LookupModelPricing("gemini-4-hydrogen-medium")
	if !ok || p.InputPer1M != 1.50 || p.CachedPer1M != 0.075 || p.OutputPer1M != 7.50 {
		t.Fatalf("unexpected pricing for gemini-4-hydrogen-medium: %+v ok=%v", p, ok)
	}
	if _, ok := LookupModelPricing("unknown-model"); ok {
		t.Fatal("expected ok=false for unknown model")
	}

	// Actual tokens: 1,000,000 in with 400,000 cached -> 600k non-cached @ $0.30 + 400k cached @ $0.03 + 100k out+thought @ $2.50
	// = 0.18 + 0.012 + 0.25 = $0.442
	cost := EstimatePhaseCostUSD(PhaseMetric{
		Model:               "gemini-2.5-flash",
		ActualInputTokens:   1_000_000,
		ActualCachedTokens:  400_000,
		ActualOutputTokens:  80_000,
		ActualThoughtTokens: 20_000,
	})
	if cost < 0.4419 || cost > 0.4421 {
		t.Fatalf("expected cost ~0.442, got %f", cost)
	}

	// Fallback to char estimates when actual tokens are 0.
	estCost := EstimatePhaseCostUSD(PhaseMetric{
		Model:           "gemini-2.5-pro",
		EstInputTokens:  1_000_000,
		EstOutputTokens: 100_000,
	})
	// 1.25 + 1.00 = 2.25
	if estCost < 2.249 || estCost > 2.251 {
		t.Fatalf("expected estCost ~2.25, got %f", estCost)
	}
}
