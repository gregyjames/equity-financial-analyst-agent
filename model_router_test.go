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

	// Actual API usage telemetry via RecordWithUsage.
	uTracker := NewPhaseTracker()
	uTracker.RecordWithUsage("research", TierFast, "gemini-2.5-flash", 3, 250*time.Millisecond, 1000, 2000, 1200, 300, 450, 80)
	uTracker.RecordWithUsage("synthesis", TierReasoning, "gemini-2.5-pro", 1, 500*time.Millisecond, 3000, 4000, 2500, 1000, 900, 400)
	uSummary := uTracker.Summary()
	if !strings.Contains(uSummary, "tokens: in=1200 cached=300 out=450 thought=80") ||
		!strings.Contains(uSummary, "tokens: in=3700 cached=1300 out=1350 thought=480") {
		t.Fatalf("unexpected actual-usage Summary() output:\n%s", uSummary)
	}
}
