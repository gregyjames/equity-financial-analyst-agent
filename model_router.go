package main

import (
	"fmt"
	"strings"
	"sync"
	"time"
)

const defaultFallbackModel = "gemini-2.5-flash"

// ModelTier identifies the capability tier for a given agent phase.
type ModelTier string

const (
	TierFast      ModelTier = "fast"
	TierReasoning ModelTier = "reasoning"
	TierCritic    ModelTier = "critic"
)

// ModelConfig configures per-tier model overrides and thinking levels with a shared fallback default.
type ModelConfig struct {
	DefaultModel      string
	FastModel         string
	ReasoningModel    string
	CriticModel       string
	FastThinking      string
	ReasoningThinking string
	CriticThinking    string
}

// ModelPricing defines per-1M token USD rates for input, cached input, and output/thought tokens.
type ModelPricing struct {
	InputPer1M  float64
	CachedPer1M float64
	OutputPer1M float64
}

var modelPricingTable = []struct {
	prefix  string
	pricing ModelPricing
}{
	{"gemini-4-hydrogen", ModelPricing{InputPer1M: 1.50, CachedPer1M: 0.075, OutputPer1M: 7.50}},
	{"gemini-4-neon", ModelPricing{InputPer1M: 3.00, CachedPer1M: 0.15, OutputPer1M: 15.00}},
	{"gemini-4-argon", ModelPricing{InputPer1M: 2.00, CachedPer1M: 0.10, OutputPer1M: 10.00}},
	{"gemini-4-carbon", ModelPricing{InputPer1M: 2.00, CachedPer1M: 0.10, OutputPer1M: 10.00}},
	{"gemini-3.8-flash", ModelPricing{InputPer1M: 0.75, CachedPer1M: 0.0375, OutputPer1M: 3.75}},
	{"gemini-3.7", ModelPricing{InputPer1M: 0.75, CachedPer1M: 0.0375, OutputPer1M: 3.75}},
	{"gemini-3.6", ModelPricing{InputPer1M: 0.75, CachedPer1M: 0.0375, OutputPer1M: 3.75}},
	{"gemini-3.5-flash-lite", ModelPricing{InputPer1M: 0.30, CachedPer1M: 0.015, OutputPer1M: 2.50}},
	{"gemini-2.5-flash", ModelPricing{InputPer1M: 0.30, CachedPer1M: 0.03, OutputPer1M: 2.50}},
	{"gemini-2.5-pro", ModelPricing{InputPer1M: 1.25, CachedPer1M: 0.125, OutputPer1M: 10.00}},
}

// LookupModelPricing returns per-1M token USD pricing for known Gemini models by prefix.
func LookupModelPricing(model string) (ModelPricing, bool) {
	norm := strings.ToLower(strings.TrimSpace(model))
	if norm == "" {
		return ModelPricing{}, false
	}
	for _, entry := range modelPricingTable {
		if strings.HasPrefix(norm, entry.prefix) {
			return entry.pricing, true
		}
	}
	return ModelPricing{}, false
}

// EstimatePhaseCostUSD estimates USD cost for a PhaseMetric using actual tokens (or char estimates if 0).
func EstimatePhaseCostUSD(m PhaseMetric) float64 {
	pricing, ok := LookupModelPricing(m.Model)
	if !ok {
		return 0
	}
	inTok, cachedTok, outTok, thoughtTok := m.EstInputTokens, 0, m.EstOutputTokens, 0
	if m.ActualInputTokens > 0 || m.ActualOutputTokens > 0 || m.ActualThoughtTokens > 0 {
		inTok = m.ActualInputTokens
		cachedTok = m.ActualCachedTokens
		outTok = m.ActualOutputTokens
		thoughtTok = m.ActualThoughtTokens
	}
	nonCachedIn := max(0, inTok-cachedTok)
	return (float64(nonCachedIn)*pricing.InputPer1M +
		float64(cachedTok)*pricing.CachedPer1M +
		float64(outTok+thoughtTok)*pricing.OutputPer1M) / 1_000_000.0
}

// ModelRouter resolves the concrete model name for each ModelTier.
type ModelRouter struct {
	cfg ModelConfig
}

// NewModelRouter constructs a ModelRouter, defaulting DefaultModel to gemini-2.5-flash if empty.
func NewModelRouter(cfg ModelConfig) *ModelRouter {
	cfg.DefaultModel = strings.TrimSpace(cfg.DefaultModel)
	cfg.FastModel = strings.TrimSpace(cfg.FastModel)
	cfg.ReasoningModel = strings.TrimSpace(cfg.ReasoningModel)
	cfg.CriticModel = strings.TrimSpace(cfg.CriticModel)
	cfg.FastThinking = strings.ToLower(strings.TrimSpace(cfg.FastThinking))
	cfg.ReasoningThinking = strings.ToLower(strings.TrimSpace(cfg.ReasoningThinking))
	cfg.CriticThinking = strings.ToLower(strings.TrimSpace(cfg.CriticThinking))
	if cfg.DefaultModel == "" {
		cfg.DefaultModel = defaultFallbackModel
	}
	return &ModelRouter{cfg: cfg}
}

// For returns the configured model for tier, applying the tier fallback chain.
func (r *ModelRouter) For(tier ModelTier) string {
	if r == nil {
		return defaultFallbackModel
	}
	switch tier {
	case TierFast:
		if r.cfg.FastModel != "" {
			return r.cfg.FastModel
		}
		return r.cfg.DefaultModel
	case TierReasoning:
		if r.cfg.ReasoningModel != "" {
			return r.cfg.ReasoningModel
		}
		return r.cfg.DefaultModel
	case TierCritic:
		if r.cfg.CriticModel != "" {
			return r.cfg.CriticModel
		}
		if r.cfg.ReasoningModel != "" {
			return r.cfg.ReasoningModel
		}
		return r.cfg.DefaultModel
	default:
		return r.cfg.DefaultModel
	}
}

// ThinkingLevelFor returns the configured thinking level for tier (defaults: fast=low, reasoning=medium, critic=medium).
func (r *ModelRouter) ThinkingLevelFor(tier ModelTier) string {
	if r == nil {
		if tier == TierFast {
			return "low"
		}
		return "medium"
	}
	switch tier {
	case TierFast:
		if r.cfg.FastThinking != "" {
			return r.cfg.FastThinking
		}
		return "low"
	case TierReasoning:
		if r.cfg.ReasoningThinking != "" {
			return r.cfg.ReasoningThinking
		}
		return "medium"
	case TierCritic:
		if r.cfg.CriticThinking != "" {
			return r.cfg.CriticThinking
		}
		return "medium"
	default:
		return "low"
	}
}

// IsMultiModel reports whether fast research and reasoning synthesis use distinct models.
func (r *ModelRouter) IsMultiModel() bool {
	if r == nil {
		return false
	}
	return r.For(TierFast) != r.For(TierReasoning)
}

// Describe returns a concise human-readable summary of resolved models per tier.
func (r *ModelRouter) Describe() string {
	return fmt.Sprintf("fast=%s, reasoning=%s, critic=%s",
		r.For(TierFast),
		r.For(TierReasoning),
		r.For(TierCritic),
	)
}

// PhaseMetric records latency, step count, and token telemetry for one execution phase.
type PhaseMetric struct {
	Phase               string
	Tier                ModelTier
	Model               string
	Steps               int
	Duration            time.Duration
	InputChars          int
	OutputChars         int
	EstInputTokens      int
	EstOutputTokens     int
	ActualInputTokens   int
	ActualCachedTokens  int
	ActualOutputTokens  int
	ActualThoughtTokens int
}

// PhaseTracker is a thread-safe recorder of per-phase latency and token telemetry.
type PhaseTracker struct {
	mu      sync.Mutex
	metrics []PhaseMetric
}

// NewPhaseTracker creates an empty PhaseTracker.
func NewPhaseTracker() *PhaseTracker {
	return &PhaseTracker{}
}

// Record appends a phase telemetry entry, estimating tokens as chars / 4.
func (t *PhaseTracker) Record(phase string, tier ModelTier, model string, steps int, d time.Duration, inChars, outChars int) {
	t.RecordWithUsage(phase, tier, model, steps, d, inChars, outChars, 0, 0, 0, 0)
}

// RecordWithUsage appends a phase telemetry entry with actual API token usage alongside char estimates.
func (t *PhaseTracker) RecordWithUsage(
	phase string,
	tier ModelTier,
	model string,
	steps int,
	d time.Duration,
	inChars, outChars int,
	inTok, cachedTok, outTok, thoughtTok int,
) {
	if t == nil {
		return
	}
	steps = max(0, steps)
	d = max(0, d)
	inChars = max(0, inChars)
	outChars = max(0, outChars)
	inTok = max(0, inTok)
	cachedTok = max(0, cachedTok)
	outTok = max(0, outTok)
	thoughtTok = max(0, thoughtTok)

	m := PhaseMetric{
		Phase:               strings.TrimSpace(phase),
		Tier:                tier,
		Model:               strings.TrimSpace(model),
		Steps:               steps,
		Duration:            d,
		InputChars:          inChars,
		OutputChars:         outChars,
		EstInputTokens:      inChars / 4,
		EstOutputTokens:     outChars / 4,
		ActualInputTokens:   inTok,
		ActualCachedTokens:  cachedTok,
		ActualOutputTokens:  outTok,
		ActualThoughtTokens: thoughtTok,
	}

	t.mu.Lock()
	t.metrics = append(t.metrics, m)
	t.mu.Unlock()
}

// Metrics returns a snapshot copy of all recorded PhaseMetric entries.
func (t *PhaseTracker) Metrics() []PhaseMetric {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	out := make([]PhaseMetric, len(t.metrics))
	copy(out, t.metrics)
	return out
}

// Summary formats a multi-line breakdown of recorded phases and totals for verbose logging.
func (t *PhaseTracker) Summary() string {
	metrics := t.Metrics()
	if len(metrics) == 0 {
		return ""
	}

	var b strings.Builder
	var totalSteps int
	var totalDur time.Duration
	var totalInTok, totalOutTok int
	var totalActIn, totalActCached, totalActOut, totalActThought int
	var totalCostUSD float64

	b.WriteString("[telemetry] Phase summary:\n")
	for _, m := range metrics {
		totalSteps += m.Steps
		totalDur += m.Duration
		totalInTok += m.EstInputTokens
		totalOutTok += m.EstOutputTokens
		totalActIn += m.ActualInputTokens
		totalActCached += m.ActualCachedTokens
		totalActOut += m.ActualOutputTokens
		totalActThought += m.ActualThoughtTokens
		cost := EstimatePhaseCostUSD(m)
		totalCostUSD += cost
		costSuffix := ""
		if cost > 0 {
			costSuffix = fmt.Sprintf(" (~$%.4f)", cost)
		}

		if m.ActualInputTokens > 0 || m.ActualOutputTokens > 0 || m.ActualThoughtTokens > 0 {
			fmt.Fprintf(&b, "  - %-12s tier=%-9s model=%-20s steps=%d dur=%s tokens: in=%d cached=%d out=%d thought=%d%s\n",
				m.Phase, m.Tier, m.Model, m.Steps, m.Duration.Round(time.Millisecond),
				m.ActualInputTokens, m.ActualCachedTokens, m.ActualOutputTokens, m.ActualThoughtTokens, costSuffix)
		} else {
			fmt.Fprintf(&b, "  - %-12s tier=%-9s model=%-20s steps=%d dur=%s est_tokens=~%d in / ~%d out%s\n",
				m.Phase, m.Tier, m.Model, m.Steps, m.Duration.Round(time.Millisecond), m.EstInputTokens, m.EstOutputTokens, costSuffix)
		}
	}
	totalCostSuffix := ""
	if totalCostUSD > 0 {
		totalCostSuffix = fmt.Sprintf(" total ~$%.4f", totalCostUSD)
	}
	if totalActIn > 0 || totalActOut > 0 || totalActThought > 0 {
		fmt.Fprintf(&b, "  - %-12s steps=%d dur=%s tokens: in=%d cached=%d out=%d thought=%d%s",
			"TOTAL", totalSteps, totalDur.Round(time.Millisecond),
			totalActIn, totalActCached, totalActOut, totalActThought, totalCostSuffix)
	} else {
		fmt.Fprintf(&b, "  - %-12s steps=%d dur=%s est_tokens=~%d in / ~%d out%s",
			"TOTAL", totalSteps, totalDur.Round(time.Millisecond), totalInTok, totalOutTok, totalCostSuffix)
	}

	return b.String()
}
