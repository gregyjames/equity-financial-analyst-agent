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

// ModelConfig configures per-tier model overrides with a shared fallback default.
type ModelConfig struct {
	DefaultModel   string
	FastModel      string
	ReasoningModel string
	CriticModel    string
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

		if m.ActualInputTokens > 0 || m.ActualOutputTokens > 0 || m.ActualThoughtTokens > 0 {
			fmt.Fprintf(&b, "  - %-12s tier=%-9s model=%-20s steps=%d dur=%s tokens: in=%d cached=%d out=%d thought=%d\n",
				m.Phase, m.Tier, m.Model, m.Steps, m.Duration.Round(time.Millisecond),
				m.ActualInputTokens, m.ActualCachedTokens, m.ActualOutputTokens, m.ActualThoughtTokens)
		} else {
			fmt.Fprintf(&b, "  - %-12s tier=%-9s model=%-20s steps=%d dur=%s est_tokens=~%d in / ~%d out\n",
				m.Phase, m.Tier, m.Model, m.Steps, m.Duration.Round(time.Millisecond), m.EstInputTokens, m.EstOutputTokens)
		}
	}
	if totalActIn > 0 || totalActOut > 0 || totalActThought > 0 {
		fmt.Fprintf(&b, "  - %-12s steps=%d dur=%s tokens: in=%d cached=%d out=%d thought=%d",
			"TOTAL", totalSteps, totalDur.Round(time.Millisecond),
			totalActIn, totalActCached, totalActOut, totalActThought)
	} else {
		fmt.Fprintf(&b, "  - %-12s steps=%d dur=%s est_tokens=~%d in / ~%d out",
			"TOTAL", totalSteps, totalDur.Round(time.Millisecond), totalInTok, totalOutTok)
	}

	return b.String()
}
