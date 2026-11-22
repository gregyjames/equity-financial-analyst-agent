package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"
)

const (
	episodesFileName = "episodes.json"
	factsFileName    = "facts.json"
	lessonsFileName  = "lessons.json"

	defaultMemoryDir   = ".agent_memory"
	defaultRecallTopK  = 5
	maxAutoFactLinks   = 5
	maxActiveLessons   = 50
	episodeHalfLifeDay = 90.0
	factHalfLifeDay    = 180.0
	lessonHalfLifeDay  = 365.0
)

func factHalfLifeDays(category string) float64 {
	switch strings.ToLower(strings.TrimSpace(category)) {
	case "catalyst":
		return 30.0
	case "valuation", "macro":
		return 90.0
	case "risk":
		return 180.0
	case "moat":
		return 365.0
	default:
		return factHalfLifeDay
	}
}

var stopWords = map[string]struct{}{
	"a": {}, "an": {}, "the": {}, "and": {}, "or": {}, "of": {}, "to": {},
	"in": {}, "for": {}, "on": {}, "with": {}, "is": {}, "are": {}, "was": {},
	"were": {}, "be": {}, "been": {}, "as": {}, "at": {}, "by": {}, "from": {},
	"that": {}, "this": {}, "it": {}, "its": {}, "into": {}, "over": {},
}

// OutcomeCheckpoint records an evaluation snapshot at a specific time horizon (e.g., "7d", "30d", "90d").
type OutcomeCheckpoint struct {
	EvaluatedAt         time.Time `json:"evaluated_at"`
	EvaluatedPrice      float64   `json:"evaluated_price"`
	ActualReturnPct     float64   `json:"actual_return_pct"`
	EvaluatedBenchPrice *float64  `json:"evaluated_bench_price,omitempty"`
	ExcessReturnPct     *float64  `json:"excess_return_pct,omitempty"`
	OutcomeStatus       string    `json:"outcome_status"` // hit, miss, neutral
}

// Episode records a single historical stock analysis and its optional outcome evaluation.
type Episode struct {
	ID                  string                       `json:"id"`
	Ticker              string                       `json:"ticker"`
	Timestamp           time.Time                    `json:"timestamp"`
	Rating              string                       `json:"rating"`     // BUY, HOLD, SELL
	Conviction          string                       `json:"conviction"` // High, Medium, Low
	PriceAtAnalysis     float64                      `json:"price_at_analysis"`
	ThesisSummary       string                       `json:"thesis_summary"`
	Sector              string                       `json:"sector,omitempty"`
	Tags                []string                     `json:"tags,omitempty"`
	RelatedTickers      []string                     `json:"related_tickers,omitempty"`
	Catalysts           []string                     `json:"catalysts,omitempty"`
	RiskTriggers        []string                     `json:"risk_triggers,omitempty"`
	BenchmarkTicker     string                       `json:"benchmark_ticker,omitempty"`
	BenchmarkPriceAt    float64                      `json:"benchmark_price_at,omitempty"`
	EvaluatedBenchPrice *float64                     `json:"evaluated_bench_price,omitempty"`
	ExcessReturnPct     *float64                     `json:"excess_return_pct,omitempty"`
	AnnualizedVolAt     float64                      `json:"annualized_vol_at,omitempty"`
	AppliedLessonIDs    []string                     `json:"applied_lesson_ids,omitempty"`
	EvaluatedAt         *time.Time                   `json:"evaluated_at,omitempty"`
	EvaluatedPrice      *float64                     `json:"evaluated_price,omitempty"`
	ActualReturnPct     *float64                     `json:"actual_return_pct,omitempty"`
	OutcomeStatus       string                       `json:"outcome_status,omitempty"` // hit, miss, neutral
	Checkpoints         map[string]OutcomeCheckpoint `json:"checkpoints,omitempty"`
}

// SemanticFact stores durable company, moat, risk, valuation, catalyst, or macro knowledge
// with A-MEM style bidirectional associative links.
type SemanticFact struct {
	ID           string     `json:"id"`
	Ticker       string     `json:"ticker"`
	Category     string     `json:"category"` // moat, risk, valuation, catalyst, macro
	Content      string     `json:"content"`
	Tags         []string   `json:"tags,omitempty"`
	LinkedIDs    []string   `json:"linked_ids,omitempty"`
	Confidence   float64    `json:"confidence"`
	Importance   float64    `json:"importance"`
	CreatedAt    time.Time  `json:"created_at"`
	UpdatedAt    time.Time  `json:"updated_at"`
	AccessCount  int        `json:"access_count"`
	ValidUntil   *time.Time `json:"valid_until,omitempty"`
	SupersededBy string     `json:"superseded_by,omitempty"`
}

// ProceduralLesson stores a distilled analytical rule or heuristic from self-improvement loops.
type ProceduralLesson struct {
	ID              string    `json:"id"`
	Scope           string    `json:"scope"` // "global" or ticker/sector
	Rule            string    `json:"rule"`
	Rationale       string    `json:"rationale"`
	SourceEpisodeID string    `json:"source_episode_id,omitempty"`
	Source          string    `json:"source,omitempty"` // "critique", "outcome", "manual"
	HelpfulCount    int       `json:"helpful_count,omitempty"`
	HarmfulCount    int       `json:"harmful_count,omitempty"`
	Deprecated      bool      `json:"deprecated,omitempty"`
	Confidence      float64   `json:"confidence"`
	TimesApplied    int       `json:"times_applied"`
	CreatedAt       time.Time `json:"created_at"`
}

// RecallQuery specifies parameters for hybrid multi-tier memory retrieval.
type RecallQuery struct {
	Ticker         string   `json:"ticker"`
	Query          string   `json:"query"`
	Tags           []string `json:"tags,omitempty"`
	RelatedTickers []string `json:"related_tickers,omitempty"`
	TopK           int      `json:"top_k,omitempty"`
}

// ScoredEpisode pairs an Episode with its hybrid retrieval score.
type ScoredEpisode struct {
	Episode Episode `json:"episode"`
	Score   float64 `json:"score"`
}

// ScoredFact pairs a SemanticFact with its hybrid retrieval score.
type ScoredFact struct {
	Fact  SemanticFact `json:"fact"`
	Score float64      `json:"score"`
}

// ScoredLesson pairs a ProceduralLesson with its hybrid retrieval score.
type ScoredLesson struct {
	Lesson ProceduralLesson `json:"lesson"`
	Score  float64          `json:"score"`
}

// RecallResult holds the ranked results across all three memory tiers.
type RecallResult struct {
	Episodes []ScoredEpisode `json:"episodes"`
	Facts    []ScoredFact    `json:"facts"`
	Lessons  []ScoredLesson  `json:"lessons"`
}

// MemoryStats summarizes the current contents of the MemoryStore.
type MemoryStats struct {
	TotalEpisodes     int `json:"total_episodes"`
	PendingEpisodes   int `json:"pending_episodes"`
	EvaluatedEpisodes int `json:"evaluated_episodes"`
	TotalFacts        int `json:"total_facts"`
	SupersededFacts   int `json:"superseded_facts,omitempty"`
	TotalLessons      int `json:"total_lessons"`
	DeprecatedLessons int `json:"deprecated_lessons,omitempty"`
}

// MemoryStore is a thread-safe, local-first, JSON-persisted multi-tier memory store.
type MemoryStore struct {
	mu       sync.RWMutex
	dir      string
	episodes []Episode
	facts    []SemanticFact
	lessons  []ProceduralLesson
	nowFunc  func() time.Time
}

// NewMemoryStore initializes a MemoryStore rooted at dir, loading any persisted JSON tiers.
func NewMemoryStore(dir string) (*MemoryStore, error) {
	dir = strings.TrimSpace(dir)
	if dir == "" {
		dir = defaultMemoryDir
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create memory dir %q: %w", dir, err)
	}

	s := &MemoryStore{
		dir:     dir,
		nowFunc: func() time.Time { return time.Now().UTC() },
	}

	if err := loadJSONFile(filepath.Join(dir, episodesFileName), &s.episodes); err != nil {
		return nil, fmt.Errorf("load episodes: %w", err)
	}
	if err := loadJSONFile(filepath.Join(dir, factsFileName), &s.facts); err != nil {
		return nil, fmt.Errorf("load facts: %w", err)
	}
	if err := loadJSONFile(filepath.Join(dir, lessonsFileName), &s.lessons); err != nil {
		return nil, fmt.Errorf("load lessons: %w", err)
	}

	return s, nil
}

func (s *MemoryStore) now() time.Time {
	if s.nowFunc != nil {
		return s.nowFunc().UTC()
	}
	return time.Now().UTC()
}

// RecordEpisode stores a new episodic stock analysis and persists episodes.json atomically.
func (s *MemoryStore) RecordEpisode(ep Episode) (Episode, error) {
	ticker := normalizeTicker(ep.Ticker)
	if ticker == "" {
		return Episode{}, errors.New("episode ticker is required")
	}

	ep.Ticker = ticker
	ep.Rating = strings.ToUpper(strings.TrimSpace(ep.Rating))
	ep.Conviction = strings.TrimSpace(ep.Conviction)
	ep.ThesisSummary = strings.TrimSpace(ep.ThesisSummary)
	ep.Sector = normalizeTag(ep.Sector)
	ep.Tags = dedupeStrings(ep.Tags, normalizeTag)
	ep.RelatedTickers = dedupeStrings(ep.RelatedTickers, normalizeTicker)
	ep.BenchmarkTicker = normalizeTicker(ep.BenchmarkTicker)
	ep.AppliedLessonIDs = dedupeStrings(ep.AppliedLessonIDs, strings.TrimSpace)
	ep.Catalysts = dedupeStrings(ep.Catalysts, strings.TrimSpace)
	ep.RiskTriggers = dedupeStrings(ep.RiskTriggers, strings.TrimSpace)
	ep.OutcomeStatus = strings.ToLower(strings.TrimSpace(ep.OutcomeStatus))

	s.mu.Lock()
	defer s.mu.Unlock()

	if strings.TrimSpace(ep.ID) == "" {
		ep.ID = generateID("ep")
	}
	if ep.Timestamp.IsZero() {
		ep.Timestamp = s.now()
	} else {
		ep.Timestamp = ep.Timestamp.UTC()
	}

	s.episodes = append(s.episodes, cloneEpisode(ep))
	if err := s.persistEpisodesLocked(); err != nil {
		s.episodes = s.episodes[:len(s.episodes)-1]
		return Episode{}, err
	}
	return cloneEpisode(ep), nil
}

// ListPendingEpisodes returns unevaluated episodes older than minAge, sorted oldest first.
func (s *MemoryStore) ListPendingEpisodes(minAge time.Duration) []Episode {
	s.mu.RLock()
	defer s.mu.RUnlock()

	now := s.now()
	var pending []Episode
	for _, ep := range s.episodes {
		if ep.EvaluatedAt != nil {
			continue
		}
		if minAge > 0 && now.Sub(ep.Timestamp) < minAge {
			continue
		}
		pending = append(pending, cloneEpisode(ep))
	}

	sort.Slice(pending, func(i, j int) bool {
		if !pending[i].Timestamp.Equal(pending[j].Timestamp) {
			return pending[i].Timestamp.Before(pending[j].Timestamp)
		}
		return pending[i].ID < pending[j].ID
	})
	return pending
}

// ListEpisodes returns episodes (filtered by ticker if non-empty), sorted newest first.
func (s *MemoryStore) ListEpisodes(ticker string) []Episode {
	s.mu.RLock()
	defer s.mu.RUnlock()

	normTicker := normalizeTicker(ticker)
	var out []Episode
	for _, ep := range s.episodes {
		if normTicker != "" && ep.Ticker != normTicker {
			continue
		}
		out = append(out, cloneEpisode(ep))
	}

	sort.Slice(out, func(i, j int) bool {
		if !out[i].Timestamp.Equal(out[j].Timestamp) {
			return out[i].Timestamp.After(out[j].Timestamp)
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// UpdateEpisodeOutcome records the evaluated price, return, and outcome status for an episode.
func (s *MemoryStore) UpdateEpisodeOutcome(episodeID string, evaluatedAt time.Time, evaluatedPrice, actualReturnPct float64, outcomeStatus string) error {
	return s.UpdateEpisodeOutcomeDetailed(episodeID, evaluatedAt, evaluatedPrice, actualReturnPct, nil, nil, outcomeStatus)
}

// UpdateEpisodeOutcomeDetailed records the evaluated price, return, benchmark price, excess return, and outcome status.
func (s *MemoryStore) UpdateEpisodeOutcomeDetailed(episodeID string, evaluatedAt time.Time, evaluatedPrice, actualReturnPct float64, evaluatedBenchPrice, excessReturnPct *float64, outcomeStatus string) error {
	id := strings.TrimSpace(episodeID)
	if id == "" {
		return errors.New("episode id is required")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	idx := -1
	for i := range s.episodes {
		if s.episodes[i].ID == id {
			idx = i
			break
		}
	}
	if idx == -1 {
		return fmt.Errorf("episode %q not found", id)
	}

	prev := cloneEpisode(s.episodes[idx])
	if evaluatedAt.IsZero() {
		evaluatedAt = s.now()
	} else {
		evaluatedAt = evaluatedAt.UTC()
	}
	epPrice := evaluatedPrice
	retPct := actualReturnPct

	s.episodes[idx].EvaluatedAt = &evaluatedAt
	s.episodes[idx].EvaluatedPrice = &epPrice
	s.episodes[idx].ActualReturnPct = &retPct
	if evaluatedBenchPrice != nil {
		bp := *evaluatedBenchPrice
		s.episodes[idx].EvaluatedBenchPrice = &bp
	}
	if excessReturnPct != nil {
		ex := *excessReturnPct
		s.episodes[idx].ExcessReturnPct = &ex
	}
	s.episodes[idx].OutcomeStatus = strings.ToLower(strings.TrimSpace(outcomeStatus))

	if err := s.persistEpisodesLocked(); err != nil {
		s.episodes[idx] = prev
		return err
	}
	return nil
}

// ListEpisodesDueForHorizon returns episodes that do not yet have a recorded checkpoint for horizon
// and are at least minAge old, sorted oldest first.
func (s *MemoryStore) ListEpisodesDueForHorizon(horizon string, minAge time.Duration) []Episode {
	normHorizon := strings.ToLower(strings.TrimSpace(horizon))
	if normHorizon == "" {
		return s.ListPendingEpisodes(minAge)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	now := s.now()
	var due []Episode
	for _, ep := range s.episodes {
		if ep.Checkpoints != nil {
			if _, ok := ep.Checkpoints[normHorizon]; ok {
				continue
			}
		}
		if minAge > 0 && now.Sub(ep.Timestamp) < minAge {
			continue
		}
		due = append(due, cloneEpisode(ep))
	}

	sort.Slice(due, func(i, j int) bool {
		if !due[i].Timestamp.Equal(due[j].Timestamp) {
			return due[i].Timestamp.Before(due[j].Timestamp)
		}
		return due[i].ID < due[j].ID
	})
	return due
}

// RecordEpisodeCheckpoint stores a multi-horizon evaluation checkpoint on an episode
// and updates the episode's latest evaluation summary fields.
func (s *MemoryStore) RecordEpisodeCheckpoint(episodeID, horizon string, cp OutcomeCheckpoint) error {
	id := strings.TrimSpace(episodeID)
	if id == "" {
		return errors.New("episode id is required")
	}
	normHorizon := strings.ToLower(strings.TrimSpace(horizon))
	if normHorizon == "" {
		return errors.New("horizon is required")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	idx := -1
	for i := range s.episodes {
		if s.episodes[i].ID == id {
			idx = i
			break
		}
	}
	if idx == -1 {
		return fmt.Errorf("episode %q not found", id)
	}

	prev := cloneEpisode(s.episodes[idx])
	if cp.EvaluatedAt.IsZero() {
		cp.EvaluatedAt = s.now()
	} else {
		cp.EvaluatedAt = cp.EvaluatedAt.UTC()
	}
	cp.OutcomeStatus = strings.ToLower(strings.TrimSpace(cp.OutcomeStatus))
	if cp.EvaluatedBenchPrice != nil {
		bp := *cp.EvaluatedBenchPrice
		cp.EvaluatedBenchPrice = &bp
	}
	if cp.ExcessReturnPct != nil {
		ex := *cp.ExcessReturnPct
		cp.ExcessReturnPct = &ex
	}

	if s.episodes[idx].Checkpoints == nil {
		s.episodes[idx].Checkpoints = make(map[string]OutcomeCheckpoint)
	}
	s.episodes[idx].Checkpoints[normHorizon] = cp

	evalAt := cp.EvaluatedAt
	evalPrice := cp.EvaluatedPrice
	retPct := cp.ActualReturnPct
	s.episodes[idx].EvaluatedAt = &evalAt
	s.episodes[idx].EvaluatedPrice = &evalPrice
	s.episodes[idx].ActualReturnPct = &retPct
	if cp.EvaluatedBenchPrice != nil {
		bp := *cp.EvaluatedBenchPrice
		s.episodes[idx].EvaluatedBenchPrice = &bp
	}
	if cp.ExcessReturnPct != nil {
		ex := *cp.ExcessReturnPct
		s.episodes[idx].ExcessReturnPct = &ex
	}
	s.episodes[idx].OutcomeStatus = cp.OutcomeStatus

	if err := s.persistEpisodesLocked(); err != nil {
		s.episodes[idx] = prev
		return err
	}
	return nil
}

// UpsertFact inserts or deduplicates a SemanticFact, automatically discovering A-MEM associative links.
func (s *MemoryStore) UpsertFact(fact SemanticFact) (SemanticFact, error) {
	content := strings.TrimSpace(fact.Content)
	if content == "" {
		return SemanticFact{}, errors.New("fact content is required")
	}

	fact.Content = content
	fact.Ticker = normalizeTicker(fact.Ticker)
	fact.Category = strings.ToLower(strings.TrimSpace(fact.Category))
	if fact.Category == "" {
		fact.Category = "general"
	}
	fact.Tags = dedupeStrings(fact.Tags, normalizeTag)
	fact.LinkedIDs = dedupeStrings(fact.LinkedIDs, strings.TrimSpace)
	fact.Confidence = clampUnitDefault(fact.Confidence, 0.7)
	fact.Importance = clampUnitDefault(fact.Importance, 0.5)

	s.mu.Lock()
	defer s.mu.Unlock()

	now := s.now()
	newTokens := tokenize(fact.Content)

	// Deduplicate against existing active (non-superseded) facts with the same ticker and category.
	for i := range s.facts {
		existing := &s.facts[i]
		if existing.SupersededBy != "" || existing.ValidUntil != nil {
			continue
		}
		if existing.Ticker != fact.Ticker || existing.Category != fact.Category {
			continue
		}
		if strings.EqualFold(existing.Content, fact.Content) || jaccardSimilarity(newTokens, tokenize(existing.Content)) >= 0.80 {
			prev := cloneFact(*existing)
			if fact.Confidence >= existing.Confidence || len(fact.Content) > len(existing.Content) {
				existing.Content = fact.Content
			}
			existing.Tags = dedupeStrings(append(existing.Tags, fact.Tags...), normalizeTag)
			existing.LinkedIDs = dedupeStrings(append(existing.LinkedIDs, fact.LinkedIDs...), strings.TrimSpace)
			if fact.Confidence > existing.Confidence {
				existing.Confidence = fact.Confidence
			}
			if fact.Importance > existing.Importance {
				existing.Importance = fact.Importance
			}
			existing.UpdatedAt = now
			existing.AccessCount++

			// Discover any new A-MEM links when tags/content are updated.
			linkedIndices := s.discoverFactLinksLocked(*existing, tokenize(existing.Content))
			var addedBacklinks []int
			for _, idx := range linkedIndices {
				if idx == i {
					continue
				}
				target := &s.facts[idx]
				existing.LinkedIDs = addUniqueString(existing.LinkedIDs, target.ID)
				if !hasString(target.LinkedIDs, existing.ID) {
					target.LinkedIDs = append(target.LinkedIDs, existing.ID)
					addedBacklinks = append(addedBacklinks, idx)
				}
			}

			if err := s.persistFactsLocked(); err != nil {
				s.facts[i] = prev
				for _, idx := range addedBacklinks {
					s.facts[idx].LinkedIDs = removeString(s.facts[idx].LinkedIDs, prev.ID)
				}
				return SemanticFact{}, err
			}
			return cloneFact(*existing), nil
		}
	}

	if strings.TrimSpace(fact.ID) == "" {
		fact.ID = generateID("fact")
	}
	if fact.CreatedAt.IsZero() {
		fact.CreatedAt = now
	} else {
		fact.CreatedAt = fact.CreatedAt.UTC()
	}
	fact.UpdatedAt = now

	// Discover A-MEM bidirectional associative links to related existing facts.
	linkedIndices := s.discoverFactLinksLocked(fact, newTokens)
	for _, idx := range linkedIndices {
		target := &s.facts[idx]
		fact.LinkedIDs = addUniqueString(fact.LinkedIDs, target.ID)
		target.LinkedIDs = addUniqueString(target.LinkedIDs, fact.ID)
	}

	s.facts = append(s.facts, cloneFact(fact))
	if err := s.persistFactsLocked(); err != nil {
		// Roll back appended fact and any new backlinks on failure.
		s.facts = s.facts[:len(s.facts)-1]
		for _, idx := range linkedIndices {
			s.facts[idx].LinkedIDs = removeString(s.facts[idx].LinkedIDs, fact.ID)
		}
		return SemanticFact{}, err
	}
	return cloneFact(fact), nil
}

// SupersedeFact marks an existing SemanticFact as bi-temporally superseded and inserts its replacement.
func (s *MemoryStore) SupersedeFact(oldID string, replacement SemanticFact) (SemanticFact, error) {
	id := strings.TrimSpace(oldID)
	if id == "" {
		return SemanticFact{}, errors.New("old fact id is required")
	}
	content := strings.TrimSpace(replacement.Content)
	if content == "" {
		return SemanticFact{}, errors.New("replacement fact content is required")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	oldIdx := -1
	for i := range s.facts {
		if s.facts[i].ID == id {
			oldIdx = i
			break
		}
	}
	if oldIdx == -1 {
		return SemanticFact{}, fmt.Errorf("fact %q not found", id)
	}

	oldPrev := cloneFact(s.facts[oldIdx])
	now := s.now()

	replacement.Content = content
	if strings.TrimSpace(replacement.Ticker) == "" {
		replacement.Ticker = oldPrev.Ticker
	} else {
		replacement.Ticker = normalizeTicker(replacement.Ticker)
	}
	if strings.TrimSpace(replacement.Category) == "" {
		replacement.Category = oldPrev.Category
	} else {
		replacement.Category = strings.ToLower(strings.TrimSpace(replacement.Category))
	}
	replacement.Tags = dedupeStrings(replacement.Tags, normalizeTag)
	if len(replacement.Tags) == 0 && len(oldPrev.Tags) > 0 {
		replacement.Tags = append([]string(nil), oldPrev.Tags...)
	}
	replacement.LinkedIDs = dedupeStrings(replacement.LinkedIDs, strings.TrimSpace)
	replacement.Confidence = clampUnitDefault(replacement.Confidence, 0.75)
	replacement.Importance = clampUnitDefault(replacement.Importance, math.Max(0.5, oldPrev.Importance))
	if strings.TrimSpace(replacement.ID) == "" {
		replacement.ID = generateID("fact")
	}
	if replacement.CreatedAt.IsZero() {
		replacement.CreatedAt = now
	} else {
		replacement.CreatedAt = replacement.CreatedAt.UTC()
	}
	replacement.UpdatedAt = now
	replacement.ValidUntil = nil
	replacement.SupersededBy = ""

	s.facts[oldIdx].ValidUntil = &now
	s.facts[oldIdx].SupersededBy = replacement.ID
	s.facts[oldIdx].UpdatedAt = now

	newTokens := tokenize(replacement.Content)
	linkedIndices := s.discoverFactLinksLocked(replacement, newTokens)
	for _, idx := range linkedIndices {
		target := &s.facts[idx]
		replacement.LinkedIDs = addUniqueString(replacement.LinkedIDs, target.ID)
		target.LinkedIDs = addUniqueString(target.LinkedIDs, replacement.ID)
	}

	s.facts = append(s.facts, cloneFact(replacement))
	if err := s.persistFactsLocked(); err != nil {
		s.facts = s.facts[:len(s.facts)-1]
		s.facts[oldIdx] = oldPrev
		for _, idx := range linkedIndices {
			s.facts[idx].LinkedIDs = removeString(s.facts[idx].LinkedIDs, replacement.ID)
		}
		return SemanticFact{}, err
	}
	return cloneFact(replacement), nil
}

// LinkFacts creates a bidirectional A-MEM associative link between two existing SemanticFacts.
func (s *MemoryStore) LinkFacts(idA, idB string) error {
	idA = strings.TrimSpace(idA)
	idB = strings.TrimSpace(idB)
	if idA == "" || idB == "" || idA == idB {
		return errors.New("two distinct non-empty fact IDs are required")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	idxA, idxB := -1, -1
	for i := range s.facts {
		if s.facts[i].ID == idA {
			idxA = i
		} else if s.facts[i].ID == idB {
			idxB = i
		}
	}
	if idxA == -1 {
		return fmt.Errorf("fact %q not found", idA)
	}
	if idxB == -1 {
		return fmt.Errorf("fact %q not found", idB)
	}

	prevA := cloneFact(s.facts[idxA])
	prevB := cloneFact(s.facts[idxB])

	now := s.now()
	s.facts[idxA].LinkedIDs = addUniqueString(s.facts[idxA].LinkedIDs, idB)
	s.facts[idxA].UpdatedAt = now
	s.facts[idxB].LinkedIDs = addUniqueString(s.facts[idxB].LinkedIDs, idA)
	s.facts[idxB].UpdatedAt = now

	if err := s.persistFactsLocked(); err != nil {
		s.facts[idxA] = prevA
		s.facts[idxB] = prevB
		return err
	}
	return nil
}

// AddLesson inserts or reinforces a ProceduralLesson and persists lessons.json atomically.
func (s *MemoryStore) AddLesson(lesson ProceduralLesson) (ProceduralLesson, error) {
	rule := strings.TrimSpace(lesson.Rule)
	if rule == "" {
		return ProceduralLesson{}, errors.New("lesson rule is required")
	}

	lesson.Rule = rule
	lesson.Rationale = strings.TrimSpace(lesson.Rationale)
	lesson.SourceEpisodeID = strings.TrimSpace(lesson.SourceEpisodeID)
	lesson.Source = strings.ToLower(strings.TrimSpace(lesson.Source))
	lesson.Scope = normalizeScope(lesson.Scope)
	lesson.Confidence = clampUnitDefault(lesson.Confidence, 0.7)
	if lesson.Source == "critique" && lesson.Confidence > 0.45 {
		lesson.Confidence = 0.45
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	newTokens := tokenize(lesson.Rule)
	for i := range s.lessons {
		existing := &s.lessons[i]
		if existing.Deprecated || existing.Scope != lesson.Scope {
			continue
		}
		if strings.EqualFold(existing.Rule, lesson.Rule) || jaccardSimilarity(newTokens, tokenize(existing.Rule)) >= 0.75 {
			prev := *existing
			baseConf := math.Max(existing.Confidence, lesson.Confidence)
			existing.Confidence = math.Min(1.0, baseConf+0.05)
			if lesson.Source == "outcome" {
				existing.Source = "outcome"
			} else if existing.Source == "" && lesson.Source != "" {
				existing.Source = lesson.Source
			}
			// Enforce Echo Gap cap: critique-only lessons stay capped at 0.45 unless outcome-verified.
			if existing.Source == "critique" && existing.Confidence > 0.45 {
				existing.Confidence = 0.45
			}
			if len(lesson.Rationale) > len(existing.Rationale) {
				existing.Rationale = lesson.Rationale
			}
			if lesson.SourceEpisodeID != "" && existing.SourceEpisodeID == "" {
				existing.SourceEpisodeID = lesson.SourceEpisodeID
			}
			if lesson.TimesApplied > 0 {
				existing.TimesApplied += lesson.TimesApplied
			}

			if err := s.persistLessonsLocked(); err != nil {
				s.lessons[i] = prev
				return ProceduralLesson{}, err
			}
			return *existing, nil
		}
	}

	if strings.TrimSpace(lesson.ID) == "" {
		lesson.ID = generateID("lesson")
	}
	if lesson.CreatedAt.IsZero() {
		lesson.CreatedAt = s.now()
	} else {
		lesson.CreatedAt = lesson.CreatedAt.UTC()
	}

	s.lessons = append(s.lessons, lesson)
	evicted := s.pruneLessonsLocked()
	if err := s.persistLessonsLocked(); err != nil {
		for _, idx := range evicted {
			s.lessons[idx].Deprecated = false
		}
		s.lessons = s.lessons[:len(s.lessons)-1]
		return ProceduralLesson{}, err
	}
	return lesson, nil
}

func (s *MemoryStore) pruneLessonsLocked() []int {
	var active []int
	for i, l := range s.lessons {
		if !l.Deprecated {
			active = append(active, i)
		}
	}
	if len(active) <= maxActiveLessons {
		return nil
	}

	now := s.now()
	scoreFor := func(l ProceduralLesson) float64 {
		u := float64(l.HelpfulCount+1) / float64(l.HelpfulCount+l.HarmfulCount+2)
		decay := temporalDecay(now.Sub(l.CreatedAt), lessonHalfLifeDay)
		return l.Confidence * u * decay
	}
	sort.Slice(active, func(i, j int) bool {
		si := scoreFor(s.lessons[active[i]])
		sj := scoreFor(s.lessons[active[j]])
		if si != sj {
			return si < sj
		}
		if !s.lessons[active[i]].CreatedAt.Equal(s.lessons[active[j]].CreatedAt) {
			return s.lessons[active[i]].CreatedAt.Before(s.lessons[active[j]].CreatedAt)
		}
		return s.lessons[active[i]].ID < s.lessons[active[j]].ID
	})

	excess := len(active) - maxActiveLessons
	evicted := make([]int, 0, excess)
	for _, idx := range active[:excess] {
		s.lessons[idx].Deprecated = true
		evicted = append(evicted, idx)
	}
	return evicted
}

// ListLessons returns lessons (filtered by scope if non-empty), sorted by confidence then recency.
func (s *MemoryStore) ListLessons(scope string) []ProceduralLesson {
	s.mu.RLock()
	defer s.mu.RUnlock()

	hasScopeFilter := strings.TrimSpace(scope) != ""
	normScope := normalizeScope(scope)

	var out []ProceduralLesson
	for _, l := range s.lessons {
		if l.Deprecated {
			continue
		}
		if hasScopeFilter && l.Scope != normScope {
			continue
		}
		out = append(out, l)
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].Confidence != out[j].Confidence {
			return out[i].Confidence > out[j].Confidence
		}
		if !out[i].CreatedAt.Equal(out[j].CreatedAt) {
			return out[i].CreatedAt.After(out[j].CreatedAt)
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// IncrementLessonApplied increments the TimesApplied counter for a lesson.
func (s *MemoryStore) IncrementLessonApplied(lessonID string) error {
	id := strings.TrimSpace(lessonID)
	if id == "" {
		return errors.New("lesson id is required")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	for i := range s.lessons {
		if s.lessons[i].ID == id {
			s.lessons[i].TimesApplied++
			if err := s.persistLessonsLocked(); err != nil {
				s.lessons[i].TimesApplied--
				return err
			}
			return nil
		}
	}
	return fmt.Errorf("lesson %q not found", id)
}

// RecordLessonOutcome updates a lesson's helpful/harmful counts, confidence, and Laplace utility deprecation.
func (s *MemoryStore) RecordLessonOutcome(lessonID string, helpful bool) error {
	id := strings.TrimSpace(lessonID)
	if id == "" {
		return errors.New("lesson id is required")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	for i := range s.lessons {
		if s.lessons[i].ID != id {
			continue
		}
		prev := s.lessons[i]
		l := &s.lessons[i]
		if helpful {
			l.HelpfulCount++
			l.Confidence = math.Min(1.0, l.Confidence+0.05)
		} else {
			l.HarmfulCount++
			l.Confidence = math.Max(0.05, l.Confidence-0.10)
		}
		total := l.HelpfulCount + l.HarmfulCount
		utility := float64(l.HelpfulCount+1) / float64(total+2)
		if (total >= 4 && utility < 0.35) || l.Confidence < 0.25 {
			l.Deprecated = true
		}
		if err := s.persistLessonsLocked(); err != nil {
			s.lessons[i] = prev
			return err
		}
		return nil
	}
	return fmt.Errorf("lesson %q not found", id)
}

var (
	negativePolarityWords = map[string]struct{}{
		"avoid": {}, "never": {}, "reduce": {}, "sell": {}, "trim": {}, "halt": {}, "skip": {}, "reject": {},
	}
	positivePolarityWords = map[string]struct{}{
		"prefer": {}, "always": {}, "increase": {}, "buy": {}, "add": {}, "accumulate": {}, "prioritize": {}, "require": {},
	}
)

func lessonPriorityScore(l ProceduralLesson) float64 {
	u := float64(l.HelpfulCount+1) / float64(l.HelpfulCount+l.HarmfulCount+2)
	srcBonus := 0.0
	switch l.Source {
	case "outcome":
		srcBonus = 0.2
	case "manual":
		srcBonus = 0.1
	}
	return l.Confidence*u + srcBonus
}

func lessonPolarityAndTopics(rule string) (neg bool, pos bool, topics map[string]struct{}) {
	raw := tokenize(rule)
	topics = make(map[string]struct{}, len(raw))
	for tok := range raw {
		if _, ok := negativePolarityWords[tok]; ok {
			neg = true
			continue
		}
		if _, ok := positivePolarityWords[tok]; ok {
			pos = true
			continue
		}
		topics[tok] = struct{}{}
	}
	return neg, pos, topics
}

// ConsolidateLessons performs sleep-time lesson maintenance: merges overlapping active rules
// (Jaccard >= 0.60 in the same scope) and deprecates lower-utility opposing polarity rules.
func (s *MemoryStore) ConsolidateLessons() (merged, deprecated int, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.lessons) < 2 {
		return 0, 0, nil
	}

	prev := make([]ProceduralLesson, len(s.lessons))
	copy(prev, s.lessons)

	// Pass 1: Merge moderately overlapping rules (Jaccard >= 0.60) in the same scope,
	// skipping opposing polarity pairs so Pass 2 handles them as contradictions.
	for i := 0; i < len(s.lessons); i++ {
		if s.lessons[i].Deprecated {
			continue
		}
		tokI := tokenize(s.lessons[i].Rule)
		negI, posI, _ := lessonPolarityAndTopics(s.lessons[i].Rule)
		for j := i + 1; j < len(s.lessons); j++ {
			if s.lessons[j].Deprecated || s.lessons[i].Scope != s.lessons[j].Scope {
				continue
			}
			negJ, posJ, _ := lessonPolarityAndTopics(s.lessons[j].Rule)
			if negI != posI && negJ != posJ && negI != negJ {
				continue
			}
			if jaccardSimilarity(tokI, tokenize(s.lessons[j].Rule)) < 0.60 {
				continue
			}

			keepIdx, dropIdx := i, j
			if lessonPriorityScore(s.lessons[j]) > lessonPriorityScore(s.lessons[i]) {
				keepIdx, dropIdx = j, i
			}

			keeper := &s.lessons[keepIdx]
			dropped := &s.lessons[dropIdx]
			if len(dropped.Rationale) > len(keeper.Rationale) {
				keeper.Rationale = dropped.Rationale
			}
			keeper.HelpfulCount += dropped.HelpfulCount
			keeper.HarmfulCount += dropped.HarmfulCount
			keeper.TimesApplied += dropped.TimesApplied
			if dropped.Source == "outcome" {
				keeper.Source = "outcome"
			}
			keeper.Confidence = math.Min(1.0, math.Max(keeper.Confidence, dropped.Confidence)+0.05)
			if keeper.Source == "critique" && keeper.Confidence > 0.45 {
				keeper.Confidence = 0.45
			}
			dropped.Deprecated = true
			merged++

			if keepIdx == j {
				// i was deprecated; stop comparing i against remaining lessons.
				break
			}
		}
	}

	// Pass 2: Detect opposing polarity rules in the same scope with topic overlap >= 0.40.
	for i := 0; i < len(s.lessons); i++ {
		if s.lessons[i].Deprecated {
			continue
		}
		negI, posI, topI := lessonPolarityAndTopics(s.lessons[i].Rule)
		if negI == posI {
			continue
		}
		for j := i + 1; j < len(s.lessons); j++ {
			if s.lessons[j].Deprecated || s.lessons[i].Scope != s.lessons[j].Scope {
				continue
			}
			negJ, posJ, topJ := lessonPolarityAndTopics(s.lessons[j].Rule)
			if negJ == posJ || negI == negJ {
				continue
			}
			if jaccardSimilarity(topI, topJ) < 0.40 {
				continue
			}

			if lessonPriorityScore(s.lessons[j]) > lessonPriorityScore(s.lessons[i]) {
				s.lessons[i].Deprecated = true
				deprecated++
				break
			}
			s.lessons[j].Deprecated = true
			deprecated++
		}
	}

	if merged > 0 || deprecated > 0 {
		if err := s.persistLessonsLocked(); err != nil {
			s.lessons = prev
			return 0, 0, err
		}
	}
	return merged, deprecated, nil
}

// Recall performs hybrid multi-tier retrieval combining lexical overlap, ticker/peer/tag match,
// importance/confidence, temporal decay, and A-MEM 1-hop associative linking.
func (s *MemoryStore) Recall(q RecallQuery) RecallResult {
	s.mu.Lock()
	defer s.mu.Unlock()

	topK := q.TopK
	if topK <= 0 {
		topK = defaultRecallTopK
	}
	normTicker := normalizeTicker(q.Ticker)
	relatedSet := make(map[string]struct{}, len(q.RelatedTickers))
	for _, rt := range q.RelatedTickers {
		if nt := normalizeTicker(rt); nt != "" && nt != normTicker {
			relatedSet[nt] = struct{}{}
		}
	}
	qTokens := tokenize(q.Query)
	qTags := dedupeStrings(q.Tags, normalizeTag)
	now := s.now()

	res := RecallResult{}

	// 1. Score Episodic Memory.
	for _, ep := range s.episodes {
		epText := strings.Join([]string{
			ep.Ticker, ep.Rating, ep.Sector, ep.ThesisSummary,
			strings.Join(ep.Tags, " "),
			strings.Join(ep.RelatedTickers, " "),
			strings.Join(ep.Catalysts, " "),
			strings.Join(ep.RiskTriggers, " "),
		}, " ")
		lex := lexicalScore(qTokens, tokenize(epText))
		tMatch := tagMatchScore(qTags, append(append([]string(nil), ep.Tags...), ep.Sector))
		_, isPeer := relatedSet[ep.Ticker]
		if !isPeer && normTicker != "" {
			for _, rt := range ep.RelatedTickers {
				if rt == normTicker {
					isPeer = true
					break
				}
			}
		}

		if normTicker != "" && ep.Ticker != normTicker && !isPeer && lex == 0 && tMatch == 0 {
			continue
		}

		tickerScore := 0.0
		if normTicker != "" {
			if ep.Ticker == normTicker {
				tickerScore = 0.45
			} else if isPeer {
				tickerScore = 0.28
			}
		} else if isPeer {
			tickerScore = 0.28
		}
		recency := temporalDecay(now.Sub(ep.Timestamp), episodeHalfLifeDay)
		convWeight := episodeConvictionWeight(ep.Conviction)
		missBoost := 0.0
		if ep.OutcomeStatus == "miss" {
			missBoost = 0.10
		}
		score := tickerScore + 0.12*tMatch + 0.25*lex + 0.13*recency + 0.10*convWeight + missBoost
		if len(qTokens) == 0 {
			score = math.Min(1.0, (score-0.25*lex)/0.75)
		}
		if normTicker == "" && len(qTokens) == 0 && len(qTags) == 0 && len(relatedSet) == 0 {
			score = math.Min(1.0, 0.40*recency+0.35*convWeight+missBoost)
		}
		score = math.Min(1.0, score)
		res.Episodes = append(res.Episodes, ScoredEpisode{
			Episode: cloneEpisode(ep),
			Score:   score,
		})
	}
	sort.Slice(res.Episodes, func(i, j int) bool {
		if res.Episodes[i].Score != res.Episodes[j].Score {
			return res.Episodes[i].Score > res.Episodes[j].Score
		}
		if !res.Episodes[i].Episode.Timestamp.Equal(res.Episodes[j].Episode.Timestamp) {
			return res.Episodes[i].Episode.Timestamp.After(res.Episodes[j].Episode.Timestamp)
		}
		return res.Episodes[i].Episode.ID < res.Episodes[j].Episode.ID
	})
	if len(res.Episodes) > topK {
		res.Episodes = res.Episodes[:topK]
	}

	// 2. Score Semantic Memory (+ 1-hop A-MEM associative boost).
	factScores := make(map[string]float64, len(s.facts))
	factIdxByID := make(map[string]int, len(s.facts))
	for i, f := range s.facts {
		factIdxByID[f.ID] = i
		if f.SupersededBy != "" || f.ValidUntil != nil {
			continue
		}
		fText := strings.Join([]string{f.Ticker, f.Category, f.Content, strings.Join(f.Tags, " ")}, " ")
		lex := lexicalScore(qTokens, tokenize(fText))
		tMatch := tagMatchScore(qTags, f.Tags)
		_, isPeer := relatedSet[f.Ticker]

		if normTicker != "" && f.Ticker != normTicker && !isPeer && f.Ticker != "" && f.Ticker != "MACRO" && lex == 0 && tMatch == 0 {
			continue
		}

		tickerScore := 0.0
		if normTicker != "" {
			if f.Ticker == normTicker {
				tickerScore = 0.35
			} else if isPeer {
				tickerScore = 0.28
			} else if f.Ticker == "" || f.Ticker == "MACRO" {
				tickerScore = 0.15
			}
		} else if isPeer {
			tickerScore = 0.28
		}
		impConf := f.Importance * f.Confidence
		accessNorm := math.Min(1.0, math.Log1p(float64(f.AccessCount))/math.Log1p(20))
		impAccess := 0.7*impConf + 0.3*accessNorm
		recency := temporalDecay(now.Sub(f.UpdatedAt), factHalfLifeDays(f.Category))
		score := tickerScore + 0.20*tMatch + 0.25*lex + 0.10*impAccess + 0.10*recency
		if len(qTokens) == 0 {
			score = math.Min(1.0, score/0.75)
		}
		factScores[f.ID] = score
	}

	// Apply 1-hop associative boost from top-scoring facts (max single-seed boost per neighbor, capped at 1.0).
	if len(factScores) > 0 {
		type idScore struct {
			id    string
			score float64
		}
		seeds := make([]idScore, 0, len(factScores))
		for id, sc := range factScores {
			seeds = append(seeds, idScore{id: id, score: sc})
		}
		sort.Slice(seeds, func(i, j int) bool {
			if seeds[i].score != seeds[j].score {
				return seeds[i].score > seeds[j].score
			}
			return seeds[i].id < seeds[j].id
		})
		limit := min(3, len(seeds))
		boostByID := make(map[string]float64)
		for _, seed := range seeds[:limit] {
			if idx, ok := factIdxByID[seed.id]; ok {
				f := s.facts[idx]
				boost := 0.25 * seed.score
				for _, linkedID := range f.LinkedIDs {
					if lIdx, exists := factIdxByID[linkedID]; exists {
						lf := s.facts[lIdx]
						if lf.SupersededBy != "" || lf.ValidUntil != nil {
							continue
						}
						if boost > boostByID[linkedID] {
							boostByID[linkedID] = boost
						}
					}
				}
			}
		}
		for linkedID, boost := range boostByID {
			linkedFact := s.facts[factIdxByID[linkedID]]
			if prev, ok := factScores[linkedID]; ok {
				factScores[linkedID] = math.Min(1.0, prev+boost)
			} else {
				// Surface linked neighbor even if it had no direct ticker/query match.
				recency := temporalDecay(now.Sub(linkedFact.UpdatedAt), factHalfLifeDays(linkedFact.Category))
				factScores[linkedID] = math.Min(1.0, boost+0.05*linkedFact.Importance+0.05*recency)
			}
		}
	}

	for id, score := range factScores {
		res.Facts = append(res.Facts, ScoredFact{
			Fact:  cloneFact(s.facts[factIdxByID[id]]),
			Score: score,
		})
	}
	sort.Slice(res.Facts, func(i, j int) bool {
		if res.Facts[i].Score != res.Facts[j].Score {
			return res.Facts[i].Score > res.Facts[j].Score
		}
		if !res.Facts[i].Fact.UpdatedAt.Equal(res.Facts[j].Fact.UpdatedAt) {
			return res.Facts[i].Fact.UpdatedAt.After(res.Facts[j].Fact.UpdatedAt)
		}
		return res.Facts[i].Fact.ID < res.Facts[j].Fact.ID
	})
	if len(res.Facts) > topK {
		res.Facts = res.Facts[:topK]
	}
	if len(res.Facts) > 0 {
		for i := range res.Facts {
			if idx, ok := factIdxByID[res.Facts[i].Fact.ID]; ok {
				s.facts[idx].AccessCount++
				res.Facts[i].Fact.AccessCount = s.facts[idx].AccessCount
			}
		}
		_ = s.persistFactsLocked()
	}

	// 3. Score Procedural Memory.
	for _, l := range s.lessons {
		if l.Deprecated {
			continue
		}
		lText := strings.Join([]string{l.Scope, l.Rule, l.Rationale}, " ")
		lex := lexicalScore(qTokens, tokenize(lText))
		_, isPeer := relatedSet[l.Scope]
		tagScopeMatch := false
		for _, qt := range qTags {
			if strings.Contains(strings.ToLower(l.Scope), qt) {
				tagScopeMatch = true
				break
			}
		}

		if normTicker != "" && l.Scope != normTicker && l.Scope != "global" && !isPeer && !tagScopeMatch && lex == 0 {
			continue
		}

		scopeScore := 0.0
		if normTicker != "" && l.Scope == normTicker {
			scopeScore = 0.40
		} else if isPeer || tagScopeMatch {
			scopeScore = 0.28
		} else if l.Scope == "global" {
			scopeScore = 0.25
		}

		usage := math.Min(1.0, float64(l.TimesApplied)/5.0)
		utility := float64(l.HelpfulCount+1) / float64(l.HelpfulCount+l.HarmfulCount+2)
		confUsage := 0.5*l.Confidence + 0.3*utility + 0.2*usage
		recency := temporalDecay(now.Sub(l.CreatedAt), lessonHalfLifeDay)
		score := scopeScore + 0.25*lex + 0.25*confUsage + 0.10*recency
		if len(qTokens) == 0 {
			score = math.Min(1.0, score/0.75)
		}

		res.Lessons = append(res.Lessons, ScoredLesson{
			Lesson: l,
			Score:  score,
		})
	}
	sort.Slice(res.Lessons, func(i, j int) bool {
		if res.Lessons[i].Score != res.Lessons[j].Score {
			return res.Lessons[i].Score > res.Lessons[j].Score
		}
		if !res.Lessons[i].Lesson.CreatedAt.Equal(res.Lessons[j].Lesson.CreatedAt) {
			return res.Lessons[i].Lesson.CreatedAt.After(res.Lessons[j].Lesson.CreatedAt)
		}
		return res.Lessons[i].Lesson.ID < res.Lessons[j].Lesson.ID
	})
	if len(res.Lessons) > topK {
		res.Lessons = res.Lessons[:topK]
	}

	return res
}

// FormatContextForPrompt builds a compact Markdown memory block for prompt injection.
func (s *MemoryStore) FormatContextForPrompt(ticker string) string {
	ctx, _ := s.FormatContextForPromptWithIDs(ticker, "", nil, nil)
	return ctx
}

// FormatContextForPromptWithQuery builds a compact Markdown memory block using query, peer tickers, and tags,
// and includes a 1-line index of previously analyzed tickers so cross-company memory is discoverable.
func (s *MemoryStore) FormatContextForPromptWithQuery(ticker, query string, relatedTickers, tags []string) string {
	ctx, _ := s.FormatContextForPromptWithIDs(ticker, query, relatedTickers, tags)
	return ctx
}

// FormatContextForPromptWithIDs builds a compact Markdown memory block and returns the IDs of included procedural lessons.
func (s *MemoryStore) FormatContextForPromptWithIDs(ticker, query string, relatedTickers, tags []string) (string, []string) {
	normTicker := normalizeTicker(ticker)
	res := s.Recall(RecallQuery{
		Ticker:         normTicker,
		Query:          query,
		RelatedTickers: relatedTickers,
		Tags:           tags,
		TopK:           defaultRecallTopK,
	})

	analyzedIndex := s.formatAnalyzedTickersIndex(normTicker, 10)
	if len(res.Episodes) == 0 && len(res.Facts) == 0 && len(res.Lessons) == 0 && analyzedIndex == "" {
		return "", nil
	}

	var b strings.Builder
	if normTicker != "" {
		fmt.Fprintf(&b, "### Agent Memory Context for %s\n", normTicker)
	} else {
		b.WriteString("### Agent Memory Context\n")
	}
	if analyzedIndex != "" {
		fmt.Fprintf(&b, "**Previously Analyzed Tickers:** %s\n", analyzedIndex)
	}

	if len(res.Episodes) > 0 {
		b.WriteString("**Past Analyses (Episodic):**\n")
		for _, se := range res.Episodes {
			ep := se.Episode
			outcome := "pending"
			if ep.OutcomeStatus != "" && ep.ActualReturnPct != nil {
				if ep.ExcessReturnPct != nil {
					outcome = fmt.Sprintf("%s (%+.2f%%, alpha %+.2f%%)", ep.OutcomeStatus, *ep.ActualReturnPct, *ep.ExcessReturnPct)
				} else {
					outcome = fmt.Sprintf("%s (%+.2f%%)", ep.OutcomeStatus, *ep.ActualReturnPct)
				}
			} else if ep.OutcomeStatus != "" {
				outcome = ep.OutcomeStatus
			}
			fmt.Fprintf(&b, "- [%s] %s %s (%s conviction) @ $%.2f | Outcome: %s | Thesis: %s\n",
				ep.Timestamp.Format("2006-01-02"),
				ep.Ticker,
				ep.Rating,
				nonEmptyOr(ep.Conviction, "unspecified"),
				ep.PriceAtAnalysis,
				outcome,
				truncateText(ep.ThesisSummary, 180),
			)
		}
	}

	if len(res.Facts) > 0 {
		b.WriteString("**Key Durable Facts (Semantic):**\n")
		for _, sf := range res.Facts {
			f := sf.Fact
			scope := f.Ticker
			if scope == "" {
				scope = "GENERAL"
			}
			fmt.Fprintf(&b, "- [%s | %s | imp:%.2f] %s\n",
				scope,
				f.Category,
				f.Importance,
				truncateText(f.Content, 200),
			)
		}
	}

	var appliedLessonIDs []string
	if len(res.Lessons) > 0 {
		b.WriteString("**Analytical Lessons (Procedural):**\n")
		for _, sl := range res.Lessons {
			l := sl.Lesson
			appliedLessonIDs = append(appliedLessonIDs, l.ID)
			if l.Rationale != "" {
				fmt.Fprintf(&b, "- [%s | conf:%.2f] %s (Rationale: %s)\n",
					l.Scope, l.Confidence, truncateText(l.Rule, 160), truncateText(l.Rationale, 120))
			} else {
				fmt.Fprintf(&b, "- [%s | conf:%.2f] %s\n",
					l.Scope, l.Confidence, truncateText(l.Rule, 180))
			}
		}
	}

	return strings.TrimSpace(b.String()), appliedLessonIDs
}

// Stats returns summary counts for all memory tiers.
func (s *MemoryStore) Stats() MemoryStats {
	s.mu.RLock()
	defer s.mu.RUnlock()

	stats := MemoryStats{
		TotalEpisodes: len(s.episodes),
	}
	for _, f := range s.facts {
		if f.SupersededBy != "" || f.ValidUntil != nil {
			stats.SupersededFacts++
		} else {
			stats.TotalFacts++
		}
	}
	for _, l := range s.lessons {
		if l.Deprecated {
			stats.DeprecatedLessons++
		} else {
			stats.TotalLessons++
		}
	}
	for _, ep := range s.episodes {
		if ep.EvaluatedAt == nil {
			stats.PendingEpisodes++
		} else {
			stats.EvaluatedEpisodes++
		}
	}
	return stats
}

func (s *MemoryStore) formatAnalyzedTickersIndex(excludeTicker string, maxTickers int) string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if len(s.episodes) == 0 {
		return ""
	}

	eps := make([]Episode, len(s.episodes))
	copy(eps, s.episodes)
	sort.Slice(eps, func(i, j int) bool {
		return eps[i].Timestamp.After(eps[j].Timestamp)
	})

	seen := make(map[string]struct{})
	var items []string
	for _, ep := range eps {
		if ep.Ticker == "" || ep.Ticker == excludeTicker {
			continue
		}
		if _, ok := seen[ep.Ticker]; ok {
			continue
		}
		seen[ep.Ticker] = struct{}{}

		var meta []string
		if ep.Rating != "" {
			meta = append(meta, ep.Rating)
		}
		if ep.Sector != "" {
			meta = append(meta, ep.Sector)
		} else if len(ep.Tags) > 0 {
			meta = append(meta, ep.Tags[0])
		}
		if len(meta) > 0 {
			items = append(items, fmt.Sprintf("%s (%s)", ep.Ticker, strings.Join(meta, ", ")))
		} else {
			items = append(items, ep.Ticker)
		}
		if len(items) >= maxTickers {
			break
		}
	}
	return strings.Join(items, "; ")
}

var genericFactTags = map[string]struct{}{
	"moat": {}, "risk": {}, "valuation": {}, "catalyst": {}, "macro": {}, "general": {},
}

func (s *MemoryStore) discoverFactLinksLocked(fact SemanticFact, newTokens map[string]struct{}) []int {
	type cand struct {
		idx   int
		score float64
	}
	var candidates []cand
	factTickerLower := strings.ToLower(fact.Ticker)
	factTagSet := toSet(fact.Tags)

	for i, existing := range s.facts {
		if existing.SupersededBy != "" || existing.ValidUntil != nil {
			continue
		}
		score := 0.0
		sameTicker := fact.Ticker != "" && existing.Ticker == fact.Ticker
		if sameTicker {
			score += 0.35
		}

		existingTickerLower := strings.ToLower(existing.Ticker)
		sharedDomainTags := 0
		if len(factTagSet) > 0 && len(existing.Tags) > 0 {
			for _, t := range existing.Tags {
				if _, isGeneric := genericFactTags[t]; isGeneric {
					continue
				}
				if t == factTickerLower || t == existingTickerLower {
					continue
				}
				if _, ok := factTagSet[t]; ok {
					sharedDomainTags++
				}
			}
			if sharedDomainTags > 0 {
				score += 0.25 * (float64(sharedDomainTags) / float64(len(factTagSet)))
			}
		}

		sim := jaccardSimilarity(newTokens, tokenize(existing.Content))
		score += 0.40 * sim

		if sameTicker || sharedDomainTags >= 1 || sim >= 0.15 || score >= 0.25 {
			candidates = append(candidates, cand{idx: i, score: score})
		}
	}

	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].score > candidates[j].score
	})
	if len(candidates) > maxAutoFactLinks {
		candidates = candidates[:maxAutoFactLinks]
	}

	indices := make([]int, len(candidates))
	for i, c := range candidates {
		indices[i] = c.idx
	}
	return indices
}

func (s *MemoryStore) persistEpisodesLocked() error {
	return atomicWriteJSON(filepath.Join(s.dir, episodesFileName), s.episodes)
}

func (s *MemoryStore) persistFactsLocked() error {
	return atomicWriteJSON(filepath.Join(s.dir, factsFileName), s.facts)
}

func (s *MemoryStore) persistLessonsLocked() error {
	return atomicWriteJSON(filepath.Join(s.dir, lessonsFileName), s.lessons)
}

func loadJSONFile(path string, target any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	if len(strings.TrimSpace(string(data))) == 0 {
		return nil
	}
	return json.Unmarshal(data, target)
}

func atomicWriteJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal json: %w", err)
	}
	data = append(data, '\n')

	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".tmp-*.json")
	if err != nil {
		return fmt.Errorf("create temp file: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write temp file: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("sync temp file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close temp file: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("rename temp file: %w", err)
	}
	cleanup = false
	return nil
}

func generateID(prefix string) string {
	var b [6]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("%s_%d", prefix, time.Now().UTC().UnixNano())
	}
	return fmt.Sprintf("%s_%s", prefix, hex.EncodeToString(b[:]))
}

func normalizeScope(scope string) string {
	trimmed := strings.TrimSpace(scope)
	if trimmed == "" || strings.EqualFold(trimmed, "global") {
		return "global"
	}
	if strings.Contains(trimmed, ":") {
		return strings.ToLower(trimmed)
	}
	return normalizeTicker(trimmed)
}

func normalizeTag(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}

func clampUnitDefault(v, def float64) float64 {
	if v <= 0 {
		return def
	}
	if v > 1 {
		return 1
	}
	return v
}

func tokenize(text string) map[string]struct{} {
	tokens := make(map[string]struct{})
	var cur strings.Builder
	flush := func() {
		if cur.Len() == 0 {
			return
		}
		w := cur.String()
		cur.Reset()
		if len(w) <= 1 {
			return
		}
		if _, isStop := stopWords[w]; isStop {
			return
		}
		tokens[w] = struct{}{}
	}

	for _, r := range strings.ToLower(text) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return tokens
}

func lexicalScore(queryTokens, docTokens map[string]struct{}) float64 {
	if len(queryTokens) == 0 || len(docTokens) == 0 {
		return 0
	}
	inter := 0
	for t := range queryTokens {
		if _, ok := docTokens[t]; ok {
			inter++
		}
	}
	if inter == 0 {
		return 0
	}
	coverage := float64(inter) / float64(len(queryTokens))
	union := len(queryTokens) + len(docTokens) - inter
	jaccard := float64(inter) / float64(union)
	return 0.7*coverage + 0.3*jaccard
}

func jaccardSimilarity(a, b map[string]struct{}) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	inter := 0
	for t := range a {
		if _, ok := b[t]; ok {
			inter++
		}
	}
	if inter == 0 {
		return 0
	}
	union := len(a) + len(b) - inter
	return float64(inter) / float64(union)
}

func tagMatchScore(queryTags, docTags []string) float64 {
	if len(queryTags) == 0 || len(docTags) == 0 {
		return 0
	}
	docSet := toSet(docTags)
	matches := 0
	for _, t := range queryTags {
		if _, ok := docSet[t]; ok {
			matches++
		}
	}
	return float64(matches) / float64(len(queryTags))
}

func temporalDecay(age time.Duration, halfLifeDays float64) float64 {
	if age <= 0 || halfLifeDays <= 0 {
		return 1.0
	}
	ageDays := age.Hours() / 24.0
	return math.Exp(-math.Ln2 * ageDays / halfLifeDays)
}

func dedupeStrings(items []string, norm func(string) string) []string {
	if len(items) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(items))
	var out []string
	for _, item := range items {
		v := norm(item)
		if v == "" {
			continue
		}
		if _, ok := seen[v]; ok {
			continue
		}
		seen[v] = struct{}{}
		out = append(out, v)
	}
	return out
}

func hasString(items []string, val string) bool {
	for _, existing := range items {
		if existing == val {
			return true
		}
	}
	return false
}

func addUniqueString(items []string, val string) []string {
	for _, existing := range items {
		if existing == val {
			return items
		}
	}
	return append(items, val)
}

func removeString(items []string, val string) []string {
	var out []string
	for _, existing := range items {
		if existing != val {
			out = append(out, existing)
		}
	}
	return out
}

func toSet(items []string) map[string]struct{} {
	set := make(map[string]struct{}, len(items))
	for _, item := range items {
		set[item] = struct{}{}
	}
	return set
}

func episodeConvictionWeight(conviction string) float64 {
	switch strings.ToLower(strings.TrimSpace(conviction)) {
	case "high":
		return 0.90
	case "medium-high":
		return 0.78
	case "medium":
		return 0.65
	case "low":
		return 0.40
	default:
		return 0.60
	}
}

func cloneEpisode(ep Episode) Episode {
	cp := ep
	if ep.Tags != nil {
		cp.Tags = append([]string(nil), ep.Tags...)
	}
	if ep.RelatedTickers != nil {
		cp.RelatedTickers = append([]string(nil), ep.RelatedTickers...)
	}
	if ep.Catalysts != nil {
		cp.Catalysts = append([]string(nil), ep.Catalysts...)
	}
	if ep.RiskTriggers != nil {
		cp.RiskTriggers = append([]string(nil), ep.RiskTriggers...)
	}
	if ep.AppliedLessonIDs != nil {
		cp.AppliedLessonIDs = append([]string(nil), ep.AppliedLessonIDs...)
	}
	if ep.EvaluatedBenchPrice != nil {
		bp := *ep.EvaluatedBenchPrice
		cp.EvaluatedBenchPrice = &bp
	}
	if ep.ExcessReturnPct != nil {
		ex := *ep.ExcessReturnPct
		cp.ExcessReturnPct = &ex
	}
	if ep.EvaluatedAt != nil {
		t := *ep.EvaluatedAt
		cp.EvaluatedAt = &t
	}
	if ep.EvaluatedPrice != nil {
		p := *ep.EvaluatedPrice
		cp.EvaluatedPrice = &p
	}
	if ep.ActualReturnPct != nil {
		r := *ep.ActualReturnPct
		cp.ActualReturnPct = &r
	}
	if ep.Checkpoints != nil {
		cp.Checkpoints = make(map[string]OutcomeCheckpoint, len(ep.Checkpoints))
		for k, v := range ep.Checkpoints {
			if v.EvaluatedBenchPrice != nil {
				bp := *v.EvaluatedBenchPrice
				v.EvaluatedBenchPrice = &bp
			}
			if v.ExcessReturnPct != nil {
				ex := *v.ExcessReturnPct
				v.ExcessReturnPct = &ex
			}
			cp.Checkpoints[k] = v
		}
	}
	return cp
}

func cloneFact(f SemanticFact) SemanticFact {
	cp := f
	if f.Tags != nil {
		cp.Tags = append([]string(nil), f.Tags...)
	}
	if f.LinkedIDs != nil {
		cp.LinkedIDs = append([]string(nil), f.LinkedIDs...)
	}
	if f.ValidUntil != nil {
		t := *f.ValidUntil
		cp.ValidUntil = &t
	}
	return cp
}

func truncateText(s string, maxLen int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= maxLen {
		return s
	}
	if maxLen <= 3 {
		return s[:maxLen]
	}
	return s[:maxLen-3] + "..."
}

func nonEmptyOr(s, fallback string) string {
	if strings.TrimSpace(s) == "" {
		return fallback
	}
	return s
}
