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

// Episode records a single historical stock analysis and its optional outcome evaluation.
type Episode struct {
	ID                  string     `json:"id"`
	Ticker              string     `json:"ticker"`
	Timestamp           time.Time  `json:"timestamp"`
	Rating              string     `json:"rating"`     // BUY, HOLD, SELL
	Conviction          string     `json:"conviction"` // High, Medium, Low
	PriceAtAnalysis     float64    `json:"price_at_analysis"`
	ThesisSummary       string     `json:"thesis_summary"`
	Sector              string     `json:"sector,omitempty"`
	Tags                []string   `json:"tags,omitempty"`
	RelatedTickers      []string   `json:"related_tickers,omitempty"`
	Catalysts           []string   `json:"catalysts,omitempty"`
	RiskTriggers        []string   `json:"risk_triggers,omitempty"`
	BenchmarkTicker     string     `json:"benchmark_ticker,omitempty"`
	BenchmarkPriceAt    float64    `json:"benchmark_price_at,omitempty"`
	EvaluatedBenchPrice *float64   `json:"evaluated_bench_price,omitempty"`
	ExcessReturnPct     *float64   `json:"excess_return_pct,omitempty"`
	AnnualizedVolAt     float64    `json:"annualized_vol_at,omitempty"`
	AppliedLessonIDs    []string   `json:"applied_lesson_ids,omitempty"`
	EvaluatedAt         *time.Time `json:"evaluated_at,omitempty"`
	EvaluatedPrice      *float64   `json:"evaluated_price,omitempty"`
	ActualReturnPct     *float64   `json:"actual_return_pct,omitempty"`
	OutcomeStatus       string     `json:"outcome_status,omitempty"` // hit, miss, neutral
}

// SemanticFact stores durable company, moat, risk, valuation, catalyst, or macro knowledge
// with A-MEM style bidirectional associative links.
type SemanticFact struct {
	ID          string    `json:"id"`
	Ticker      string    `json:"ticker"`
	Category    string    `json:"category"` // moat, risk, valuation, catalyst, macro
	Content     string    `json:"content"`
	Tags        []string  `json:"tags,omitempty"`
	LinkedIDs   []string  `json:"linked_ids,omitempty"`
	Confidence  float64   `json:"confidence"`
	Importance  float64   `json:"importance"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
	AccessCount int       `json:"access_count"`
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
	TotalLessons      int `json:"total_lessons"`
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

	// Deduplicate against existing facts with the same ticker and category.
	for i := range s.facts {
		existing := &s.facts[i]
		if existing.Ticker != fact.Ticker || existing.Category != fact.Category {
			continue
		}
		if strings.EqualFold(existing.Content, fact.Content) || jaccardSimilarity(newTokens, tokenize(existing.Content)) >= 0.80 {
			prev := cloneFact(*existing)
			if len(fact.Content) > len(existing.Content) {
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

			if err := s.persistFactsLocked(); err != nil {
				s.facts[i] = prev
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
