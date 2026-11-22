package main

import (
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestMemoryPersistenceAcrossReloads(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 11, 1, 12, 0, 0, 0, time.UTC)

	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}
	store.nowFunc = func() time.Time { return now }

	ep, err := store.RecordEpisode(Episode{
		Ticker:          " aapl ",
		Rating:          "buy",
		Conviction:      "High",
		PriceAtAnalysis: 215.50,
		ThesisSummary:   "Services margin expansion and Apple Intelligence upgrade cycle.",
		Catalysts:       []string{"Q4 earnings", "Services ARPU"},
		RiskTriggers:    []string{"China iPhone share loss"},
	})
	if err != nil {
		t.Fatalf("RecordEpisode failed: %v", err)
	}
	if ep.ID == "" || ep.Ticker != "AAPL" || ep.Rating != "BUY" {
		t.Fatalf("unexpected normalized episode: %+v", ep)
	}

	fact, err := store.UpsertFact(SemanticFact{
		Ticker:     "aapl",
		Category:   "moat",
		Content:    "High ecosystem switching costs across iOS, Mac, and iCloud.",
		Tags:       []string{"Ecosystem", "Services"},
		Confidence: 0.9,
		Importance: 0.85,
	})
	if err != nil {
		t.Fatalf("UpsertFact failed: %v", err)
	}

	lesson, err := store.AddLesson(ProceduralLesson{
		Scope:           "global",
		Rule:            "Verify gross margin trajectory before upgrading valuation multiple.",
		Rationale:       "Multiple expansion without margin support reversed in prior cycles.",
		SourceEpisodeID: ep.ID,
		Confidence:      0.8,
	})
	if err != nil {
		t.Fatalf("AddLesson failed: %v", err)
	}

	// Reload from disk into a fresh MemoryStore instance.
	reloaded, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("reload NewMemoryStore failed: %v", err)
	}

	stats := reloaded.Stats()
	if stats.TotalEpisodes != 1 || stats.PendingEpisodes != 1 || stats.TotalFacts != 1 || stats.TotalLessons != 1 {
		t.Fatalf("unexpected stats after reload: %+v", stats)
	}

	eps := reloaded.ListEpisodes("AAPL")
	if len(eps) != 1 || eps[0].ID != ep.ID {
		t.Fatalf("expected 1 reloaded episode, got %+v", eps)
	}

	recall := reloaded.Recall(RecallQuery{Ticker: "AAPL", Query: "ecosystem switching costs"})
	if len(recall.Facts) != 1 || recall.Facts[0].Fact.ID != fact.ID {
		t.Fatalf("expected fact %s after reload, got %+v", fact.ID, recall.Facts)
	}
	if len(recall.Lessons) != 1 || recall.Lessons[0].Lesson.ID != lesson.ID {
		t.Fatalf("expected lesson %s after reload, got %+v", lesson.ID, recall.Lessons)
	}
}

func TestMemoryEpisodeOutcomeUpdatesAndPending(t *testing.T) {
	dir := t.TempDir()
	baseNow := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)

	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}
	store.nowFunc = func() time.Time { return baseNow }

	oldEp, err := store.RecordEpisode(Episode{
		Ticker:          "MSFT",
		Timestamp:       baseNow.Add(-45 * 24 * time.Hour),
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 400.00,
		ThesisSummary:   "Azure AI acceleration.",
	})
	if err != nil {
		t.Fatalf("RecordEpisode old failed: %v", err)
	}

	_, err = store.RecordEpisode(Episode{
		Ticker:          "NVDA",
		Timestamp:       baseNow.Add(-2 * 24 * time.Hour),
		Rating:          "HOLD",
		Conviction:      "Medium",
		PriceAtAnalysis: 140.00,
		ThesisSummary:   "Data center demand priced in near term.",
	})
	if err != nil {
		t.Fatalf("RecordEpisode recent failed: %v", err)
	}

	pending30d := store.ListPendingEpisodes(30 * 24 * time.Hour)
	if len(pending30d) != 1 || pending30d[0].ID != oldEp.ID {
		t.Fatalf("expected only old episode pending >=30d, got %+v", pending30d)
	}

	evalTime := baseNow
	if err := store.UpdateEpisodeOutcome(oldEp.ID, evalTime, 440.00, 10.0, "HIT"); err != nil {
		t.Fatalf("UpdateEpisodeOutcome failed: %v", err)
	}

	if err := store.UpdateEpisodeOutcome("nonexistent", evalTime, 100, 0, "miss"); err == nil {
		t.Fatal("expected error updating nonexistent episode")
	}

	// Reload and verify outcome persisted.
	reloaded, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("reload failed: %v", err)
	}
	if len(reloaded.ListPendingEpisodes(30*24*time.Hour)) != 0 {
		t.Fatal("expected 0 pending episodes >=30d after outcome update")
	}
	eps := reloaded.ListEpisodes("MSFT")
	if len(eps) != 1 || eps[0].OutcomeStatus != "hit" || eps[0].ActualReturnPct == nil || *eps[0].ActualReturnPct != 10.0 {
		t.Fatalf("unexpected updated episode: %+v", eps)
	}
	stats := reloaded.Stats()
	if stats.EvaluatedEpisodes != 1 || stats.PendingEpisodes != 1 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
}

func TestMemoryAMEMLinkingAndDeduplication(t *testing.T) {
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	f1, err := store.UpsertFact(SemanticFact{
		Ticker:     "AAPL",
		Category:   "moat",
		Content:    "iOS ecosystem lock-in drives high customer retention and services attach rate.",
		Tags:       []string{"ecosystem", "services"},
		Importance: 0.8,
	})
	if err != nil {
		t.Fatalf("UpsertFact f1 failed: %v", err)
	}

	// Duplicate/near-duplicate fact should merge instead of creating a new record.
	f1Dup, err := store.UpsertFact(SemanticFact{
		Ticker:     "AAPL",
		Category:   "moat",
		Content:    "iOS ecosystem lock-in drives high customer retention and services attach rate in core markets.",
		Tags:       []string{"retention"},
		Importance: 0.95,
	})
	if err != nil {
		t.Fatalf("UpsertFact f1Dup failed: %v", err)
	}
	if f1Dup.ID != f1.ID {
		t.Fatalf("expected deduplication to reuse ID %s, got %s", f1.ID, f1Dup.ID)
	}
	if f1Dup.Importance != 0.95 || !slices.Contains(f1Dup.Tags, "retention") {
		t.Fatalf("expected merged importance and tags, got %+v", f1Dup)
	}

	// Related fact in a different category should auto-link bidirectionally via A-MEM.
	f2, err := store.UpsertFact(SemanticFact{
		Ticker:     "AAPL",
		Category:   "catalyst",
		Content:    "Services attach rate and App Store monetization accelerate gross margin.",
		Tags:       []string{"services"},
		Importance: 0.75,
	})
	if err != nil {
		t.Fatalf("UpsertFact f2 failed: %v", err)
	}
	if !slices.Contains(f2.LinkedIDs, f1.ID) {
		t.Fatalf("expected f2 to auto-link to f1 (%s), got %v", f1.ID, f2.LinkedIDs)
	}

	// Unrelated macro fact, then explicitly link via LinkFacts.
	f3, err := store.UpsertFact(SemanticFact{
		Ticker:     "MACRO",
		Category:   "macro",
		Content:    "10-year Treasury yield above 4.5% compresses long-duration equity multiples.",
		Tags:       []string{"rates"},
		Importance: 0.7,
	})
	if err != nil {
		t.Fatalf("UpsertFact f3 failed: %v", err)
	}
	if err := store.LinkFacts(f1.ID, f3.ID); err != nil {
		t.Fatalf("LinkFacts failed: %v", err)
	}

	// Recall for AAPL with query matching f1 should also surface linked f3 via 1-hop boost.
	recall := store.Recall(RecallQuery{
		Ticker: "AAPL",
		Query:  "ecosystem lock-in services",
		TopK:   5,
	})
	var foundF3 bool
	for _, sf := range recall.Facts {
		if sf.Fact.ID == f3.ID {
			foundF3 = true
		}
	}
	if !foundF3 {
		t.Fatalf("expected linked macro fact %s to be surfaced via 1-hop A-MEM boost", f3.ID)
	}

	// Lesson deduplication & reinforcement.
	l1, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Always check free cash flow conversion before issuing BUY.",
		Confidence: 0.70,
	})
	if err != nil {
		t.Fatalf("AddLesson l1 failed: %v", err)
	}
	l1Dup, err := store.AddLesson(ProceduralLesson{
		Scope:        "global",
		Rule:         "Always check free cash flow conversion before issuing BUY.",
		Rationale:    "Accrual earnings can mask working capital deterioration.",
		Confidence:   0.70,
		TimesApplied: 1,
	})
	if err != nil {
		t.Fatalf("AddLesson l1Dup failed: %v", err)
	}
	if l1Dup.ID != l1.ID || l1Dup.Confidence <= 0.70 || l1Dup.TimesApplied != 1 {
		t.Fatalf("expected reinforced deduplicated lesson, got %+v", l1Dup)
	}
	if err := store.IncrementLessonApplied(l1.ID); err != nil {
		t.Fatalf("IncrementLessonApplied failed: %v", err)
	}
	lessons := store.ListLessons("global")
	if len(lessons) != 1 || lessons[0].TimesApplied != 2 {
		t.Fatalf("expected TimesApplied=2, got %+v", lessons)
	}
}

func TestMemoryHybridRetrievalAndTemporalDecay(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)

	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}
	store.nowFunc = func() time.Time { return now }

	// Two episodes for TSLA with identical thesis text; one recent, one 1 year old.
	oldEp, err := store.RecordEpisode(Episode{
		Ticker:          "TSLA",
		Timestamp:       now.Add(-365 * 24 * time.Hour),
		Rating:          "HOLD",
		Conviction:      "Medium",
		PriceAtAnalysis: 250.0,
		ThesisSummary:   "Automotive margin pressure offset by energy storage growth.",
	})
	if err != nil {
		t.Fatalf("RecordEpisode oldEp failed: %v", err)
	}
	recentEp, err := store.RecordEpisode(Episode{
		Ticker:          "TSLA",
		Timestamp:       now.Add(-5 * 24 * time.Hour),
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 310.0,
		ThesisSummary:   "Automotive margin pressure offset by energy storage growth.",
	})
	if err != nil {
		t.Fatalf("RecordEpisode recentEp failed: %v", err)
	}

	res := store.Recall(RecallQuery{
		Ticker: "TSLA",
		Query:  "energy storage margin",
		TopK:   5,
	})
	if len(res.Episodes) != 2 {
		t.Fatalf("expected 2 episodes, got %d", len(res.Episodes))
	}
	if res.Episodes[0].Episode.ID != recentEp.ID || res.Episodes[1].Episode.ID != oldEp.ID {
		t.Fatalf("expected recent episode to outrank old episode: %+v", res.Episodes)
	}
	if res.Episodes[0].Score <= res.Episodes[1].Score {
		t.Fatalf("expected strictly higher score for recent episode (%f vs %f)", res.Episodes[0].Score, res.Episodes[1].Score)
	}

	// FormatContextForPrompt should return non-empty structured markdown for TSLA and empty for unknown ticker.
	ctxStr := store.FormatContextForPrompt("TSLA")
	if !strings.Contains(ctxStr, "Agent Memory Context for TSLA") || !strings.Contains(ctxStr, "Past Analyses (Episodic)") {
		t.Fatalf("unexpected FormatContextForPrompt output: %s", ctxStr)
	}
	zzzzCtx := store.FormatContextForPrompt("ZZZZ")
	if !strings.Contains(zzzzCtx, "Previously Analyzed Tickers:") || !strings.Contains(zzzzCtx, "TSLA (BUY)") {
		t.Fatalf("expected Previously Analyzed Tickers index for unknown ticker on populated store, got: %s", zzzzCtx)
	}
	emptyStore, err := NewMemoryStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewMemoryStore empty failed: %v", err)
	}
	if emptyCtx := emptyStore.FormatContextForPrompt("ZZZZ"); emptyCtx != "" {
		t.Fatalf("expected empty context on empty store, got: %s", emptyCtx)
	}

	// Category-specific decay: a 120-day-old moat fact (365d half-life) should outscore an equally important 120-day-old catalyst (30d half-life).
	if _, err := store.UpsertFact(SemanticFact{
		Ticker:     "AMD",
		Category:   "catalyst",
		Content:    "MI300X launch event.",
		Importance: 0.8,
		Confidence: 0.8,
		CreatedAt:  now.Add(-120 * 24 * time.Hour),
	}); err != nil {
		t.Fatalf("UpsertFact catalyst failed: %v", err)
	}
	if _, err := store.UpsertFact(SemanticFact{
		Ticker:     "AMD",
		Category:   "moat",
		Content:    "x86 and data center IP licensing.",
		Importance: 0.8,
		Confidence: 0.8,
		CreatedAt:  now.Add(-120 * 24 * time.Hour),
	}); err != nil {
		t.Fatalf("UpsertFact moat failed: %v", err)
	}
	// Backdate UpdatedAt to match 120d age.
	store.mu.Lock()
	for i := range store.facts {
		if store.facts[i].Ticker == "AMD" {
			store.facts[i].UpdatedAt = now.Add(-120 * 24 * time.Hour)
		}
	}
	store.mu.Unlock()

	amdRes := store.Recall(RecallQuery{Ticker: "AMD", TopK: 5})
	if len(amdRes.Facts) != 2 || amdRes.Facts[0].Fact.Category != "moat" {
		t.Fatalf("expected moat fact to outrank stale catalyst fact, got: %+v", amdRes.Facts)
	}
}

func TestMemoryConcurrentWrites(t *testing.T) {
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	topics := []string{
		"Search distribution via browser defaults",
		"YouTube creator monetization scale",
		"Cloud TPU custom silicon economics",
		"Waymo autonomous ride-hailing fleet",
		"Android OEM licensing ecosystem",
		"Workspace enterprise productivity suite",
		"DeepMind AI research talent density",
		"Google Play Store take-rate durability",
		"AdTech auction liquidity and targeting",
		"Subsea fiber network infrastructure",
	}
	var wg sync.WaitGroup
	for i := range 10 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			_, err := store.UpsertFact(SemanticFact{
				Ticker:     "GOOGL",
				Category:   "moat",
				Content:    topics[idx],
				Importance: 0.8,
			})
			if err != nil {
				t.Errorf("concurrent UpsertFact %d failed: %v", idx, err)
			}
		}(i)
	}
	wg.Wait()

	if stats := store.Stats(); stats.TotalFacts != 10 {
		t.Fatalf("expected 10 facts after concurrent writes, got %d", stats.TotalFacts)
	}
}

func TestMemoryCrossTickerNeocloudRecallAndLinking(t *testing.T) {
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	crwvEp, err := store.RecordEpisode(Episode{
		Ticker:          "CRWV",
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 52.00,
		ThesisSummary:   "Neocloud GPU cluster capacity backed by multi-year hyperscaler contracts.",
		Sector:          "neocloud",
		Tags:            []string{"neocloud", "ai_infrastructure"},
		RelatedTickers:  []string{"NBIS"},
	})
	if err != nil {
		t.Fatalf("RecordEpisode CRWV failed: %v", err)
	}

	crwvFact, err := store.UpsertFact(SemanticFact{
		Ticker:     "CRWV",
		Category:   "risk",
		Content:    "Heavy GPU capex and debt-funded data center expansion create refinancing sensitivity.",
		Tags:       []string{"crwv", "capex", "risk"},
		Importance: 0.9,
	})
	if err != nil {
		t.Fatalf("UpsertFact CRWV failed: %v", err)
	}

	// NBIS fact shares only 1 non-generic domain tag ("capex") with CRWV fact; should auto-link.
	nbisFact, err := store.UpsertFact(SemanticFact{
		Ticker:     "NBIS",
		Category:   "valuation",
		Content:    "Net cash balance sheet funds initial Blackwell cluster capex without high-yield debt.",
		Tags:       []string{"nbis", "capex"},
		Importance: 0.85,
	})
	if err != nil {
		t.Fatalf("UpsertFact NBIS failed: %v", err)
	}
	if !slices.Contains(nbisFact.LinkedIDs, crwvFact.ID) {
		t.Fatalf("expected NBIS fact to auto-link to CRWV fact via shared domain tag 'capex', got %v", nbisFact.LinkedIDs)
	}

	// Unrelated fact sharing only a generic tag ("risk") should NOT auto-link to CRWV.
	unrelatedFact, err := store.UpsertFact(SemanticFact{
		Ticker:     "KO",
		Category:   "risk",
		Content:    "Foreign exchange translation headwinds in emerging beverage markets.",
		Tags:       []string{"risk"},
		Importance: 0.5,
	})
	if err != nil {
		t.Fatalf("UpsertFact KO failed: %v", err)
	}
	if slices.Contains(unrelatedFact.LinkedIDs, crwvFact.ID) {
		t.Fatalf("did not expect KO fact to auto-link to CRWV via generic tag 'risk', got %v", unrelatedFact.LinkedIDs)
	}

	// Before knowing NBIS peers, FormatContextForPrompt("NBIS") should surface Previously Analyzed Tickers index.
	promptCtx := store.FormatContextForPrompt("NBIS")
	if !strings.Contains(promptCtx, "Previously Analyzed Tickers:") || !strings.Contains(promptCtx, "CRWV (BUY, neocloud)") {
		t.Fatalf("expected Previously Analyzed Tickers index with CRWV in prompt context, got:\n%s", promptCtx)
	}

	// Cross-ticker Recall with RelatedTickers + query + tags should surface CRWV episode and CRWV fact,
	// and increment AccessCount on recalled facts.
	res := store.Recall(RecallQuery{
		Ticker:         "NBIS",
		Query:          "neocloud gpu capex",
		Tags:           []string{"neocloud"},
		RelatedTickers: []string{"CRWV"},
		TopK:           5,
	})

	var foundCRWVEp bool
	for _, se := range res.Episodes {
		if se.Episode.ID == crwvEp.ID {
			foundCRWVEp = true
		}
	}
	if !foundCRWVEp {
		t.Fatalf("expected CRWV episode %s in NBIS cross-ticker recall, got %+v", crwvEp.ID, res.Episodes)
	}

	var foundCRWVFact, foundNBISFact bool
	for _, sf := range res.Facts {
		if sf.Fact.ID == crwvFact.ID {
			foundCRWVFact = true
		}
		if sf.Fact.ID == nbisFact.ID {
			foundNBISFact = true
			if sf.Fact.AccessCount < 1 {
				t.Fatalf("expected AccessCount >= 1 after recall, got %d", sf.Fact.AccessCount)
			}
		}
	}
	if !foundCRWVFact || !foundNBISFact {
		t.Fatalf("expected both CRWV and NBIS facts in cross-ticker recall, got %+v", res.Facts)
	}
}

func TestMemoryEchoGapCritiqueCapAndLaplaceDeprecation(t *testing.T) {
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	// 1. Echo Gap cap: critique lessons are capped at 0.45 even if created with higher confidence or reinforced.
	l1, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Always include a downside sensitivity table for debt-funded capex.",
		Source:     "critique",
		Confidence: 0.90,
	})
	if err != nil {
		t.Fatalf("AddLesson critique failed: %v", err)
	}
	if l1.Confidence > 0.45 {
		t.Fatalf("expected critique lesson confidence <= 0.45, got %v", l1.Confidence)
	}

	// Reinforcing with another critique should still cap at 0.45.
	l1Dup, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Always include a downside sensitivity table for debt-funded capex.",
		Source:     "critique",
		Confidence: 0.80,
	})
	if err != nil {
		t.Fatalf("AddLesson critique dedup failed: %v", err)
	}
	if l1Dup.ID != l1.ID || l1Dup.Confidence > 0.45 {
		t.Fatalf("expected deduped critique lesson capped at 0.45, got %+v", l1Dup)
	}

	// Upgrading via an outcome-backed lesson lifts the cap.
	l1Upgraded, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Always include a downside sensitivity table for debt-funded capex.",
		Source:     "outcome",
		Confidence: 0.70,
	})
	if err != nil {
		t.Fatalf("AddLesson outcome upgrade failed: %v", err)
	}
	if l1Upgraded.Source != "outcome" || l1Upgraded.Confidence <= 0.45 {
		t.Fatalf("expected outcome upgrade to lift cap, got %+v", l1Upgraded)
	}

	// 2. Laplace utility & deprecation via RecordLessonOutcome.
	badLesson, err := store.AddLesson(ProceduralLesson{
		Scope:      "AAPL",
		Rule:       "Ignore gross margin compression when unit volume grows.",
		Source:     "manual",
		Confidence: 0.50,
	})
	if err != nil {
		t.Fatalf("AddLesson badLesson failed: %v", err)
	}

	// 4 harmful outcomes: confidence drops 0.50 -> 0.40 -> 0.30 -> 0.20 (triggers < 0.25) and utility = 1/6 < 0.35.
	for i := range 4 {
		if err := store.RecordLessonOutcome(badLesson.ID, false); err != nil {
			t.Fatalf("RecordLessonOutcome %d failed: %v", i, err)
		}
	}

	// Deprecated lesson should be excluded from ListLessons and Recall.
	if lessons := store.ListLessons("AAPL"); len(lessons) != 0 {
		t.Fatalf("expected deprecated lesson to be excluded from ListLessons, got %+v", lessons)
	}
	rec := store.Recall(RecallQuery{Ticker: "AAPL", Query: "gross margin compression", TopK: 5})
	for _, sl := range rec.Lessons {
		if sl.Lesson.ID == badLesson.ID {
			t.Fatalf("expected deprecated lesson %s to be excluded from Recall", badLesson.ID)
		}
	}

	// Helpful outcome on l1Upgraded should persist across reload.
	if err := store.RecordLessonOutcome(l1Upgraded.ID, true); err != nil {
		t.Fatalf("RecordLessonOutcome helpful failed: %v", err)
	}
	reloaded, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("reload failed: %v", err)
	}
	globalLessons := reloaded.ListLessons("global")
	if len(globalLessons) != 1 || globalLessons[0].HelpfulCount != 1 {
		t.Fatalf("expected HelpfulCount=1 after reload, got %+v", globalLessons)
	}
}

func TestMemoryBenchmarkFieldsAndAppliedLessonIDs(t *testing.T) {
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	l, err := store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Scale position size inversely to 20D annualized volatility.",
		Source:     "outcome",
		Confidence: 0.80,
	})
	if err != nil {
		t.Fatalf("AddLesson failed: %v", err)
	}

	ctxText, appliedIDs := store.FormatContextForPromptWithIDs("NVDA", "volatility sizing", nil, nil)
	if !strings.Contains(ctxText, l.Rule) || !slices.Contains(appliedIDs, l.ID) {
		t.Fatalf("expected applied lesson ID %s in FormatContextForPromptWithIDs, got ids=%v ctx=%s", l.ID, appliedIDs, ctxText)
	}

	ep, err := store.RecordEpisode(Episode{
		Ticker:           "NVDA",
		Rating:           "BUY",
		Conviction:       "High",
		PriceAtAnalysis:  130.00,
		ThesisSummary:    "Blackwell ramp drives data center revenue.",
		BenchmarkTicker:  "SPY",
		BenchmarkPriceAt: 580.00,
		AnnualizedVolAt:  48.5,
		AppliedLessonIDs: appliedIDs,
	})
	if err != nil {
		t.Fatalf("RecordEpisode failed: %v", err)
	}

	evalBench := 600.00
	excessRet := 15.0 - ((600.0-580.0)/580.0)*100.0
	if err := store.UpdateEpisodeOutcomeDetailed(ep.ID, time.Now().UTC(), 149.50, 15.0, &evalBench, &excessRet, "hit"); err != nil {
		t.Fatalf("UpdateEpisodeOutcomeDetailed failed: %v", err)
	}

	reloaded, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("reload failed: %v", err)
	}
	eps := reloaded.ListEpisodes("NVDA")
	if len(eps) != 1 {
		t.Fatalf("expected 1 NVDA episode, got %d", len(eps))
	}
	got := eps[0]
	if got.BenchmarkTicker != "SPY" || got.BenchmarkPriceAt != 580.00 || got.AnnualizedVolAt != 48.5 {
		t.Fatalf("unexpected benchmark/vol fields: %+v", got)
	}
	if got.EvaluatedBenchPrice == nil || *got.EvaluatedBenchPrice != 600.00 || got.ExcessReturnPct == nil {
		t.Fatalf("unexpected detailed outcome fields: %+v", got)
	}
	if !slices.Contains(got.AppliedLessonIDs, l.ID) {
		t.Fatalf("expected AppliedLessonIDs to contain %s, got %v", l.ID, got.AppliedLessonIDs)
	}
}

func TestMemoryAccessCountPersistenceAndBoostCap(t *testing.T) {
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	f1, err := store.UpsertFact(SemanticFact{
		Ticker:     "MSFT",
		Category:   "moat",
		Content:    "Enterprise Office 365 seat lock-in and Azure hybrid cloud switching costs.",
		Tags:       []string{"cloud", "enterprise"},
		Importance: 0.9,
		Confidence: 0.9,
	})
	if err != nil {
		t.Fatalf("UpsertFact f1 failed: %v", err)
	}
	f2, err := store.UpsertFact(SemanticFact{
		Ticker:     "MSFT",
		Category:   "moat",
		Content:    "GitHub Copilot developer ecosystem integration.",
		Tags:       []string{"cloud", "ai"},
		Importance: 0.9,
		Confidence: 0.9,
	})
	if err != nil {
		t.Fatalf("UpsertFact f2 failed: %v", err)
	}

	// Recall f1 multiple times to increment AccessCount and persist facts.json.
	for range 3 {
		_ = store.Recall(RecallQuery{Ticker: "MSFT", Query: "Office 365 switching costs", TopK: 1})
	}

	// Reload from disk: AccessCount must be persisted and f1 should outscore f2 on a neutral MSFT query.
	reloaded, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("reload failed: %v", err)
	}
	rec := reloaded.Recall(RecallQuery{Ticker: "MSFT", TopK: 5})
	if len(rec.Facts) != 2 {
		t.Fatalf("expected 2 facts, got %d", len(rec.Facts))
	}
	for _, sf := range rec.Facts {
		if sf.Score > 1.0 {
			t.Fatalf("expected capped fact score <= 1.0, got %f for %s", sf.Score, sf.Fact.ID)
		}
		if sf.Fact.ID == f1.ID && sf.Fact.AccessCount < 4 {
			t.Fatalf("expected persisted AccessCount >= 4 for f1, got %d", sf.Fact.AccessCount)
		}
		if sf.Fact.ID == f2.ID && sf.Fact.AccessCount < 1 {
			t.Fatalf("expected AccessCount >= 1 for f2, got %d", sf.Fact.AccessCount)
		}
	}
	if rec.Facts[0].Fact.ID != f1.ID {
		t.Fatalf("expected higher-access f1 to outrank f2, got %s first", rec.Facts[0].Fact.ID)
	}

	// Updating f2 with a new shared domain tag ("security") should auto-link to a newly added fact or existing tag-matched fact.
	f3, err := reloaded.UpsertFact(SemanticFact{
		Ticker:     "CRWD",
		Category:   "moat",
		Content:    "Endpoint telemetry network effects.",
		Tags:       []string{"security"},
		Importance: 0.8,
	})
	if err != nil {
		t.Fatalf("UpsertFact f3 failed: %v", err)
	}
	f2Updated, err := reloaded.UpsertFact(SemanticFact{
		Ticker:   "MSFT",
		Category: "moat",
		Content:  "GitHub Copilot developer ecosystem integration.",
		Tags:     []string{"security"},
	})
	if err != nil {
		t.Fatalf("UpsertFact f2 update failed: %v", err)
	}
	if !slices.Contains(f2Updated.LinkedIDs, f3.ID) {
		t.Fatalf("expected updated f2 to discover link to f3 (%s) via new tag, got %v", f3.ID, f2Updated.LinkedIDs)
	}
}

func TestMemoryLessonCapacityPruningAndUtilityRanking(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}
	store.nowFunc = func() time.Time { return now }

	// Add 55 distinct active lessons; cap should prune/deprecate down to 50 active.
	for i := range 55 {
		conf := 0.50 + float64(i)*0.008
		if conf > 1.0 {
			conf = 1.0
		}
		_, err := store.AddLesson(ProceduralLesson{
			Scope:      "global",
			Rule:       "Heuristic" + string(rune('A'+i/26)) + string(rune('a'+i%26)) + " factor" + string(rune('0'+i%10)) + string(rune('a'+(i*3)%26)) + " metric" + string(rune('a'+(i*7)%26)),
			Source:     "outcome",
			Confidence: conf,
			CreatedAt:  now.Add(-time.Duration(55-i) * 24 * time.Hour),
		})
		if err != nil {
			t.Fatalf("AddLesson %d failed: %v", i, err)
		}
	}

	stats := store.Stats()
	if stats.TotalLessons != maxActiveLessons || stats.DeprecatedLessons != 5 {
		t.Fatalf("expected TotalLessons=%d DeprecatedLessons=5, got %+v", maxActiveLessons, stats)
	}
	if active := store.ListLessons(""); len(active) != maxActiveLessons {
		t.Fatalf("expected ListLessons to return %d active lessons, got %d", maxActiveLessons, len(active))
	}

	// Utility ranking: two lessons with identical initial confidence, one with helpful outcomes vs one with harmful.
	dir2 := t.TempDir()
	store2, err := NewMemoryStore(dir2)
	if err != nil {
		t.Fatalf("NewMemoryStore 2 failed: %v", err)
	}
	helpfulL, err := store2.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Check free cash flow conversion against net income.",
		Source:     "outcome",
		Confidence: 0.70,
	})
	if err != nil {
		t.Fatalf("AddLesson helpfulL failed: %v", err)
	}
	harmfulL, err := store2.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Rely on adjusted EBITDA multiples without capex adjustment.",
		Source:     "outcome",
		Confidence: 0.70,
	})
	if err != nil {
		t.Fatalf("AddLesson harmfulL failed: %v", err)
	}

	_ = store2.RecordLessonOutcome(helpfulL.ID, true)
	_ = store2.RecordLessonOutcome(helpfulL.ID, true)
	_ = store2.RecordLessonOutcome(harmfulL.ID, false)

	rec := store2.Recall(RecallQuery{TopK: 5})
	if len(rec.Lessons) != 2 || rec.Lessons[0].Lesson.ID != helpfulL.ID {
		t.Fatalf("expected helpful lesson to outrank harmful lesson, got %+v", rec.Lessons)
	}
}

func TestMemoryMultiHorizonCheckpointsAndEpisodeScoring(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 11, 20, 12, 0, 0, 0, time.UTC)
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}
	store.nowFunc = func() time.Time { return now }

	ep, err := store.RecordEpisode(Episode{
		Ticker:          "AVGO",
		Timestamp:       now.Add(-40 * 24 * time.Hour),
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 170.0,
		ThesisSummary:   "Custom AI ASICs and VMware margin expansion.",
	})
	if err != nil {
		t.Fatalf("RecordEpisode failed: %v", err)
	}

	if due7 := store.ListEpisodesDueForHorizon("7d", 7*24*time.Hour); len(due7) != 1 {
		t.Fatalf("expected 1 due for 7d, got %d", len(due7))
	}
	if due30 := store.ListEpisodesDueForHorizon("30d", 30*24*time.Hour); len(due30) != 1 {
		t.Fatalf("expected 1 due for 30d, got %d", len(due30))
	}
	if due90 := store.ListEpisodesDueForHorizon("90d", 90*24*time.Hour); len(due90) != 0 {
		t.Fatalf("expected 0 due for 90d, got %d", len(due90))
	}

	bench := 590.0
	excess := 5.0
	if err := store.RecordEpisodeCheckpoint(ep.ID, "7d", OutcomeCheckpoint{
		EvaluatedAt:         now.Add(-33 * 24 * time.Hour),
		EvaluatedPrice:      182.0,
		ActualReturnPct:     7.06,
		EvaluatedBenchPrice: &bench,
		ExcessReturnPct:     &excess,
		OutcomeStatus:       "hit",
	}); err != nil {
		t.Fatalf("RecordEpisodeCheckpoint failed: %v", err)
	}

	if due7 := store.ListEpisodesDueForHorizon("7d", 7*24*time.Hour); len(due7) != 0 {
		t.Fatalf("expected 0 due for 7d after checkpoint, got %d", len(due7))
	}
	if due30 := store.ListEpisodesDueForHorizon("30d", 30*24*time.Hour); len(due30) != 1 {
		t.Fatalf("expected 30d still due, got %d", len(due30))
	}

	reloaded, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("reload failed: %v", err)
	}
	reloaded.nowFunc = func() time.Time { return now }
	eps := reloaded.ListEpisodes("AVGO")
	if len(eps) != 1 || eps[0].Checkpoints == nil || eps[0].Checkpoints["7d"].OutcomeStatus != "hit" {
		t.Fatalf("expected persisted 7d checkpoint, got %+v", eps)
	}
	ctx := reloaded.FormatContextForPrompt("AVGO")
	if !strings.Contains(ctx, "alpha +5.00%") {
		t.Fatalf("expected alpha in formatted episode context, got:\n%s", ctx)
	}

	// Miss episode with High conviction should outrank a Low conviction neutral episode of same age.
	_, _ = reloaded.RecordEpisode(Episode{
		Ticker:          "INTC",
		Timestamp:       now.Add(-10 * 24 * time.Hour),
		Rating:          "HOLD",
		Conviction:      "Low",
		PriceAtAnalysis: 25.0,
		ThesisSummary:   "Foundry execution uncertainty.",
		OutcomeStatus:   "neutral",
	})
	missEp, _ := reloaded.RecordEpisode(Episode{
		Ticker:          "INTC",
		Timestamp:       now.Add(-10 * 24 * time.Hour),
		Rating:          "BUY",
		Conviction:      "High",
		PriceAtAnalysis: 30.0,
		ThesisSummary:   "Foundry turnaround thesis.",
		OutcomeStatus:   "miss",
	})
	intcRec := reloaded.Recall(RecallQuery{Ticker: "INTC", TopK: 5})
	if len(intcRec.Episodes) != 2 || intcRec.Episodes[0].Episode.ID != missEp.ID {
		t.Fatalf("expected High-conviction miss episode to rank first, got %+v", intcRec.Episodes)
	}
	if intcRec.Episodes[0].Score <= 0.75 {
		t.Fatalf("expected redistributed non-query score > 0.75, got %f", intcRec.Episodes[0].Score)
	}
}

func TestMemoryConsolidateLessonsAndBiTemporalSupersede(t *testing.T) {
	dir := t.TempDir()
	store, err := NewMemoryStore(dir)
	if err != nil {
		t.Fatalf("NewMemoryStore failed: %v", err)
	}

	// 1. Overlapping rules (Jaccard = 8/12 = 0.667, between 0.60 and 0.75) should merge on ConsolidateLessons.
	_, _ = store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Verify free cash flow conversion against net income before rating.",
		Source:     "manual",
		Confidence: 0.70,
	})
	_, _ = store.AddLesson(ProceduralLesson{
		Scope:      "global",
		Rule:       "Verify free cash flow conversion against net income after guidance.",
		Source:     "outcome",
		Confidence: 0.80,
	})

	// 2. Opposing polarity rules in same scope, including high-Jaccard opposing rules (5/7 = 0.71 >= 0.60)
	// that must NOT be merged in Pass 1 and instead must be caught as contradictions in Pass 2.
	_, _ = store.AddLesson(ProceduralLesson{
		Scope:      "NVDA",
		Rule:       "Avoid buying high valuation momentum stocks.",
		Source:     "manual",
		Confidence: 0.60,
	})
	strongPos, _ := store.AddLesson(ProceduralLesson{
		Scope:        "NVDA",
		Rule:         "Prefer buying high valuation momentum stocks.",
		Source:       "outcome",
		Confidence:   0.85,
		HelpfulCount: 3,
	})

	merged, deprecated, err := store.ConsolidateLessons()
	if err != nil {
		t.Fatalf("ConsolidateLessons failed: %v", err)
	}
	if merged != 1 || deprecated != 1 {
		t.Fatalf("expected merged=1 deprecated=1, got merged=%d deprecated=%d", merged, deprecated)
	}
	nvdaLessons := store.ListLessons("NVDA")
	if len(nvdaLessons) != 1 || nvdaLessons[0].ID != strongPos.ID {
		t.Fatalf("expected strongPos lesson %s to survive contradiction check, got %+v", strongPos.ID, nvdaLessons)
	}

	// 3. Bi-temporal fact superseding & UpsertFact newer content preference.
	fOld, err := store.UpsertFact(SemanticFact{
		Ticker:     "META",
		Category:   "valuation",
		Content:    "Reality Labs annual operating losses exceed $16B with no near-term breakeven timeline.",
		Confidence: 0.75,
		Importance: 0.8,
	})
	if err != nil {
		t.Fatalf("UpsertFact fOld failed: %v", err)
	}
	// Dedup with shorter but higher-confidence content should update Content.
	fUpdated, err := store.UpsertFact(SemanticFact{
		Ticker:     "META",
		Category:   "valuation",
		Content:    "Reality Labs annual operating losses exceed $16B with no breakeven timeline.",
		Confidence: 0.85,
	})
	if err != nil {
		t.Fatalf("UpsertFact update failed: %v", err)
	}
	if fUpdated.ID != fOld.ID || fUpdated.Content != "Reality Labs annual operating losses exceed $16B with no breakeven timeline." {
		t.Fatalf("expected newer higher-confidence content to win, got %+v", fUpdated)
	}

	// SupersedeFact replaces fOld with a completely new fact and hides fOld from Recall.
	fNew, err := store.SupersedeFact(fOld.ID, SemanticFact{
		Content:    "Reality Labs losses narrowed below $10B after hardware restructuring.",
		Confidence: 0.90,
	})
	if err != nil {
		t.Fatalf("SupersedeFact failed: %v", err)
	}
	rec := store.Recall(RecallQuery{Ticker: "META", Query: "Reality Labs", TopK: 5})
	if len(rec.Facts) != 1 || rec.Facts[0].Fact.ID != fNew.ID {
		t.Fatalf("expected only superseding fact %s in Recall, got %+v", fNew.ID, rec.Facts)
	}
	stats := store.Stats()
	if stats.TotalFacts != 1 || stats.SupersededFacts != 1 {
		t.Fatalf("expected TotalFacts=1 SupersededFacts=1, got %+v", stats)
	}
}
