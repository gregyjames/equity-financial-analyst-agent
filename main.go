package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/joho/godotenv"
	"github.com/massive-com/client-go/v3/rest"
	"google.golang.org/genai"
)

func buildAnalysisPrompt(ticker string) string {
	t := normalizeTicker(ticker)
	return fmt.Sprintf(
		"Perform a comprehensive end-to-end financial analysis of %s. Cover performance, competitive moats, quantitative volatility profile and how to navigate volatility, prioritized risk matrix with a clear plan of action, and conclude with a definitive BUY, HOLD, or SELL verdict.",
		t,
	)
}

func main() {
	_ = godotenv.Load()
	defer closeQuantPool()

	tickerFlag := flag.String("ticker", "", "Stock ticker symbol for a full end-to-end analysis (e.g. AAPL)")
	outFlag := flag.String("out", "", "Optional file path to save the Markdown report")
	verboseFlag := flag.Bool("verbose", false, "Log tool calls and durations to stderr")
	memoryDirFlag := flag.String("memory-dir", ".agent_memory", "Directory for persistent multi-tier agent memory")
	noMemoryFlag := flag.Bool("no-memory", false, "Disable persistent agent memory")
	noPrefetchFlag := flag.Bool("no-prefetch", false, "Disable deterministic parallel prefetch of core market/quant/fundamental tools before Turn 1")
	reflectFlag := flag.Bool("reflect", true, "Enable self-improving reflection and rubric critique pass")
	reviewOutcomesFlag := flag.Bool("review-outcomes", false, "Evaluate past BUY/HOLD/SELL episodes against current market prices and print calibration summary")
	minAgeFlag := flag.Duration("min-age", 24*time.Hour, "Minimum age of episodes before outcome calibration (e.g. 24h, 168h)")
	modelFlag := flag.String("model", "", "Default Gemini model (overrides GEMINI_MODEL)")
	fastModelFlag := flag.String("fast-model", "", "Fast/low-cost Gemini model for tool-calling research (overrides GEMINI_FAST_MODEL)")
	reasoningModelFlag := flag.String("reasoning-model", "", "Strong Gemini model for report synthesis and revision (overrides GEMINI_REASONING_MODEL)")
	criticModelFlag := flag.String("critic-model", "", "Gemini model for adversarial critique and causal post-mortems (overrides GEMINI_CRITIC_MODEL)")
	flag.Parse()

	modelCfg := ModelConfig{
		DefaultModel:   firstNonEmpty(*modelFlag, os.Getenv("GEMINI_MODEL")),
		FastModel:      firstNonEmpty(*fastModelFlag, os.Getenv("GEMINI_FAST_MODEL")),
		ReasoningModel: firstNonEmpty(*reasoningModelFlag, os.Getenv("GEMINI_REASONING_MODEL")),
		CriticModel:    firstNonEmpty(*criticModelFlag, os.Getenv("GEMINI_CRITIC_MODEL")),
	}
	router := NewModelRouter(modelCfg)

	var massiveClient *rest.Client
	if apiKey := os.Getenv("MASSIVE_API_KEY"); apiKey != "" {
		massiveClient = wrapMassiveClientWithRetry(
			rest.NewWithOptions(apiKey, rest.WithPagination(false)),
			DefaultRetryConfig(*verboseFlag),
		)
	}

	var store *MemoryStore
	if !*noMemoryFlag {
		var err error
		store, err = NewMemoryStore(*memoryDirFlag)
		if err != nil {
			log.Fatalf("failed to initialize memory store at %s: %v", *memoryDirFlag, err)
		}
	}

	ctx := context.Background()

	if *reviewOutcomesFlag {
		if store == nil {
			log.Fatal("-review-outcomes requires memory to be enabled (remove -no-memory)")
		}
		var genaiClient *genai.Client
		if c, err := newGenAIClient(ctx); err == nil {
			genaiClient = c
		} else if *verboseFlag {
			fmt.Fprintf(os.Stderr, "[review] gemini client unavailable (%v); using deterministic outcome lessons\n", err)
		}
		report, err := ReviewPastOutcomesWithLLM(ctx, store, massiveClient, genaiClient, router.For(TierCritic), *minAgeFlag)
		if err != nil {
			log.Fatalf("failed to review past outcomes: %v", err)
		}
		fmt.Println(FormatCalibrationSummary(report))
		return
	}

	prompt := "Give me a brief financial overview of AAPL."
	if strings.TrimSpace(*tickerFlag) != "" {
		prompt = buildAnalysisPrompt(*tickerFlag)
	} else if flag.NArg() > 0 {
		prompt = strings.Join(flag.Args(), " ")
	}

	client, err := newGenAIClient(ctx)
	if err != nil {
		log.Fatal(err)
	}

	agent := NewAgent(AgentConfig{
		Model:            modelCfg.DefaultModel,
		FastModel:        modelCfg.FastModel,
		ReasoningModel:   modelCfg.ReasoningModel,
		CriticModel:      modelCfg.CriticModel,
		Client:           client,
		MassiveClient:    massiveClient,
		MemoryStore:      store,
		MaxSteps:         25,
		ToolTimeout:      120 * time.Second,
		EnableReflection: *reflectFlag,
		DisablePrefetch:  *noPrefetchFlag,
		MaxRefinements:   1,
		Verbose:          *verboseFlag,
	})

	report, err := agent.Run(ctx, *tickerFlag, prompt)
	if err != nil {
		log.Fatal(err)
	}
	if strings.TrimSpace(report) == "" {
		log.Fatal("agent returned an empty report; output file not written")
	}

	fmt.Println(report)
	if *outFlag != "" {
		if err := os.WriteFile(*outFlag, []byte(report+"\n"), 0o644); err != nil {
			log.Fatalf("failed to write report to %s: %v", *outFlag, err)
		}
		if *verboseFlag {
			fmt.Fprintf(os.Stderr, "[agent] wrote report to %s\n", *outFlag)
		}
	}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			return trimmed
		}
	}
	return ""
}
