NOTE: Not Actively Reading the code here. I picked up *An Illustrated Guide to AI Agents* these week and wanted to build something useful + check out the new antigravity features. If you see any problems feel free to open up an issue. I am a little skeptical of its Vol/Regime calculations so will be reviewing this and potentially rewriting manually in Python. 

# Equity Financial Analyst Agent (Go)

An autonomous, self-improving equity research and risk analysis agent in Go powered by [`google.golang.org/genai`](https://pkg.go.dev/google.golang.org/genai) and [`github.com/massive-com/client-go/v3`](https://github.com/massive-com/client-go/v3).

It conducts end-to-end institutional equity research using 22 live market, SEC filing, Python quantitative/volatility/valuation/options, and persistent memory tools—grounded by an evidence ledger, adversarial self-critique, and benchmark-adjusted outcome calibration.

## Highlights

- **22 Parallel Tools + Python Quant Engine (`TA-Lib` + `arch` + `hmmlearn` + `scipy` + `yfinance`)**: Combines Massive REST market/SEC/macro endpoints (wrapped with exponential backoff, jitter, shared `429` cooldown, and concurrency semaphore in `retry.go`) with a local Python quant sidecar (`quant/engine.py` via `quant_bridge.go`) computing Wilder ATR/SMA/RSI/MACD/ADX/BBANDS (`TA-Lib`), `GARCH(1,1)` conditional volatility (`arch`), 3-state `GaussianHMM` volatility regimes (`hmmlearn`), Volume Profile (`POC`/`VAH`/`VAL`/`HVN`/`LVN`), VaR/CVaR/Sharpe/Sortino/Beta (`scipy`/`numpy`), CAPM WACC + Bear/Base/Bull DCF + Reverse-DCF implied FCF CAGR (`scipy.optimize.brentq`) + peer valuation multiples (`quant/valuation.py`), ~30-DTE options ATM IV + IV/GARCH ratio + Put/Call skew + straddle implied move (`quant/options.py`), and `yfinance` financial statements & ratios.
- **3-Tier Local-First Memory (`A-MEM` + `FinMem` + `HippoRAG`)**: JSON-persisted `.agent_memory/` store (`episodes.json`, `facts.json`, `lessons.json`) with category-specific temporal decay, bidirectional A-MEM associative fact linking, 1-hop graph boost, and **cross-ticker / peer / sector recall** (e.g., recalling prior neocloud analyses when researching a peer).
- **Tool-Grounded Adversarial Critique & Outcome Calibration**:
  - Captures a thread-safe `EvidenceLedger` during tool execution and verifies draft figures against it (`EvaluateReportRubricWithEvidence`).
  - Runs a Dual-Role Fact-Checker + Adversarial Bear/Risk Manager critique pass (`CritiqueAndDistillWithEvidence`), enforcing the **Echo Gap** guard (unverified critique lessons are capped at `0.40` confidence and only saved when a real gap is caught).
  - Calibrates historical `BUY`/`HOLD`/`SELL` calls against live prices and `SPY` benchmark alpha using volatility-scaled thresholds, computes **Brier score** and per-conviction accuracy, updates **Laplace lesson utility** (auto-deprecating harmful rules), and runs **LLM causal post-mortems** on misses (`-review-outcomes`).
- **Tiered Multi-Model Routing, Deterministic Prefetch, Lazy Tool Loading & `$` Cost Telemetry**:
  - **Deterministic Parallel Prefetch**: Automatically prefetches 7 core market, quant/volatility, 3-statement fundamental (`statement="all"`), and peer tools in parallel before Turn 1 (can be disabled via `-no-prefetch`), recording results into `EvidenceLedger` and injecting a `### Prefetched Core Data` block so Phase 1 skips 2–3 redundant round-trips.
  - **Per-Phase Thinking Levels & Lazy Tool Loading**: Routes fast parallel tool-calling (`TierFast` with `thinking_level="low"` and Gemini `ToolSearch` + `DeferLoading`), tool-free deep report synthesis (`TierReasoning` with `thinking_level="medium"`), and adversarial critique/post-mortems (`TierCritic` with `thinking_level="medium"`) across Gemini models.
  - **Real Token & `$` Cost Telemetry**: Tracks per-phase latency, actual API `inter.Usage` tokens (`in`, `cached`, `out`, `thought`), and estimated USD cost (`~$0.XXXX` per phase and total run cost in `PhaseTracker`).

## Architecture Map

```mermaid
flowchart TD
    CLI["CLI Entrypoint (main.go + defer closeQuantPool)"] --> Agent["Agent Orchestrator (agent.go)"]
    CLI --> Router["ModelRouter (TierFast / TierReasoning / TierCritic) & PhaseTracker (model_router.go)"]
    CLI -->|"-review-outcomes"| Calibrate["Outcome Calibration (feedback.go: ReviewPastOutcomesWithLLM)"]

    Agent -->|"Inject Context, Applied Lesson IDs & Self-Calibration Snapshot"| Mem[("3-Tier MemoryStore (.agent_memory/)\nEpisodes (Checkpoints) | Bi-Temporal A-MEM Facts | Lessons")]
    Agent -->|"Phase 1: TierFast Research Loop"| Tools["20 Parallel Tools (tools.go)"]

    Tools --> Retry["Retry Transport (retry.go: Backoff, Jitter, Shared 429 Cooldown, Semaphore)"]
    Retry --> Massive["Massive REST API (Market, SEC, Macro)"]

    Tools --> Pool["Persistent NDJSON Worker Pool (quant_bridge.go: QUANT_WORKERS=2)"]
    Pool --> PyMain["Python Quant Sidecar (quant/engine.py --serve)"]
    PyMain --> PyData["data.py (300s yfinance TTL Cache)"]
    PyMain --> PyTech["technicals.py (TA-Lib: ATR, SMA, RSI, MACD, ADX, BBANDS)"]
    PyMain --> PyMod["models.py (arch GARCH(1,1) & hmmlearn GaussianHMM)"]
    PyMain --> PyVol["volatility.py (scipy / numpy / pandas: VaR, CVaR, Sharpe, Sortino, Beta)"]
    PyMain --> PyFund["fundamentals.py (yfinance Financials & Ratios)"]
    PyMain --> PyVal["valuation.py (CAPM WACC, Bear/Base/Bull DCF, Reverse-DCF brentq, Peer Multiples)"]
    PyMain --> PyOpt["options.py (~30-DTE ATM IV, IV/GARCH Ratio, Put/Call Skew, Implied Move ±%)"]

    Tools --> Mem
    Tools -->|"Capture Price, GARCH Vol, HMM Regime & Related Tickers"| Ledger["Thread-Safe EvidenceLedger"]

    Agent -->|"Phase 2: TierReasoning (Fresh Interaction + Synthesis Directive)"| Draft["6-Section Equity Research Report"]
    Ledger --> Draft

    Draft -->|"Phase 3: Critique Loop"| Critic["TierCritic: Rubric + Fact-Checker + Bear Risk Manager (feedback.go)"]
    Ledger --> Critic
    Critic -->|"Gaps Found & MaxRefinements > 0"| Revise["TierReasoning Revision Pass"]
    Revise --> Draft

    Draft -->|"ExtractThesisSnapshot + SPY Entry Close"| Mem
    Critic -->|"Echo Gap Guard (Confidence <= 0.40)"| Mem

    Mem <-->|"7d/30d/90d Checkpoints, SPY Alpha, Brier & Causal Post-Mortem"| Calibrate
    Calibrate -->|"Laplace Utility Update & Sleep-Time Consolidation"| Mem
```

## Quickstart & Setup

### 1. Configure Environment

```bash
cp .env.example .env
```

Add your `GEMINI_API_KEY` and `MASSIVE_API_KEY` to `.env`. For tiered Gemini 4 multi-model routing (fast research → strong synthesis → critic), configure:

```env
GEMINI_API_KEY=your-api-key
MASSIVE_API_KEY=your-massive-api-key

# Recommended Gemini 4 tiered multi-model setup:
GEMINI_FAST_MODEL=gemini-4-hydrogen
GEMINI_REASONING_MODEL=gemini-4-neon
GEMINI_CRITIC_MODEL=gemini-4-argon
```

*(If only `GEMINI_MODEL` is set, all tiers fall back to that single model in a 1-phase loop with zero extra round-trips.)*

### 2. Set Up Python Quant Sidecar (Required for Quant & Fundamentals)

Install `ta-lib` C headers and build the Python 3.12 virtual environment (`quant/.venv`) using `uv`:

```bash
brew install ta-lib
uv venv --python 3.12 quant/.venv
TA_INCLUDE_PATH=/opt/homebrew/include TA_LIBRARY_PATH=/opt/homebrew/lib uv pip install --python quant/.venv/bin/python -e "quant[dev]"
```

*(Required for `analyze_price_volatility`, `get_financials`, and `get_financial_ratios`.)*

### 2. Run an Analysis

```bash
# Full end-to-end equity research report
go run . -ticker AAPL

# Verbose mode: logs tool timings, memory injection, rubric/critique, and phase telemetry
go run . -verbose -ticker NVDA -out nvda_report.md

# Override models via CLI flags
go run . -verbose -ticker NVDA -fast-model gemini-4-hydrogen -reasoning-model gemini-4-neon -critic-model gemini-4-argon

# Calibrate past BUY/HOLD/SELL calls against live prices & SPY alpha
go run . -review-outcomes

# Custom prompt or stateless run without memory/reflection
go run . "Compare MSFT and GOOGL moats and valuation."
go run . -ticker MSFT -no-memory -reflect=false
```

### 3. Build Binary

```bash
go build -o gemini-agent .
./gemini-agent -ticker AAPL
```

## CLI Flags Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-ticker` | `""` | Stock ticker symbol for a full end-to-end analysis (e.g., `AAPL`) |
| `-out` | `""` | Optional file path to save the generated Markdown report |
| `-verbose` | `false` | Log tool calls, memory injection, reflection passes, and `PhaseTracker` telemetry to `stderr` |
| `-memory-dir` | `".agent_memory"` | Directory for persistent 3-tier JSON memory files |
| `-no-memory` | `false` | Disable persistent agent memory |
| `-no-prefetch` | `false` | Disable deterministic parallel prefetch of core market/quant/fundamental tools before Turn 1 |
| `-reflect` | `true` | Enable self-improving rubric, evidence, and adversarial critique pass |
| `-review-outcomes` | `false` | Evaluate past `BUY`/`HOLD`/`SELL` episodes against live prices & `SPY` alpha and print calibration summary |
| `-min-age` | `24h` | Minimum age of episodes before outcome calibration (e.g., `24h`, `168h`) |
| `-model` | `""` | Default Gemini model (overrides `GEMINI_MODEL`, defaults to `gemini-2.5-flash`) |
| `-fast-model` | `""` | Fast/low-cost model for Phase 1 tool-calling research (overrides `GEMINI_FAST_MODEL`) |
| `-reasoning-model` | `""` | Strong reasoning model for Phase 2 synthesis & revisions (overrides `GEMINI_REASONING_MODEL`) |
| `-critic-model` | `""` | Model for adversarial critique & causal post-mortems (overrides `GEMINI_CRITIC_MODEL`) |

## Tools (22 Total)

### Core Market, Fundamentals & Valuation
- `get_current_time` — Current UTC time in RFC3339 format
- `get_ticker_overview` — Company profile, market cap, shares outstanding, and sector details
- `get_stock_price_history` — Historical OHLCV aggregate bars over a date range
- `get_stock_snapshot` — Latest market snapshot (with automatic fallback to previous-day bar on lower tiers)
- `get_financials` — Compact 3-statement snapshot (`statement="all"`) or individual quarterly/annual income statements, balance sheets, and cash flow statements (`yfinance`)
- `get_financial_ratios` — Valuation, profitability, liquidity, and leverage ratios (`yfinance`)
- `get_valuation_analysis` — CAPM WACC, 5-year Bear/Base/Bull DCF sensitivity matrix, Reverse-DCF implied 5-year FCF CAGR (`scipy.optimize.brentq`), and relative peer valuation multiples (`quant/valuation.py`)
- `get_stock_news` — Recent news articles, summaries, and sentiment
- `get_related_tickers` — Peer/related company tickers

### Qualitative & SEC Filings
- `get_10k_sections` — Plain-text extracts from annual 10-K filings (Business, Risk Factors)
- `get_8k_filings` — SEC Form 8-K material event text and categorized disclosures
- `get_insider_activity` — Corporate insider trading activity and Form 4 transactions
- `get_13f_holdings` — Institutional Form 13-F holdings by manager CIK

### Quantitative Volatility, Options, Technicals, Positioning & Macro
- `analyze_price_volatility` — Period returns (1W–1Y), annualized volatility (20D/60D/full), `GARCH(1,1)`, absolute & `GaussianHMM` regimes, max drawdown, TA-Lib Wilder ATR-14 / SMA 50 & 200 / RSI-14 / MACD / ADX-14 / BBANDS, Volume Profile (`POC`, `VAH`, `VAL`, `HVN`, `LVN`), Sharpe/Sortino/Calmar, CAPM Beta, and 95% daily VaR & CVaR
- `get_options_iv` — ~30-DTE options chain ATM Call/Put/Mid IV %, IV-to-GARCH ratio & richness regime (`cheap_options`, `fair`, `rich_options`), OTM Put/Call skew %, ATM straddle Implied Move ±%, and Put/Call OI ratio (`quant/options.py`)
- `get_short_interest` — FINRA bi-weekly short interest & days-to-cover, or daily short sale volume
- `get_corporate_actions` — Historical cash dividends and stock splits
- `get_macro_context` — Federal Reserve U.S. Treasury yields (1M–30Y) and inflation indicators

### Agent Memory & Self-Calibration
- `recall_memory` — Retrieve relevant past episodes, semantic facts, and procedural lessons (supports `related_tickers` and sector/industry `query`/`tags` for cross-company recall)
- `save_memory_fact` — Persist a durable semantic fact (`moat`, `risk`, `valuation`, `catalyst`, `macro`) with industry/sector tags
- `save_lesson` — Persist a reusable procedural analytical rule or heuristic
- `get_calibration_stats` — Retrieve historical thesis hit rate, Brier score, per-conviction stats, and average return by rating

## Required 6-Section Report Format

Every `-ticker` analysis outputs a structured Markdown report containing:
1. **Executive Summary & Verdict** (`BUY` / `HOLD` / `SELL`, Conviction, Horizon, Price, Market Cap, 3–5 bullet thesis)
2. **Performance Analysis** (1W–1Y returns, 50D/200D SMA trend, revenue/margin/EPS/FCF trajectory, valuation & peers)
3. **Competitive Moat Analysis** (Wide/Narrow/None, Widening/Stable/Eroding across the 5 moat pillars)
4. **Volatility Profile & Navigation Playbook** (20D/60D/1Y vol, max drawdown, ATR-14, 95% VaR, RSI, MACD, position sizing & stop rules)
5. **Risk Matrix & Plan of Action** (Severity, measurable Early Warning Indicator, concrete Mitigation)
6. **Actionable Decision Plan & Scenarios** (Bull/Base/Bear scenarios, Buy/Add & Trim/Invalidation triggers, catalysts)

## Repository File Map

| File | Purpose |
| :--- | :--- |
| `main.go` | CLI flag parsing, environment setup, `-review-outcomes`, and report output |
| `agent.go` | `Agent`, `AgentConfig`, 1-phase/2-phase loop, concurrent tool execution, `evidenceCollector`, reflection & memory persistence |
| `model_router.go` | `ModelRouter` tier fallback chains (`TierFast`, `TierReasoning`, `TierCritic`) and `PhaseTracker` telemetry |
| `memory.go` | Thread-safe, atomic JSON `MemoryStore` (episodic, semantic with A-MEM links, procedural with Laplace utility & deprecation) |
| `feedback.go` | `EvaluateReportRubricWithEvidence`, `CritiqueAndDistillWithEvidence`, `ExtractThesisSnapshot`, `ReviewPastOutcomesWithLLM` |
| `tools.go` | 20 LLM tool declarations and execution handlers |
| `quant_bridge.go` | Persistent NDJSON Python worker pool (`QUANT_WORKERS`, default `2`) bridging Go to `quant/engine.py --serve` |
| `quant/engine.py` | Thin Python CLI & `--serve` NDJSON dispatcher |
| `quant/data.py` | `yfinance` OHLCV fetching, DataFrame conversion, and 300s in-process TTL cache |
| `quant/technicals.py` | `TA-Lib` indicators (`ATR-14`, `SMA 50/200`, `RSI-14`, `MACD`, `ADX-14`, `BBANDS`) and trend classification |
| `quant/models.py` | `arch` `GARCH(1,1)` conditional vol/forecast and `hmmlearn` 3-state `GaussianHMM` regime detection |
| `quant/volatility.py` | Returns, drawdowns, VaR/CVaR, Sharpe/Sortino/Calmar, CAPM Beta vs `SPY`, and `compute_volatility_quant` |
| `quant/volume_profile.py` | Institutional Volume Profile (`POC`, `VAH`, `VAL`, `HVN` support/resistance, `LVN` liquidity air pockets) |
| `quant/fundamentals.py` | `yfinance` financial statements (`income_stmt`, `balance_sheet`, `cashflow`) and ratios with TTL caching |
| `quant/valuation.py` | CAPM WACC, Bear/Base/Bull DCF sensitivity matrix, Reverse-DCF (`scipy.optimize.brentq`), and peer valuation multiples |
| `quant/options.py` | ~30-DTE options chain ATM IV, IV/GARCH ratio & richness regime, OTM Put/Call skew, and ATM straddle implied move ±% |
| `retry.go` | Massive API `http.RoundTripper` with exponential backoff, jitter, shared `429` cooldown, 150ms pacing, and concurrency semaphore |
| `analytics.go` | Quant response types, Python sidecar invocation, and shared rounding helpers |
| `*_test.go` / `quant/test_engine.py` | Go race tests (`agent_test.go`, `feedback_test.go`, `memory_test.go`, `model_router_test.go`, `quant_bridge_test.go`, `retry_test.go`, `tools_test.go`) and Python `pytest` suite |

## Testing

Run the full Go test suite with the race detector and Python quant tests:

```bash
go test -v -race ./...
quant/.venv/bin/pytest -v quant/test_engine.py
```

---

*Disclaimer: This software and any reports it generates are for informational and research purposes only and do not constitute personalized financial or investment advice.*
