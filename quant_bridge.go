package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

type priceBar struct {
	Date   string
	Open   float64
	High   float64
	Low    float64
	Close  float64
	Volume float64
}

type quantRequest struct {
	ID                  string     `json:"id,omitempty"`
	Action              string     `json:"action"`
	Ticker              string     `json:"ticker"`
	LookbackDays        int        `json:"lookback_days,omitempty"`
	RiskFreeRatePct     *float64   `json:"risk_free_rate_pct,omitempty"`
	WaccRiskFreeRatePct *float64   `json:"wacc_risk_free_rate_pct,omitempty"`
	ExtraNetDebt        *float64   `json:"extra_net_debt,omitempty"`
	ForwardCapexPct     *float64   `json:"forward_capex_pct,omitempty"`
	GarchVolPct         *float64   `json:"garch_vol_pct,omitempty"`
	Peers               []string   `json:"peers,omitempty"`
	Bars                []priceBar `json:"bars,omitempty"`
	Statement           string     `json:"statement,omitempty"`
	Timeframe           string     `json:"timeframe,omitempty"`
	Limit               int        `json:"limit,omitempty"`
}

type quantServeResponse struct {
	ID     string          `json:"id"`
	OK     bool            `json:"ok"`
	Result json.RawMessage `json:"result,omitempty"`
	Error  string          `json:"error,omitempty"`
}

type quantBundleResult struct {
	Ticker     string          `json:"ticker"`
	Volatility json.RawMessage `json:"volatility"`
	Financials json.RawMessage `json:"financials"`
	Ratios     json.RawMessage `json:"ratios"`
	Valuation  json.RawMessage `json:"valuation,omitempty"`
	OptionsIV  json.RawMessage `json:"options_iv,omitempty"`
}

// runQuantBundle executes a single batched "full_quant_bundle" RPC to fetch
// volatility_quant, financials (statement="all"), ratios, valuation, and options_iv in one round-trip.
func runQuantBundle(ctx context.Context, ticker string, lookbackDays int, timeframe string, limit int, riskFreeRatePct, waccRiskFreeRatePct *float64, peers []string) (quantBundleResult, error) {
	raw, err := runQuantPython(ctx, quantRequest{
		Action:              "full_quant_bundle",
		Ticker:              ticker,
		LookbackDays:        lookbackDays,
		Statement:           "all",
		Timeframe:           timeframe,
		Limit:               limit,
		RiskFreeRatePct:     riskFreeRatePct,
		WaccRiskFreeRatePct: waccRiskFreeRatePct,
		Peers:               peers,
	})
	if err != nil {
		return quantBundleResult{}, err
	}
	var bundle quantBundleResult
	if err := json.Unmarshal([]byte(raw), &bundle); err != nil {
		return quantBundleResult{}, fmt.Errorf("parse full_quant_bundle response: %w", err)
	}
	return bundle, nil
}

// findQuantPython locates the Python interpreter for quant/engine.py,
// honoring QUANT_PYTHON first, then quant/.venv/bin/python.
func findQuantPython() (pythonBin, scriptPath string, ok bool) {
	if envBin := strings.TrimSpace(os.Getenv("QUANT_PYTHON")); envBin != "" {
		script := filepath.Join("quant", "engine.py")
		if _, err := os.Stat(script); err == nil {
			return envBin, script, true
		}
	}

	candidates := []struct {
		py     string
		script string
	}{
		{filepath.Join("quant", ".venv", "bin", "python"), filepath.Join("quant", "engine.py")},
		{filepath.Join("quant", ".venv", "bin", "python3"), filepath.Join("quant", "engine.py")},
	}
	for _, cand := range candidates {
		if _, err := os.Stat(cand.py); err == nil {
			if _, err := os.Stat(cand.script); err == nil {
				return cand.py, cand.script, true
			}
		}
	}
	return "", "", false
}

func quantAvailable() bool {
	_, _, ok := findQuantPython()
	return ok
}

func parseQuantWorkers() int {
	const defaultWorkers = 2
	raw := strings.TrimSpace(os.Getenv("QUANT_WORKERS"))
	if raw == "" {
		return defaultWorkers
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 1 {
		return defaultWorkers
	}
	if n > 16 {
		return 16
	}
	return n
}

var (
	quantPoolMu  sync.Mutex
	globalQuantP *quantPool
	quantReqSeq  atomic.Uint64
)

func getQuantPool(pyBin, script string) *quantPool {
	poolSize := parseQuantWorkers()
	quantPoolMu.Lock()
	defer quantPoolMu.Unlock()

	if globalQuantP != nil &&
		!globalQuantP.isClosed() &&
		globalQuantP.pythonBin == pyBin &&
		globalQuantP.script == script &&
		globalQuantP.poolSize == poolSize {
		return globalQuantP
	}
	if globalQuantP != nil {
		globalQuantP.close()
	}
	globalQuantP = newQuantPool(pyBin, script, poolSize)
	return globalQuantP
}

// closeQuantPool shuts down all idle persistent Python quant workers.
func closeQuantPool() {
	quantPoolMu.Lock()
	p := globalQuantP
	globalQuantP = nil
	quantPoolMu.Unlock()
	if p != nil {
		p.close()
	}
}

type quantPool struct {
	pythonBin string
	script    string
	poolSize  int
	slots     chan struct{}
	idle      chan *quantWorker

	mu     sync.Mutex
	closed bool
}

func newQuantPool(pyBin, script string, poolSize int) *quantPool {
	if poolSize < 1 {
		poolSize = 2
	}
	return &quantPool{
		pythonBin: pyBin,
		script:    script,
		poolSize:  poolSize,
		slots:     make(chan struct{}, poolSize),
		idle:      make(chan *quantWorker, poolSize),
	}
}

func (p *quantPool) isClosed() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.closed
}

func (p *quantPool) close() {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.closed = true
	p.mu.Unlock()

	for {
		select {
		case w := <-p.idle:
			w.close()
		default:
			return
		}
	}
}

func (p *quantPool) acquire(ctx context.Context) (*quantWorker, error) {
	select {
	case p.slots <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	if p.isClosed() {
		<-p.slots
		return nil, fmt.Errorf("quant worker pool is closed")
	}

	select {
	case w := <-p.idle:
		if !w.isClosed() {
			return w, nil
		}
	default:
	}

	w, err := startQuantWorker(p.pythonBin, p.script)
	if err != nil {
		<-p.slots
		return nil, err
	}
	return w, nil
}

func (p *quantPool) release(w *quantWorker, healthy bool) {
	if w != nil {
		if healthy && !p.isClosed() && !w.isClosed() {
			select {
			case p.idle <- w:
			default:
				w.close()
			}
		} else {
			w.close()
		}
	}
	<-p.slots
}

type quantWorker struct {
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	scanner *bufio.Scanner

	mu     sync.Mutex
	closed bool
}

func startQuantWorker(pyBin, script string) (*quantWorker, error) {
	cmd := exec.Command(pyBin, script, "--serve")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("quant stdin pipe: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("quant stdout pipe: %w", err)
	}
	cmd.Stderr = io.Discard

	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("start quant worker: %w", err)
	}

	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	return &quantWorker{
		cmd:     cmd,
		stdin:   stdin,
		scanner: scanner,
	}, nil
}

func (w *quantWorker) isClosed() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.closed
}

func (w *quantWorker) close() {
	w.mu.Lock()
	if w.closed {
		w.mu.Unlock()
		return
	}
	w.closed = true
	w.mu.Unlock()

	_ = w.stdin.Close()
	if w.cmd.Process != nil {
		_ = w.cmd.Process.Kill()
	}
	_ = w.cmd.Wait()
}

var errQuantApp = errors.New("quant application error")

func (w *quantWorker) call(ctx context.Context, line []byte) (string, error) {
	type res struct {
		out string
		err error
	}
	ch := make(chan res, 1)
	go func() {
		if _, err := w.stdin.Write(append(line, '\n')); err != nil {
			ch <- res{err: fmt.Errorf("write quant worker stdin: %w", err)}
			return
		}
		if !w.scanner.Scan() {
			if err := w.scanner.Err(); err != nil {
				ch <- res{err: fmt.Errorf("read quant worker stdout: %w", err)}
				return
			}
			ch <- res{err: io.EOF}
			return
		}
		raw := strings.TrimSpace(w.scanner.Text())
		if raw == "" {
			ch <- res{err: fmt.Errorf("quant worker returned empty line")}
			return
		}
		var resp quantServeResponse
		if err := json.Unmarshal([]byte(raw), &resp); err != nil {
			ch <- res{err: fmt.Errorf("parse quant worker response: %w", err)}
			return
		}
		if !resp.OK {
			msg := resp.Error
			if msg == "" {
				msg = "unknown quant error"
			}
			ch <- res{err: fmt.Errorf("%w: %s", errQuantApp, msg)}
			return
		}
		ch <- res{out: string(resp.Result)}
	}()

	select {
	case r := <-ch:
		return r.out, r.err
	case <-ctx.Done():
		w.close()
		return "", ctx.Err()
	}
}

// runQuantPython executes a request against the persistent Python NDJSON worker pool,
// automatically restarting a dead worker once on EOF/broken pipe.
func runQuantPython(ctx context.Context, req quantRequest) (string, error) {
	pyBin, script, ok := findQuantPython()
	if !ok {
		return "", fmt.Errorf("python quant sidecar not available (missing quant/.venv/bin/python or quant/engine.py)")
	}

	if req.ID == "" {
		req.ID = fmt.Sprintf("req-%d", quantReqSeq.Add(1))
	}
	payload, err := json.Marshal(req)
	if err != nil {
		return "", fmt.Errorf("marshal quant request: %w", err)
	}

	pool := getQuantPool(pyBin, script)
	for attempt := 0; attempt < 2; attempt++ {
		w, err := pool.acquire(ctx)
		if err != nil {
			return "", err
		}

		out, callErr := w.call(ctx, payload)
		if callErr == nil {
			pool.release(w, true)
			return out, nil
		}

		if errors.Is(callErr, errQuantApp) {
			// Worker itself is still healthy; return it to the pool and surface the app error.
			pool.release(w, true)
			return "", callErr
		}

		// Transport / EOF / cancellation error: discard worker and retry once if ctx is alive.
		pool.release(w, false)
		if ctx.Err() != nil || attempt == 1 {
			return "", callErr
		}
	}

	return "", fmt.Errorf("quant worker failed after retry")
}
