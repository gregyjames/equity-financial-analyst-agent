package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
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
	Action       string     `json:"action"`
	Ticker       string     `json:"ticker"`
	LookbackDays int        `json:"lookback_days,omitempty"`
	Bars         []priceBar `json:"bars,omitempty"`
	Statement    string     `json:"statement,omitempty"`
	Timeframe    string     `json:"timeframe,omitempty"`
	Limit        int        `json:"limit,omitempty"`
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

// runQuantPython executes quant/engine.py with a JSON request on stdin and returns
// its raw JSON stdout response.
func runQuantPython(ctx context.Context, req quantRequest) (string, error) {
	pyBin, script, ok := findQuantPython()
	if !ok {
		return "", fmt.Errorf("python quant sidecar not available (missing quant/.venv/bin/python or quant/engine.py)")
	}

	payload, err := json.Marshal(req)
	if err != nil {
		return "", fmt.Errorf("marshal quant request: %w", err)
	}

	cmd := exec.CommandContext(ctx, pyBin, script)
	cmd.Stdin = bytes.NewReader(payload)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		errMsg := strings.TrimSpace(stderr.String())
		if errMsg == "" {
			errMsg = err.Error()
		}
		return "", fmt.Errorf("quant engine failed: %s", errMsg)
	}

	out := strings.TrimSpace(stdout.String())
	if out == "" {
		return "", fmt.Errorf("quant engine returned empty output")
	}
	var errPayload struct {
		Error string `json:"error"`
	}
	if json.Unmarshal([]byte(out), &errPayload) == nil && errPayload.Error != "" {
		return "", fmt.Errorf("quant engine error: %s", errPayload.Error)
	}
	return out, nil
}
