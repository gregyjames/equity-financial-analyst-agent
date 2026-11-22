package main

import (
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/massive-com/client-go/v3/rest"
	"github.com/massive-com/client-go/v3/rest/gen"
)

// RetryConfig configures exponential backoff, jitter, and concurrency limits
// for Massive REST API requests.
type RetryConfig struct {
	MaxRetries    int
	BaseDelay     time.Duration
	MaxDelay      time.Duration
	MaxConcurrent int
	Verbose       bool
	Logf          func(format string, args ...any)
}

// DefaultRetryConfig returns production defaults for Massive API rate-limit handling.
func DefaultRetryConfig(verbose bool) RetryConfig {
	return RetryConfig{
		MaxRetries:    4,
		BaseDelay:     1 * time.Second,
		MaxDelay:      16 * time.Second,
		MaxConcurrent: 2,
		Verbose:       verbose,
	}
}

type retryTransport struct {
	base http.RoundTripper
	cfg  RetryConfig
	sem  chan struct{}
}

func newRetryTransport(base http.RoundTripper, cfg RetryConfig) *retryTransport {
	if base == nil {
		base = http.DefaultTransport
	}
	if cfg.MaxRetries < 0 {
		cfg.MaxRetries = 0
	}
	if cfg.BaseDelay <= 0 {
		cfg.BaseDelay = 1 * time.Second
	}
	if cfg.MaxDelay <= 0 {
		cfg.MaxDelay = 16 * time.Second
	}
	if cfg.MaxDelay < cfg.BaseDelay {
		cfg.MaxDelay = cfg.BaseDelay
	}
	var sem chan struct{}
	if cfg.MaxConcurrent > 0 {
		sem = make(chan struct{}, cfg.MaxConcurrent)
	}
	return &retryTransport{
		base: base,
		cfg:  cfg,
		sem:  sem,
	}
}

// wrapMassiveClientWithRetry injects retryTransport into an existing *rest.Client
// so all Massive API calls automatically share exponential backoff and concurrency limiting.
func wrapMassiveClientWithRetry(c *rest.Client, cfg RetryConfig) *rest.Client {
	if c == nil || c.ClientWithResponses == nil {
		return c
	}
	genClient, ok := c.ClientWithResponses.ClientInterface.(*gen.Client)
	if !ok || genClient == nil {
		return c
	}
	var baseTransport http.RoundTripper
	var timeout time.Duration
	if hc, ok := genClient.Client.(*http.Client); ok && hc != nil {
		baseTransport = hc.Transport
		timeout = hc.Timeout
	}
	genClient.Client = &http.Client{
		Transport: newRetryTransport(baseTransport, cfg),
		Timeout:   timeout,
	}
	return c
}

func (t *retryTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	ctx := req.Context()

	if t.sem != nil {
		select {
		case t.sem <- struct{}{}:
			defer func() { <-t.sem }()
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}

	for attempt := 0; attempt <= t.cfg.MaxRetries; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		attemptReq := req
		if attempt > 0 {
			attemptReq = req.Clone(ctx)
			if req.GetBody != nil {
				body, err := req.GetBody()
				if err != nil {
					return nil, err
				}
				attemptReq.Body = body
			}
		}

		resp, err := t.base.RoundTrip(attemptReq)
		retryable := false
		if err != nil {
			if ctx.Err() == nil {
				retryable = true
			}
		} else if isRetryableStatus(resp.StatusCode) {
			retryable = true
		}

		if !retryable || attempt == t.cfg.MaxRetries {
			return resp, err
		}

		delay := t.computeDelay(attempt, resp)
		t.logRetry(req, resp, err, delay, attempt+1)

		if resp != nil && resp.Body != nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
		}

		timer := time.NewTimer(delay)
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		}
	}

	return nil, fmt.Errorf("unreachable retry state")
}

func isRetryableStatus(code int) bool {
	switch code {
	case http.StatusTooManyRequests,
		http.StatusInternalServerError,
		http.StatusBadGateway,
		http.StatusServiceUnavailable,
		http.StatusGatewayTimeout:
		return true
	default:
		return false
	}
}

func (t *retryTransport) computeDelay(attempt int, resp *http.Response) time.Duration {
	if resp != nil {
		if ra, ok := parseRetryAfter(resp.Header.Get("Retry-After"), time.Now()); ok && ra > 0 {
			capDelay := t.cfg.MaxDelay
			if capDelay < 30*time.Second {
				capDelay = 30 * time.Second
			}
			if ra > capDelay {
				ra = capDelay
			}
			return ra
		}
	}

	exp := float64(t.cfg.BaseDelay) * math.Pow(2, float64(attempt))
	if exp > float64(t.cfg.MaxDelay) {
		exp = float64(t.cfg.MaxDelay)
	}
	// Apply +/- 20% jitter
	jitterFactor := 0.8 + 0.4*rand.Float64()
	delay := time.Duration(exp * jitterFactor)
	if delay > t.cfg.MaxDelay {
		delay = t.cfg.MaxDelay
	}
	if delay < 0 {
		delay = 0
	}
	return delay
}

func parseRetryAfter(header string, now time.Time) (time.Duration, bool) {
	trimmed := strings.TrimSpace(header)
	if trimmed == "" {
		return 0, false
	}
	if secs, err := strconv.Atoi(trimmed); err == nil {
		if secs <= 0 {
			return 0, false
		}
		return time.Duration(secs) * time.Second, true
	}
	if when, err := http.ParseTime(trimmed); err == nil {
		d := when.Sub(now)
		if d <= 0 {
			return 0, false
		}
		return d, true
	}
	return 0, false
}

func (t *retryTransport) logRetry(req *http.Request, resp *http.Response, err error, delay time.Duration, attemptNum int) {
	if !t.cfg.Verbose && t.cfg.Logf == nil {
		return
	}
	path := ""
	if req != nil && req.URL != nil {
		path = req.URL.Path
	}
	var reason string
	if err != nil {
		reason = fmt.Sprintf("error (%v)", err)
	} else if resp != nil {
		reason = fmt.Sprintf("HTTP %d", resp.StatusCode)
	}
	msg := "[massive] %s on %s, retrying in %s (attempt %d/%d)\n"
	if t.cfg.Logf != nil {
		t.cfg.Logf(msg, reason, path, delay.Round(time.Millisecond), attemptNum, t.cfg.MaxRetries)
		return
	}
	fmt.Fprintf(os.Stderr, msg, reason, path, delay.Round(time.Millisecond), attemptNum, t.cfg.MaxRetries)
}
