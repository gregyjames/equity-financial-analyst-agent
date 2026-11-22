package main

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/massive-com/client-go/v3/rest"
	"github.com/massive-com/client-go/v3/rest/gen"
)

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func makeResp(status int, body string, headers map[string]string) *http.Response {
	h := make(http.Header)
	for k, v := range headers {
		h.Set(k, v)
	}
	return &http.Response{
		StatusCode: status,
		Header:     h,
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestRetryTransport_429ThenSuccess(t *testing.T) {
	var attempts atomic.Int32
	base := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		n := attempts.Add(1)
		if n <= 2 {
			return makeResp(http.StatusTooManyRequests, `{"error":"rate limited"}`, nil), nil
		}
		return makeResp(http.StatusOK, `{"status":"ok"}`, nil), nil
	})

	client := &http.Client{
		Transport: newRetryTransport(base, RetryConfig{
			MaxRetries:    4,
			BaseDelay:     5 * time.Millisecond,
			MaxDelay:      20 * time.Millisecond,
			MaxConcurrent: 2,
		}),
	}

	resp, err := client.Get("https://api.massive.com/v2/aggs/ticker/AAPL")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", resp.StatusCode)
	}
	if got := attempts.Load(); got != 3 {
		t.Fatalf("expected 3 attempts, got %d", got)
	}
}

func TestRetryTransport_RespectsRetryAfter(t *testing.T) {
	var attempts atomic.Int32
	base := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		if attempts.Add(1) == 1 {
			return makeResp(http.StatusTooManyRequests, "", map[string]string{"Retry-After": "1"}), nil
		}
		return makeResp(http.StatusOK, `{"ok":true}`, nil), nil
	})

	client := &http.Client{
		Transport: newRetryTransport(base, RetryConfig{
			MaxRetries: 2,
			BaseDelay:  5 * time.Millisecond,
			MaxDelay:   2 * time.Second,
		}),
	}

	start := time.Now()
	resp, err := client.Get("https://api.massive.com/v3/reference/tickers/NVDA")
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", resp.StatusCode)
	}
	if elapsed < 900*time.Millisecond {
		t.Fatalf("expected Retry-After of ~1s to be respected, elapsed=%s", elapsed)
	}
}

func TestRetryTransport_NonRetryableFastFail(t *testing.T) {
	for _, code := range []int{http.StatusBadRequest, http.StatusUnauthorized, http.StatusForbidden} {
		var attempts atomic.Int32
		base := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			attempts.Add(1)
			return makeResp(code, `{"error":"denied"}`, nil), nil
		})

		client := &http.Client{
			Transport: newRetryTransport(base, RetryConfig{
				MaxRetries: 4,
				BaseDelay:  5 * time.Millisecond,
				MaxDelay:   20 * time.Millisecond,
			}),
		}

		resp, err := client.Get("https://api.massive.com/test")
		if err != nil {
			t.Fatalf("status %d: unexpected error: %v", code, err)
		}
		resp.Body.Close()

		if resp.StatusCode != code {
			t.Fatalf("expected status %d, got %d", code, resp.StatusCode)
		}
		if got := attempts.Load(); got != 1 {
			t.Fatalf("status %d: expected 1 attempt (fast-fail), got %d", code, got)
		}
	}
}

func TestRetryTransport_ExhaustsRetriesReturns429(t *testing.T) {
	var attempts atomic.Int32
	base := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		attempts.Add(1)
		return makeResp(http.StatusTooManyRequests, `{"error":"still limited"}`, nil), nil
	})

	client := &http.Client{
		Transport: newRetryTransport(base, RetryConfig{
			MaxRetries: 2,
			BaseDelay:  5 * time.Millisecond,
			MaxDelay:   10 * time.Millisecond,
		}),
	}

	resp, err := client.Get("https://api.massive.com/v2/aggs")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("expected final 429, got %d", resp.StatusCode)
	}
	if string(body) != `{"error":"still limited"}` {
		t.Fatalf("unexpected final body: %q", string(body))
	}
	if got := attempts.Load(); got != 3 {
		t.Fatalf("expected 3 total attempts (1 initial + 2 retries), got %d", got)
	}
}

func TestRetryTransport_ContextCancellationAbortsBackoff(t *testing.T) {
	var attempts atomic.Int32
	base := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		attempts.Add(1)
		return makeResp(http.StatusTooManyRequests, "", nil), nil
	})

	client := &http.Client{
		Transport: newRetryTransport(base, RetryConfig{
			MaxRetries: 4,
			BaseDelay:  5 * time.Second,
			MaxDelay:   10 * time.Second,
		}),
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()

	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "https://api.massive.com/test", nil)
	start := time.Now()
	_, err := client.Do(req)
	elapsed := time.Since(start)

	if err == nil {
		t.Fatal("expected context error, got nil")
	}
	if elapsed > 500*time.Millisecond {
		t.Fatalf("expected immediate abort on context cancel, took %s", elapsed)
	}
}

func TestRetryTransport_ConcurrencySemaphore(t *testing.T) {
	var inFlight atomic.Int32
	var maxSeen atomic.Int32
	base := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		cur := inFlight.Add(1)
		for {
			prev := maxSeen.Load()
			if cur <= prev || maxSeen.CompareAndSwap(prev, cur) {
				break
			}
		}
		time.Sleep(25 * time.Millisecond)
		inFlight.Add(-1)
		return makeResp(http.StatusOK, `{"ok":true}`, nil), nil
	})

	client := &http.Client{
		Transport: newRetryTransport(base, RetryConfig{
			MaxRetries:    2,
			BaseDelay:     5 * time.Millisecond,
			MaxDelay:      10 * time.Millisecond,
			MaxConcurrent: 2,
		}),
	}

	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := client.Get("https://api.massive.com/test")
			if err != nil {
				t.Errorf("request failed: %v", err)
				return
			}
			resp.Body.Close()
		}()
	}
	wg.Wait()

	if got := maxSeen.Load(); got > 2 {
		t.Fatalf("expected max concurrent in-flight <= 2, got %d", got)
	}
}

func TestRetryTransport_SharedGlobalCooldown(t *testing.T) {
	var first429At atomic.Int64
	var secondReqAt atomic.Int64
	var reqACount atomic.Int32

	base := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		if strings.Contains(r.URL.Path, "/reqA") {
			if reqACount.Add(1) == 1 {
				first429At.Store(time.Now().UnixNano())
				return makeResp(http.StatusTooManyRequests, `{"error":"rate limited"}`, nil), nil
			}
			return makeResp(http.StatusOK, `{"ok":"A"}`, nil), nil
		}
		secondReqAt.CompareAndSwap(0, time.Now().UnixNano())
		return makeResp(http.StatusOK, `{"ok":"B"}`, nil), nil
	})

	client := &http.Client{
		Transport: newRetryTransport(base, RetryConfig{
			MaxRetries:    2,
			BaseDelay:     120 * time.Millisecond,
			MaxDelay:      200 * time.Millisecond,
			MaxConcurrent: 2,
			MinInterval:   5 * time.Millisecond,
		}),
	}

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		resp, err := client.Get("https://api.massive.com/reqA")
		if err != nil {
			t.Errorf("reqA failed: %v", err)
			return
		}
		resp.Body.Close()
	}()

	// Wait until reqA receives 429 and sets the shared cooldown
	deadline := time.Now().Add(500 * time.Millisecond)
	for first429At.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(2 * time.Millisecond)
	}
	if first429At.Load() == 0 {
		t.Fatal("reqA never hit 429")
	}

	// Small pause so cooldown is active when reqB starts
	time.Sleep(10 * time.Millisecond)
	respB, err := client.Get("https://api.massive.com/reqB")
	if err != nil {
		t.Fatalf("reqB failed: %v", err)
	}
	respB.Body.Close()
	wg.Wait()

	gap := time.Duration(secondReqAt.Load() - first429At.Load())
	// BaseDelay 120ms * min jitter 0.8 = 96ms minimum cooldown
	if gap < 80*time.Millisecond {
		t.Fatalf("expected reqB to wait for shared cooldown (>=80ms), but hit server after %s", gap)
	}
}

func TestWrapMassiveClientWithRetry_InstallsTransport(t *testing.T) {
	c := wrapMassiveClientWithRetry(rest.NewWithOptions("test-key"), DefaultRetryConfig(false))
	genClient, ok := c.ClientWithResponses.ClientInterface.(*gen.Client)
	if !ok || genClient == nil {
		t.Fatalf("expected *gen.Client, got %T", c.ClientWithResponses.ClientInterface)
	}
	hc, ok := genClient.Client.(*http.Client)
	if !ok || hc == nil {
		t.Fatalf("expected *http.Client, got %T", genClient.Client)
	}
	rt, ok := hc.Transport.(*retryTransport)
	if !ok || rt == nil {
		t.Fatalf("expected *retryTransport installed on gen.Client, got %T", hc.Transport)
	}
	if rt.cfg.MaxRetries != 6 || rt.cfg.BaseDelay != 2*time.Second || rt.cfg.MaxDelay != 32*time.Second {
		t.Fatalf("unexpected retry config: %+v", rt.cfg)
	}
}
