// Package workers talks to worker processes over the worker HTTP contract.
package workers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"time"
)

var (
	ErrBusy       = errors.New("the worker is busy")
	ErrUnknownJob = errors.New("the worker does not know this job")
)

// RejectedError is a job the worker refused (bad params or inputs).
type RejectedError struct{ Message string }

func (e RejectedError) Error() string { return "rejected: " + e.Message }

type Health struct {
	Ready bool `json:"ready"`
	Busy  bool `json:"busy"`
}

// InputFile is one input entry: a file relative to the job folder plus its per-input data.
type InputFile struct {
	File  string
	Media string
	Data  json.RawMessage // object fields are merged into the entry, for example "role"
}

func (f InputFile) MarshalJSON() ([]byte, error) {
	entry := map[string]any{}
	if len(f.Data) > 0 {
		if err := json.Unmarshal(f.Data, &entry); err != nil {
			return nil, fmt.Errorf("input data must be an object: %w", err)
		}
	}
	entry["file"], entry["media"] = f.File, f.Media
	return json.Marshal(entry)
}

type Submission struct {
	ID     int64                  `json:"id"`
	Kind   string                 `json:"kind"`
	Params json.RawMessage        `json:"params"`
	Inputs map[string][]InputFile `json:"inputs"`
}

type Progress struct {
	Step  int    `json:"step"`
	Total int    `json:"total"`
	Stage string `json:"stage,omitempty"`
}

type Status struct {
	State    string    `json:"state"` // running, done, failed or cancelled
	Progress *Progress `json:"progress"`
	Outputs  []struct {
		File string `json:"file"`
	} `json:"outputs"`
	Meta  json.RawMessage `json:"meta"`
	Error string          `json:"error"`
}

// Client is the HTTP client for one worker.
type Client struct {
	base string
	http *http.Client
}

func New(base string) *Client {
	return &Client{base: base, http: &http.Client{Timeout: 30 * time.Second}}
}

// call sends a request and decodes a 2xx JSON answer into out. Other answers become *httpError.
func (c *Client) call(ctx context.Context, method, path string, body, out any) error {
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(data)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, reader)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	data, err := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	if err != nil {
		return err
	}
	if res.StatusCode/100 != 2 {
		var e struct {
			Error string `json:"error"`
		}
		json.Unmarshal(data, &e)
		return &httpError{status: res.StatusCode, message: e.Error}
	}
	if out == nil {
		return nil
	}
	return json.Unmarshal(data, out)
}

type httpError struct {
	status  int
	message string
}

func (e *httpError) Error() string { return fmt.Sprintf("worker answered %d: %s", e.status, e.message) }

func statusOf(err error) int {
	var h *httpError
	if errors.As(err, &h) {
		return h.status
	}
	return 0
}

func (c *Client) Health(ctx context.Context) (Health, error) {
	var h Health
	return h, c.call(ctx, http.MethodGet, "/health", nil, &h)
}

// Availability maps each kind to nil (can run) or a reason why it cannot.
func (c *Client) Availability(ctx context.Context) (map[string]*string, error) {
	a := map[string]*string{}
	return a, c.call(ctx, http.MethodGet, "/availability", nil, &a)
}

func (c *Client) Submit(ctx context.Context, s Submission) error {
	err := c.call(ctx, http.MethodPost, "/jobs", s, nil)
	switch statusOf(err) {
	case http.StatusConflict:
		return ErrBusy
	case http.StatusBadRequest:
		return RejectedError{Message: err.(*httpError).message}
	}
	return err
}

func (c *Client) Status(ctx context.Context, id int64) (Status, error) {
	var s Status
	err := c.call(ctx, http.MethodGet, "/jobs/"+strconv.FormatInt(id, 10), nil, &s)
	if statusOf(err) == http.StatusNotFound {
		return s, ErrUnknownJob
	}
	return s, err
}

func (c *Client) Cancel(ctx context.Context, id int64) error {
	err := c.call(ctx, http.MethodPost, "/jobs/"+strconv.FormatInt(id, 10)+"/cancel", nil, nil)
	if statusOf(err) == http.StatusNotFound {
		return ErrUnknownJob
	}
	return err
}
