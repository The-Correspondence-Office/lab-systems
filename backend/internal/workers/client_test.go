package workers

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func fakeWorker(t *testing.T) (*Client, *[]string) {
	t.Helper()
	var seen []string
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"ready":true,"busy":true}`)
	})
	mux.HandleFunc("GET /availability", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"mock.image":null,"mock.video":"no model"}`)
	})
	mux.HandleFunc("POST /jobs", func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		seen = append(seen, string(raw))
		var body struct{ ID int64 }
		json.Unmarshal(raw, &body)
		switch body.ID {
		case 1:
			w.WriteHeader(202)
		case 2:
			w.WriteHeader(409)
			io.WriteString(w, `{"error":"busy"}`)
		default:
			w.WriteHeader(400)
			io.WriteString(w, `{"error":"steps must be 4 to 8"}`)
		}
	})
	mux.HandleFunc("GET /jobs/{id}", func(w http.ResponseWriter, r *http.Request) {
		if r.PathValue("id") != "1" {
			w.WriteHeader(404)
			io.WriteString(w, `{"error":"unknown job"}`)
			return
		}
		io.WriteString(w, `{"state":"done","progress":{"step":4,"total":4,"stage":"sampling"},"outputs":[{"file":"out/a.png"}],"meta":{"seed":3},"error":null}`)
	})
	mux.HandleFunc("POST /jobs/{id}/cancel", func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, "cancel "+r.PathValue("id"))
		io.WriteString(w, `{}`)
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return New(srv.URL), &seen
}

func TestClient(t *testing.T) {
	c, seen := fakeWorker(t)
	ctx := context.Background()
	if h, err := c.Health(ctx); err != nil || !h.Ready || !h.Busy {
		t.Fatalf("health %+v %v", h, err)
	}
	if a, err := c.Availability(ctx); err != nil || a["mock.image"] != nil || *a["mock.video"] != "no model" {
		t.Fatalf("availability %v %v", a, err)
	}
	sub := Submission{ID: 1, Kind: "mock.image", Params: json.RawMessage(`{"seed":3}`),
		Inputs: map[string][]InputFile{"image": {{File: "in/image-0.png", Media: "image", Data: json.RawMessage(`{"role":"style"}`)}}}}
	if err := c.Submit(ctx, sub); err != nil {
		t.Fatal(err)
	}
	if want := `{"id":1,"kind":"mock.image","params":{"seed":3},"inputs":{"image":[{"file":"in/image-0.png","media":"image","role":"style"}]}}`; (*seen)[0] != want {
		t.Fatalf("submitted %s\nwant      %s", (*seen)[0], want)
	}
	sub.ID = 2
	if err := c.Submit(ctx, sub); !errors.Is(err, ErrBusy) {
		t.Fatalf("busy: %v", err)
	}
	sub.ID = 3
	var rejected RejectedError
	if err := c.Submit(ctx, sub); !errors.As(err, &rejected) || rejected.Message != "steps must be 4 to 8" {
		t.Fatalf("rejected: %v", err)
	}
	st, err := c.Status(ctx, 1)
	if err != nil || st.State != "done" || st.Outputs[0].File != "out/a.png" || string(st.Meta) != `{"seed":3}` || st.Progress.Step != 4 {
		t.Fatalf("status %+v %v", st, err)
	}
	if _, err := c.Status(ctx, 9); !errors.Is(err, ErrUnknownJob) {
		t.Fatalf("unknown job: %v", err)
	}
	if err := c.Cancel(ctx, 1); err != nil || (*seen)[len(*seen)-1] != "cancel 1" {
		t.Fatalf("cancel %v %v", err, *seen)
	}
}

func TestClientReportsUnreachableWorkers(t *testing.T) {
	c := New("http://127.0.0.1:1")
	if _, err := c.Health(context.Background()); err == nil {
		t.Fatal("no error for an unreachable worker")
	}
}
