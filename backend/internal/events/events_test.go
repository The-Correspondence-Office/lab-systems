package events

import (
	"bufio"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestPublishReachesSubscribers(t *testing.T) {
	h := NewHub()
	a, cancelA := h.Subscribe()
	b, cancelB := h.Subscribe()
	defer cancelB()
	h.Publish(Event{Type: "job", ID: 3})
	for _, ch := range []<-chan Event{a, b} {
		if e := <-ch; e.Type != "job" || e.ID != 3 {
			t.Fatalf("event %+v", e)
		}
	}
	cancelA()
	h.Publish(Event{Type: "item", ID: 4})
	if e := <-b; e.ID != 4 {
		t.Fatalf("event %+v", e)
	}
	if _, open := <-a; open {
		t.Fatal("cancelled subscriber still open")
	}
}

func TestSlowSubscribersAreDropped(t *testing.T) {
	h := NewHub()
	slow, _ := h.Subscribe()
	for i := range buffer + 1 {
		h.Publish(Event{Type: "job", ID: int64(i)})
	}
	n := 0
	for range slow {
		n++
	}
	if n != buffer {
		t.Fatalf("got %d events before the drop, want %d", n, buffer)
	}
}

func TestStream(t *testing.T) {
	h := NewHub()
	srv := httptest.NewServer(http.HandlerFunc(h.ServeHTTP))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", srv.URL, nil)
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if res.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("content type %q", res.Header.Get("Content-Type"))
	}
	lines := bufio.NewScanner(res.Body)
	next := func() string { lines.Scan(); return lines.Text() }
	if first := next(); !strings.HasPrefix(first, "retry:") {
		t.Fatalf("first line %q", first)
	}
	next()
	h.Publish(Event{Type: "worker", Name: "qwen"})
	if got := next() + "|" + next(); got != `event: worker|data: {"type":"worker","name":"qwen"}` {
		t.Fatalf("event %q", got)
	}
	h.Close()
	for lines.Scan() {
	}
}

func TestOwnedEventsReachOnlyTheirOwner(t *testing.T) {
	h := NewHub()
	alice, cancelA := h.SubscribeAs(1)
	bob, cancelB := h.SubscribeAs(2)
	defer cancelA()
	defer cancelB()
	h.Publish(Event{Type: "item", ID: 7, Owner: 1})
	h.Publish(Event{Type: "job", ID: 8}) // the queue is shared
	if e := <-bob; e.Type != "job" {
		t.Fatalf("bob got %+v", e)
	}
	if e := <-alice; e.ID != 7 {
		t.Fatalf("alice got %+v", e)
	}
}
