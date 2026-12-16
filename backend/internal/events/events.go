// Package events sends change notices to browsers as server-sent events.
// A notice only says what changed; the browser fetches the details itself.
package events

import (
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"
)

const (
	buffer    = 64
	heartbeat = 25 * time.Second
)

type Event struct {
	Type  string `json:"type"` // job, item, worker or settings
	ID    int64  `json:"id,omitempty"`
	Name  string `json:"name,omitempty"`
	Owner int64  `json:"-"` // only this user's streams get it; 0: everyone (the queue is shared)
}

type Hub struct {
	mu     sync.Mutex
	subs   map[chan Event]int64 // the subscriber's user; 0 gets everything
	closed bool
}

func NewHub() *Hub { return &Hub{subs: map[chan Event]int64{}} }

// Subscribe returns a channel of all events and a function that ends the subscription.
// The channel closes when the subscriber falls behind or the hub closes.
func (h *Hub) Subscribe() (<-chan Event, func()) { return h.SubscribeAs(0) }

// SubscribeAs is Subscribe for one user: it skips events owned by other users.
func (h *Hub) SubscribeAs(user int64) (<-chan Event, func()) {
	h.mu.Lock()
	defer h.mu.Unlock()
	ch := make(chan Event, buffer)
	if h.closed {
		close(ch)
		return ch, func() {}
	}
	h.subs[ch] = user
	return ch, func() { h.drop(ch) }
}

func (h *Hub) drop(ch chan Event) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if _, ok := h.subs[ch]; ok {
		delete(h.subs, ch)
		close(ch)
	}
}

// Publish never blocks: a subscriber with a full buffer is dropped. Its browser
// reconnects and reloads everything, which is cheaper than an unbounded queue.
func (h *Hub) Publish(e Event) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for ch, user := range h.subs {
		if e.Owner != 0 && user != 0 && e.Owner != user {
			continue
		}
		select {
		case ch <- e:
		default:
			delete(h.subs, ch)
			close(ch)
		}
	}
}

// Close ends every stream, for example on shutdown.
func (h *Hub) Close() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closed = true
	for ch := range h.subs {
		delete(h.subs, ch)
		close(ch)
	}
}

// ServeHTTP streams all events until the client leaves or the hub closes.
func (h *Hub) ServeHTTP(w http.ResponseWriter, r *http.Request) { h.Stream(w, r, 0) }

// Stream streams the events for user until the client leaves or the hub closes.
func (h *Hub) Stream(w http.ResponseWriter, r *http.Request, user int64) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming is not supported", http.StatusInternalServerError)
		return
	}
	events, cancel := h.SubscribeAs(user)
	defer cancel()
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-store")
	fmt.Fprint(w, "retry: 2000\n\n") // reconnect quickly after a restart
	flusher.Flush()
	tick := time.NewTicker(heartbeat)
	defer tick.Stop()
	for {
		select {
		case <-r.Context().Done():
			return
		case <-tick.C:
			fmt.Fprint(w, ": keep-alive\n\n")
		case e, open := <-events:
			if !open {
				return
			}
			data, _ := json.Marshal(e)
			fmt.Fprintf(w, "event: %s\ndata: %s\n\n", e.Type, data)
		}
		flusher.Flush()
	}
}
