// Package api is the HTTP API of labd for the frontend.
package api

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"mime"
	"net"
	"net/http"
	"strconv"
	"strings"

	"labd/internal/enhancer"
	"labd/internal/events"
	"labd/internal/kinds"
	"labd/internal/library"
)

const maxJSONBytes = 64 << 10

// Queue is what the API needs from the scheduler.
type Queue interface {
	Wake()
	Cancel(ctx context.Context, id int64) error
	Availability() map[string]*string
	SetPaused(paused bool)
	State() (paused bool, worker string)
}

type Options struct {
	Events *events.Hub // optional; nil: no event stream
	Lib    *library.Library
	Kinds  *kinds.Registry
	Queue  Queue
	Hosts  []string // DNS names the lab is reached by (for example lab.example); IPs and localhost always work

	LocalCaptions *enhancer.LocalCaptions
	Enhancer      *enhancer.Client // optional: remote prompt enhancer
	Settings      *enhancer.Store
	Web           http.Handler // optional: the frontend, for every path that is not part of the API
}

type Server struct {
	localCaptions *enhancer.LocalCaptions
	enhancer      *enhancer.Client
	settings      *enhancer.Store
	events        *events.Hub
	lib           *library.Library
	kinds         *kinds.Registry
	queue         Queue
	mux           *http.ServeMux
	hosts         map[string]bool
}

func New(o Options) *Server {
	s := &Server{localCaptions: o.LocalCaptions, enhancer: o.Enhancer, settings: o.Settings, events: o.Events, lib: o.Lib, kinds: o.Kinds, queue: o.Queue, mux: http.NewServeMux(), hosts: map[string]bool{"localhost": true}}
	if s.kinds == nil {
		s.kinds, _ = kinds.Load(nil)
	}
	for _, h := range o.Hosts {
		s.hosts[strings.ToLower(h)] = true
	}
	s.authRoutes()
	s.itemRoutes()
	s.jobRoutes()
	s.studioRoutes()
	s.trainingRoutes()
	s.docRoutes()
	if s.enhancer != nil && s.settings != nil {
		s.enhanceRoutes()
	}
	// Everything else: JSON 404 inside /api/, otherwise the frontend (its routes work on reload).
	s.mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/") || strings.HasPrefix(r.URL.Path, "/media/") || o.Web == nil:
			writeError(w, http.StatusNotFound, "not found")
		case r.Method != http.MethodGet && r.Method != http.MethodHead:
			w.Header().Set("Allow", "GET, HEAD")
			writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		default:
			o.Web.ServeHTTP(w, r)
		}
	})
	if s.events != nil {
		s.mux.HandleFunc("GET /api/events", func(w http.ResponseWriter, r *http.Request) {
			s.events.Stream(w, r, currentUser(r).ID)
		})
	}
	return s
}

// publish tells event stream clients what changed (ID 0: several items). Jobs go to everyone,
// because the queue is shared; items only to their owner.
func (s *Server) publish(kind string, ids ...int64) { s.publishTo(0, kind, ids...) }

func (s *Server) publishTo(owner int64, kind string, ids ...int64) {
	if s.events == nil {
		return
	}
	if len(ids) == 0 {
		ids = []int64{0}
	}
	for _, id := range ids {
		s.events.Publish(events.Event{Type: kind, ID: id, Owner: owner})
	}
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !s.allowedHost(r.Host) {
		// A foreign name means DNS rebinding: a page on another site that resolves to this machine.
		writeError(w, http.StatusMisdirectedRequest, "unknown host name; add it with -hosts")
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead && !sameOrigin(r) {
		writeError(w, http.StatusForbidden, "cross-origin requests are not allowed")
		return
	}
	r, ok := s.withUser(w, r)
	if !ok {
		return
	}
	s.mux.ServeHTTP(w, r)
}

func (s *Server) allowedHost(hostport string) bool {
	host := hostport
	if h, _, err := net.SplitHostPort(hostport); err == nil {
		host = h
	}
	host = strings.Trim(host, "[]")
	return net.ParseIP(host) != nil || s.hosts[strings.ToLower(host)]
}

// sameOrigin allows requests without an Origin header (curl, scripts) and same-origin browser requests.
func sameOrigin(r *http.Request) bool {
	origin := r.Header.Get("Origin")
	return origin == "" || origin == "http://"+r.Host || origin == "https://"+r.Host
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		log.Printf("write response: %v", err)
	}
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}

// errBadRequest marks client errors from request parsing.
type errBadRequest struct{ msg string }

func (e errBadRequest) Error() string { return e.msg }

func badRequest(msg string) error { return errBadRequest{msg} }

// readJSON decodes a small JSON body into v. It answers the client itself on failure.
func readJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	if media, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); media != "application/json" {
		writeError(w, http.StatusUnsupportedMediaType, "Content-Type must be application/json")
		return false
	}
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxJSONBytes))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(v); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return false
	}
	if decoder.More() {
		writeError(w, http.StatusBadRequest, "invalid JSON body: unexpected data after the object")
		return false
	}
	return true
}

// positiveInt parses a decimal number > 0 (digits only: no sign, no spaces).
func positiveInt(raw string) (int64, bool) {
	if raw == "" || strings.TrimLeft(raw, "0123456789") != "" {
		return 0, false
	}
	n, err := strconv.ParseInt(raw, 10, 64)
	return n, err == nil && n > 0
}

func pathID(r *http.Request, name string) (int64, bool) { return positiveInt(r.PathValue(name)) }

// fail maps an error to a response: client errors as 400, everything else as 500.
func fail(w http.ResponseWriter, err error) {
	var bad errBadRequest
	if errors.As(err, &bad) {
		writeError(w, http.StatusBadRequest, bad.msg)
		return
	}
	log.Printf("internal error: %v", err)
	writeError(w, http.StatusInternalServerError, "internal error")
}
