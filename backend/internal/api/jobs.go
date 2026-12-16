package api

import (
	"cmp"
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"slices"
	"strings"

	"labd/internal/kinds"
	"labd/internal/store"
)

func (s *Server) jobRoutes() {
	s.mux.HandleFunc("GET /api/kinds", s.listKinds)
	s.mux.HandleFunc("GET /api/kinds/{kind}/prompt-guide", s.promptGuide)
	s.mux.HandleFunc("POST /api/jobs", s.queueJobs)
	s.mux.HandleFunc("GET /api/jobs", s.listJobs)
	s.mux.HandleFunc("GET /api/jobs/{id}", s.getJob)
	s.mux.HandleFunc("DELETE /api/jobs/{id}", s.cancelJob)
	s.mux.HandleFunc("POST /api/jobs/{id}/move", s.moveJob)
	s.mux.HandleFunc("POST /api/jobs/{id}/retry", s.retryJob)
	s.mux.HandleFunc("POST /api/jobs/retry", s.retryJobs)
	s.mux.HandleFunc("GET /api/scheduler", s.getScheduler)
	s.mux.HandleFunc("PUT /api/scheduler", s.putScheduler)
}

func (s *Server) listKinds(w http.ResponseWriter, r *http.Request) {
	type kindView struct {
		kinds.Kind
		PromptGuide string  `json:"prompt_guide,omitempty"`
		Available   bool    `json:"available"`
		Reason      *string `json:"reason"` // why it cannot run; null if it can (or was not checked yet)
	}
	var available map[string]*string
	if s.queue != nil {
		available = s.queue.Availability()
	}
	out := []kindView{}
	for _, k := range s.kinds.All() {
		reason := available[k.ID]
		out = append(out, kindView{Kind: k, PromptGuide: guidePath(k), Available: reason == nil, Reason: reason})
	}
	writeJSON(w, http.StatusOK, map[string]any{"kinds": out})
}

// randomSeed returns a seed in [0, 2^31 - 1], the range every worker accepts.
func randomSeed() int64 {
	var b [8]byte
	rand.Read(b[:])
	return int64(binary.LittleEndian.Uint64(b[:]) & 0x7FFFFFFF)
}

type jobRequest struct {
	Kind   string                       `json:"kind"`
	Params json.RawMessage              `json:"params"`
	Inputs map[string][]json.RawMessage `json:"inputs"`
	Count  int                          `json:"count"`
}

func (s *Server) queueJobs(w http.ResponseWriter, r *http.Request) {
	var req jobRequest
	if !readJSON(w, r, &req) {
		return
	}
	if isTrainingKind(req.Kind) {
		writeError(w, http.StatusBadRequest, "use /api/training/datasets/{id}/train or /api/training/runs/{job}/resume for training")
		return
	}
	k, ok := s.kinds.Kind(req.Kind)
	if !ok {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("unknown kind %q", req.Kind))
		return
	}
	inputs, err := s.parseInputs(r.Context(), k, req.Inputs)
	if err != nil {
		fail(w, err)
		return
	}
	if req.Params == nil {
		req.Params = json.RawMessage(`{}`)
	}
	if req.Count == 0 {
		req.Count = 1
	}
	params, err := s.kinds.Prepare(k.ID, req.Params, req.Count, randomSeed)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := s.checkLoRAs(r.Context(), params[0]); err != nil {
		fail(w, err)
		return
	}
	jobs := make([]store.Job, len(params))
	for i, p := range params {
		jobs[i] = store.Job{Kind: k.ID, Worker: k.Worker, Params: p, State: "queued", Owner: currentUser(r).ID}
	}
	ids, err := s.lib.Store.AddJobs(r.Context(), jobs, inputs)
	if err != nil {
		fail(w, err)
		return
	}
	if s.queue != nil {
		s.queue.Wake()
	}
	s.publish("job", ids...)
	writeJSON(w, http.StatusCreated, map[string]any{"jobs": ids})
}

// parseInputs turns {"field": [{"item": 3, ...data} | {"job": 4, "output": 0, ...data}]} into store inputs
// and checks them against the kind's input slots.
func (s *Server) parseInputs(ctx context.Context, k kinds.Kind, raw map[string][]json.RawMessage) ([]store.Input, error) {
	var inputs []store.Input
	entries := map[string][]kinds.Entry{}
	for field, list := range raw {
		for pos, entry := range list {
			in, e, err := s.parseInput(ctx, entry)
			if err != nil {
				return nil, badRequest(fmt.Sprintf("input %s %d: %v", field, pos, err))
			}
			in.Field, in.Position = field, pos
			inputs = append(inputs, in)
			entries[field] = append(entries[field], e)
		}
	}
	if err := kinds.CheckInputs(k, entries); err != nil {
		return nil, badRequest(err.Error())
	}
	slices.SortFunc(inputs, func(a, b store.Input) int { // stable order, independent of map iteration
		return cmp.Or(strings.Compare(a.Field, b.Field), a.Position-b.Position)
	})
	return inputs, nil
}

func (s *Server) parseInput(ctx context.Context, raw json.RawMessage) (store.Input, kinds.Entry, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil || fields == nil {
		return store.Input{}, kinds.Entry{}, errors.New("must be an object")
	}
	take := func(name string) (int64, bool, error) {
		v, ok := fields[name]
		if !ok {
			return 0, false, nil
		}
		delete(fields, name)
		var n int64
		if err := json.Unmarshal(v, &n); err != nil {
			return 0, true, fmt.Errorf("%s must be an integer", name)
		}
		return n, true, nil
	}
	itemID, hasItem, err1 := take("item")
	jobID, hasJob, err2 := take("job")
	output, hasOutput, err3 := take("output")
	if err := errors.Join(err1, err2, err3); err != nil {
		return store.Input{}, kinds.Entry{}, err
	}
	if hasItem && hasOutput {
		return store.Input{}, kinds.Entry{}, errors.New("output belongs to a job input, not an item")
	}
	var role string
	if raw, ok := fields["role"]; ok {
		if json.Unmarshal(raw, &role) != nil || role == "" {
			return store.Input{}, kinds.Entry{}, errors.New("role must be a text")
		}
	}
	var in store.Input
	if len(fields) > 0 {
		in.Data, _ = json.Marshal(fields)
	}
	switch {
	case hasItem == hasJob:
		return in, kinds.Entry{}, errors.New("needs either item or job")
	case hasItem:
		item, err := s.lib.Store.Item(ctx, itemID)
		if err = owned(ctx, err, item.Owner); err != nil {
			return in, kinds.Entry{}, fmt.Errorf("item %d: %w", itemID, err)
		}
		in.ItemID = &item.ID
		return in, kinds.Entry{Media: item.Media, SourceKind: item.Kind, Role: role}, nil
	}
	if output < 0 {
		return in, kinds.Entry{}, errors.New("output must be 0 or more")
	}
	source, err := s.lib.Store.Job(ctx, jobID)
	if err = owned(ctx, err, source.Owner); err != nil {
		return in, kinds.Entry{}, fmt.Errorf("job %d: %w", jobID, err)
	}
	if source.State != "done" && !slices.Contains(store.ActiveStates, source.State) {
		return in, kinds.Entry{}, fmt.Errorf("job %d %s", jobID, source.State)
	}
	sourceKind, ok := s.kinds.Kind(source.Kind)
	if !ok {
		return in, kinds.Entry{}, fmt.Errorf("job %d has an unknown kind", jobID)
	}
	if sourceKind.Output == "scene" && output != 0 {
		return in, kinds.Entry{}, errors.New("scene jobs have only output 0")
	}
	if source.State == "done" && sourceKind.Output == "scene" {
		if _, err := s.lib.Store.Output(ctx, jobID, 0); err != nil {
			return in, kinds.Entry{}, fmt.Errorf("job %d: %w", jobID, err)
		}
	}
	in.SourceJob, in.SourceOutput = &source.ID, int(output)
	return in, kinds.Entry{Media: sourceKind.Output, SourceKind: source.Kind, Role: role}, nil
}

// otherJob is what the shared queue shows of another user's job.
type otherJob struct {
	ID       int64           `json:"id"`
	Kind     string          `json:"kind"`
	State    string          `json:"state"`
	Created  int64           `json:"created"`
	Started  *int64          `json:"started"`
	Progress json.RawMessage `json:"progress,omitempty"`
	Other    bool            `json:"other"`
}

// listJobs returns every active job, other users' ones anonymized, and the user's recent finished jobs.
func (s *Server) listJobs(w http.ResponseWriter, r *http.Request) {
	user := currentUser(r).ID
	jobs, err := s.lib.Store.Jobs(r.Context(), user, 50)
	if err != nil {
		fail(w, err)
		return
	}
	out := make([]any, len(jobs))
	for i, j := range jobs {
		out[i] = j
		if j.Owner != user {
			var p struct {
				Step  int     `json:"step"`
				Total int     `json:"total"`
				Stage *string `json:"stage"`
			}
			var progress json.RawMessage
			if json.Unmarshal(j.Progress, &p) == nil && j.Progress != nil {
				progress, _ = json.Marshal(p) // only the counters: a stage text is generic, but nothing else gets through
			}
			out[i] = otherJob{j.ID, j.Kind, j.State, j.Created, j.Started, progress, true}
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"jobs": out})
}

// ownJob loads the job named in the path if the user owns it, or with orAdmin if the user is an admin.
// It answers the client itself on failure; another user's job is not found.
func (s *Server) ownJob(w http.ResponseWriter, r *http.Request, orAdmin bool) (store.Job, bool) {
	id, ok := s.jobID(w, r)
	if !ok {
		return store.Job{}, false
	}
	job, err := s.lib.Store.Job(r.Context(), id)
	if !(orAdmin && currentUser(r).Admin) {
		err = owned(r.Context(), err, job.Owner)
	}
	return job, !jobError(w, err)
}

// jobError answers for the store errors of job operations; it reports whether err was one.
func jobError(w http.ResponseWriter, err error) bool {
	switch {
	case err == nil:
		return false
	case errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, "job not found")
	case errors.Is(err, store.ErrState):
		writeError(w, http.StatusConflict, "the job is not in a state that allows this")
	case errors.Is(err, store.ErrGone):
		writeError(w, http.StatusConflict, err.Error())
	default:
		fail(w, err)
	}
	return true
}

func (s *Server) jobID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, ok := pathID(r, "id")
	if !ok {
		writeError(w, http.StatusNotFound, "job not found")
	}
	return id, ok
}

func (s *Server) getJob(w http.ResponseWriter, r *http.Request) {
	job, ok := s.ownJob(w, r, false)
	if !ok {
		return
	}
	id := job.ID
	items, _, err := s.lib.Store.Items(r.Context(), store.Filter{JobID: id, Limit: 500})
	if err != nil {
		fail(w, err)
		return
	}
	slices.SortFunc(items, func(a, b store.Item) int { return a.Output - b.Output })
	writeJSON(w, http.StatusOK, struct {
		store.Job
		Outputs []itemView `json:"outputs"`
	}{job, views(items)})
}

func (s *Server) cancelJob(w http.ResponseWriter, r *http.Request) {
	job, ok := s.ownJob(w, r, true)
	if !ok {
		return
	}
	id := job.ID
	if s.queue == nil {
		writeError(w, http.StatusServiceUnavailable, "the scheduler is not running")
		return
	}
	err := s.queue.Cancel(r.Context(), id)
	if err != nil && !errors.Is(err, store.ErrNotFound) && !errors.Is(err, store.ErrState) {
		log.Printf("cancel job %d: %v", id, err)
		writeError(w, http.StatusBadGateway, "the worker did not accept the cancel: "+err.Error())
		return
	}
	if !jobError(w, err) {
		writeJSON(w, http.StatusOK, map[string]bool{"cancelling": true})
	}
}

// moveJob reorders the queue. Users move only their own jobs, and only in front of their own jobs
// (or to the end), so nobody jumps ahead of another user; admins move any job anywhere.
func (s *Server) moveJob(w http.ResponseWriter, r *http.Request) {
	job, ok := s.ownJob(w, r, true)
	if !ok {
		return
	}
	id := job.ID
	var body struct {
		Before *int64 `json:"before"` // null: to the end of the queue
	}
	if !readJSON(w, r, &body) {
		return
	}
	if user := currentUser(r); !user.Admin && body.Before != nil {
		if before, err := s.lib.Store.Job(r.Context(), *body.Before); err == nil && before.Owner != user.ID {
			writeError(w, http.StatusForbidden, "only admins can move a job in front of another user's job")
			return
		}
	}
	if !jobError(w, s.lib.Store.Move(r.Context(), id, body.Before)) {
		s.publish("job", id)
		writeJSON(w, http.StatusOK, map[string]bool{"moved": true})
	}
}

func (s *Server) retryJob(w http.ResponseWriter, r *http.Request) {
	job, ok := s.ownJob(w, r, false)
	if !ok {
		return
	}
	id := job.ID
	var copyID int64
	var err error
	if isTrainingKind(job.Kind) {
		copyID, err = s.retryTrainingJob(r, job)
	} else {
		copyID, err = s.lib.Store.Retry(r.Context(), id)
	}
	if jobError(w, err) {
		return
	}
	if s.queue != nil {
		s.queue.Wake()
	}
	s.publish("job", copyID)
	writeJSON(w, http.StatusCreated, map[string]int64{"id": copyID})
}

// retryJobs queues copies of finished generation jobs as one batch, so they stay one row in the app.
func (s *Server) retryJobs(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Jobs []int64 `json:"jobs"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if len(body.Jobs) < 1 || len(body.Jobs) > 64 {
		writeError(w, http.StatusBadRequest, "jobs must hold 1 to 64 job IDs")
		return
	}
	for _, id := range body.Jobs {
		job, err := s.lib.Store.Job(r.Context(), id)
		if jobError(w, owned(r.Context(), err, job.Owner)) {
			return
		}
		if isTrainingKind(job.Kind) {
			writeError(w, http.StatusBadRequest, "training jobs are retried one at a time")
			return
		}
	}
	ids, err := s.lib.Store.RetryAll(r.Context(), body.Jobs)
	if jobError(w, err) {
		return
	}
	if s.queue != nil {
		s.queue.Wake()
	}
	for _, id := range ids {
		s.publish("job", id)
	}
	writeJSON(w, http.StatusCreated, map[string]any{"jobs": ids})
}

// getScheduler tells whether the queue is paused ("free the GPU") and which worker runs.
func (s *Server) getScheduler(w http.ResponseWriter, r *http.Request) {
	if s.queue == nil {
		writeError(w, http.StatusServiceUnavailable, "the scheduler is not running")
		return
	}
	paused, worker := s.queue.State()
	var running *string
	if worker != "" {
		running = &worker
	}
	writeJSON(w, http.StatusOK, map[string]any{"paused": paused, "worker": running})
}

// putScheduler pauses the queue and frees the GPU, or resumes the queue.
func (s *Server) putScheduler(w http.ResponseWriter, r *http.Request) {
	if !requireAdmin(w, r) {
		return
	}
	var body struct {
		Paused *bool `json:"paused"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if body.Paused == nil {
		writeError(w, http.StatusBadRequest, "paused is required")
		return
	}
	if s.queue == nil {
		writeError(w, http.StatusServiceUnavailable, "the scheduler is not running")
		return
	}
	s.queue.SetPaused(*body.Paused)
	s.getScheduler(w, r)
}
