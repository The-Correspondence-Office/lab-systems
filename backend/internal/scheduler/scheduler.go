// Package scheduler runs queued jobs on workers: one worker and one job at a time.
package scheduler

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"time"

	"labd/internal/events"
	"labd/internal/kinds"
	"labd/internal/library"
	"labd/internal/store"
	"labd/internal/training"
	"labd/internal/workers"
)

// Worker is the worker HTTP contract (see workers.Client).
type Worker interface {
	Health(ctx context.Context) (workers.Health, error)
	Availability(ctx context.Context) (map[string]*string, error)
	Submit(ctx context.Context, s workers.Submission) error
	Status(ctx context.Context, id int64) (workers.Status, error)
	Cancel(ctx context.Context, id int64) error
}

// Containers starts and stops the process or container of a worker.
type Containers interface {
	Start(ctx context.Context, name string) error
	Stop(ctx context.Context, name string) error
	Running(ctx context.Context, name string) (bool, error)
}

type Config struct {
	RequiredFiles         map[string]string
	Poll                  time.Duration // how often a running job is checked
	ReadyPoll             time.Duration // how often a starting worker is checked
	StartTimeout          time.Duration // how long a worker may take to become ready
	IdleStop              time.Duration // stop the active worker after this long without jobs
	Stall                 time.Duration // fail a job after this long without new progress
	TrainingCancelTimeout time.Duration // total graceful cancellation budget for LoRA requeue
}

type running struct {
	job          store.Job
	maxRuntime   time.Duration
	started      time.Time
	lastProgress time.Time
	progress     string
	terminal     *terminalUpdate
}

type terminalUpdate struct {
	state  string
	update store.JobUpdate
}

type Scheduler struct {
	lib        *library.Library
	kinds      *kinds.Registry
	workers    map[string]Worker
	containers Containers
	cfg        Config
	now        func() time.Time
	wake       chan struct{}

	// OnChange, if set, is called after each change (from the scheduler goroutine or Cancel).
	OnChange func(events.Event)

	// Only the scheduler goroutine writes active, lastUsed and current; mu guards
	// the reads from other goroutines (Cancel, Availability) and available.
	mu        sync.Mutex
	active    string // the worker that is running now, or ""
	paused    bool   // "free the GPU": no worker runs and the queue waits
	lastUsed  time.Time
	current   *running
	available map[string]*string // kind -> nil or the reason it cannot run, from the last worker start

	afterStart, afterWorkerReady, afterSubmit func() // test hooks
}

func New(lib *library.Library, reg *kinds.Registry, ws map[string]Worker, c Containers, cfg Config) *Scheduler {
	if cfg.Poll == 0 {
		cfg.Poll = 150 * time.Millisecond
	}
	if cfg.ReadyPoll == 0 {
		cfg.ReadyPoll = 500 * time.Millisecond
	}
	if cfg.StartTimeout == 0 {
		cfg.StartTimeout = 10 * time.Minute
	}
	if cfg.IdleStop == 0 {
		cfg.IdleStop = 30 * time.Minute
	}
	if cfg.TrainingCancelTimeout <= 0 {
		cfg.TrainingCancelTimeout = 30 * time.Second
	}
	if cfg.Stall == 0 {
		cfg.Stall = 10 * time.Minute
	}
	return &Scheduler{lib: lib, kinds: reg, workers: ws, containers: c, cfg: cfg, now: time.Now,
		wake: make(chan struct{}, 1)}
}

// Wake makes the loop look at the queue now, for example after a new job.
func (s *Scheduler) Wake() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

// SetPaused pauses the queue and frees the GPU (a running job goes back to the queue), or resumes it.
func (s *Scheduler) SetPaused(paused bool) {
	s.mu.Lock()
	s.paused = paused
	s.mu.Unlock()
	s.changed(events.Event{Type: "worker"})
	s.Wake()
}

// State tells whether the queue is paused and which worker is running ("" for none).
func (s *Scheduler) State() (paused bool, worker string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.paused, s.active
}

func (s *Scheduler) changed(c events.Event) {
	if s.OnChange != nil {
		s.OnChange(c)
	}
}

// Run recovers from a restart, then steps until ctx ends.
func (s *Scheduler) Run(ctx context.Context) {
	if err := s.Recover(ctx); err != nil {
		log.Printf("scheduler: recover: %v", err)
	}
	for {
		if err := s.Step(ctx); err != nil && ctx.Err() == nil {
			log.Printf("scheduler: %v", err)
		}
		select {
		case <-ctx.Done():
			return
		case <-s.wake:
		case <-time.After(s.cfg.Poll):
		}
	}
}

// Recover puts the scheduler back in step with the store after a restart.
// Jobs that were starting go back to the queue; a running job continues if its
// worker still knows it, and fails otherwise.
func (s *Scheduler) Recover(ctx context.Context) error {
	jobs, err := s.lib.Store.JobsInState(ctx, "starting", "running")
	if err != nil {
		return err
	}
	for _, job := range jobs {
		if job.State == "starting" {
			s.transition(ctx, job.ID, []string{"starting"}, "queued", store.JobUpdate{})
			continue
		}
		if s.current == nil && s.resume(ctx, job) {
			continue
		}
		s.fail(ctx, job.ID, []string{"running"}, "interrupted: labd restarted and the worker does not know the job")
	}
	// A worker left running by the previous labd would share the GPU with the next one.
	for name := range s.workers {
		if name == s.active {
			continue
		}
		if up, err := s.containers.Running(ctx, name); err == nil && up {
			if err := s.containers.Stop(ctx, name); err != nil {
				log.Printf("scheduler: stop leftover worker %s: %v", name, err)
			}
		}
	}
	return nil
}

func (s *Scheduler) resume(ctx context.Context, job store.Job) bool {
	w, ok := s.workers[job.Worker]
	if up, err := s.containers.Running(ctx, job.Worker); !ok || err != nil || !up {
		return false
	}
	if _, err := w.Status(ctx, job.ID); err != nil {
		return false
	}
	now := s.now()
	started := now
	if job.Started != nil {
		started = time.UnixMilli(*job.Started) // the runtime limit counts from the real start
	}
	s.mu.Lock()
	s.active, s.lastUsed = job.Worker, now
	s.current = &running{job: job, maxRuntime: s.maxRuntime(job), started: started, lastProgress: now}
	s.mu.Unlock()
	return true
}

func (s *Scheduler) maxRuntime(job store.Job) time.Duration {
	k, _ := s.kinds.Kind(job.Kind)
	return time.Duration(max(k.MaxRuntimeS, 1)) * time.Second
}

// Step does one round of work: check the running job, or start the next one, or stop an idle worker.
// When paused, it puts the running job back in the queue and stops the worker.
func (s *Scheduler) Step(ctx context.Context) error {
	if paused, _ := s.State(); paused {
		if s.current != nil {
			s.check(ctx) // a job that just finished keeps its result
		}
		if s.current != nil && s.current.terminal != nil {
			return nil // Retry the terminal write before requeueing or removing work.
		}
		if s.current != nil {
			s.requeue(ctx)
		}
		if s.active != "" {
			return s.stopActive(ctx)
		}
		return nil
	}
	if s.current != nil {
		return s.check(ctx)
	}
	job, err := s.next(ctx)
	if err != nil || job != nil {
		if job != nil {
			return s.start(ctx, *job)
		}
		return err
	}
	if s.active != "" && s.now().Sub(s.lastUsed) >= s.cfg.IdleStop {
		return s.stopActive(ctx)
	}
	return nil
}

// next returns the first queued job whose linked inputs are ready. Jobs whose
// source job failed fail too.
func (s *Scheduler) next(ctx context.Context) (*store.Job, error) {
	queued, err := s.lib.Store.Queued(ctx)
	if err != nil {
		return nil, err
	}
	for _, job := range queued {
		ready, problem := s.linksReady(ctx, job)
		if problem != "" {
			s.fail(ctx, job.ID, []string{"queued"}, problem)
			continue
		}
		if ready {
			return &job, nil
		}
	}
	return nil, nil
}

func (s *Scheduler) linksReady(ctx context.Context, job store.Job) (bool, string) {
	for _, in := range job.Inputs {
		if in.ItemID != nil {
			continue
		}
		if in.SourceJob == nil {
			return false, fmt.Sprintf("input %s: the source was deleted", in.Field)
		}
		source, err := s.lib.Store.Job(ctx, *in.SourceJob)
		if err != nil {
			return false, fmt.Sprintf("input %s: source job %d is gone", in.Field, *in.SourceJob)
		}
		switch {
		case slices.Contains(store.ActiveStates, source.State):
			return false, ""
		case source.State != "done":
			return false, fmt.Sprintf("input %s: source job %d %s", in.Field, source.ID, source.State)
		}
		if _, err := s.lib.Store.Output(ctx, source.ID, in.SourceOutput); err != nil {
			return false, fmt.Sprintf("input %s: source job %d has no output %d", in.Field, source.ID, in.SourceOutput)
		}
	}
	return true, ""
}

func (s *Scheduler) start(ctx context.Context, job store.Job) error {
	if err := s.transition(ctx, job.ID, []string{"queued"}, "starting", store.JobUpdate{Started: true}); err != nil {
		return nil // cancelled meanwhile
	}
	failStart := func(reason string) {
		s.fail(ctx, job.ID, []string{"starting"}, reason)
		os.RemoveAll(s.jobDir(job.ID))
	}
	w, ok := s.workers[job.Worker]
	if !ok {
		failStart("no worker named " + job.Worker)
		return nil
	}
	backToQueue := func() {
		s.transition(ctx, job.ID, []string{"starting"}, "queued", store.JobUpdate{})
		os.RemoveAll(s.jobDir(job.ID))
	}
	err := s.ensureWorker(ctx, job.Worker)
	if paused, _ := s.State(); paused { // "free the GPU" while the worker started: the next Step stops it
		backToQueue()
		return nil
	}
	if err != nil {
		failStart("worker did not start: " + err.Error())
		return nil
	}
	if s.afterWorkerReady != nil {
		s.afterWorkerReady()
	}
	// Starting a worker can take minutes: the job may have been cancelled or the queue paused meanwhile.
	if current, err := s.lib.Store.Job(ctx, job.ID); err != nil || current.State != "starting" {
		return nil
	}
	if paused, _ := s.State(); paused {
		backToQueue()
		return nil
	}
	sub, err := s.prepare(ctx, job)
	if err != nil {
		failStart("inputs: " + err.Error())
		return nil
	}
	var rejected workers.RejectedError
	switch err := w.Submit(ctx, sub); {
	case errors.As(err, &rejected):
		failStart(rejected.Message)
		return nil
	case errors.Is(err, workers.ErrBusy):
		backToQueue() // another job is still on the worker (for example after a labd restart): try again later
		return nil
	case err != nil:
		failStart("submit: " + err.Error())
		return nil
	}
	if s.afterSubmit != nil {
		s.afterSubmit()
	}
	// Set current before the job is "running", so a Cancel never sees a running job without it.
	now := s.now()
	s.mu.Lock()
	s.current = &running{job: job, maxRuntime: s.maxRuntime(job), started: now, lastProgress: now}
	s.lastUsed = now
	s.mu.Unlock()
	if err := s.transition(ctx, job.ID, []string{"starting"}, "running", store.JobUpdate{}); err != nil {
		w.Cancel(ctx, job.ID) // cancelled while starting
		s.mu.Lock()
		s.current = nil
		s.mu.Unlock()
		os.RemoveAll(s.jobDir(job.ID))
	}
	return nil
}

// ensureWorker stops the active worker if it is another one, then starts name and waits until it is ready.
func (s *Scheduler) ensureWorker(ctx context.Context, name string) error {
	if s.active != "" && s.active != name {
		if err := s.stopActive(ctx); err != nil {
			return err
		}
	}
	up, err := s.containers.Running(ctx, name)
	if err != nil {
		return err
	}
	if !up {
		if err := s.containers.Start(ctx, name); err != nil {
			return err
		}
		if s.afterStart != nil {
			s.afterStart()
		}
	}
	s.mu.Lock()
	s.active = name
	s.mu.Unlock()
	s.changed(events.Event{Type: "worker", Name: name})
	deadline := time.Now().Add(s.cfg.StartTimeout)
	for {
		h, err := s.workers[name].Health(ctx)
		if err == nil && h.Ready {
			s.refreshAvailability(ctx, name)
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("not ready after %s (last error: %v)", s.cfg.StartTimeout, err)
		}
		if paused, _ := s.State(); paused {
			return errors.New("paused")
		}
		if up, runErr := s.containers.Running(ctx, name); runErr == nil && !up {
			return errors.New("the worker stopped while it started; see its log (podman logs lab-worker-" + name + ")")
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(s.cfg.ReadyPoll):
		}
	}
}

func (s *Scheduler) refreshAvailability(ctx context.Context, name string) {
	a, err := s.workers[name].Availability(ctx)
	if err != nil {
		log.Printf("scheduler: availability of %s: %v", name, err)
		return
	}
	s.mu.Lock()
	if s.available == nil {
		s.available = map[string]*string{}
	}
	for kind, reason := range a {
		s.available[kind] = reason
	}
	s.mu.Unlock()
	s.changed(events.Event{Type: "worker", Name: name})
}

// Availability returns, per kind, the reason it cannot run (kinds not listed have not been checked yet).
func (s *Scheduler) Availability() map[string]*string {
	s.mu.Lock()
	out := make(map[string]*string, len(s.available))
	for k, v := range s.available {
		out[k] = v
	}
	s.mu.Unlock()
	for kind, path := range s.cfg.RequiredFiles {
		if file, err := os.Stat(path); err != nil || !file.Mode().IsRegular() {
			reason := "Missing model: " + filepath.Base(path)
			out[kind] = &reason
		}
	}
	return out
}

func (s *Scheduler) stopActive(ctx context.Context) error {
	name := s.active
	if err := s.containers.Stop(ctx, name); err != nil {
		return fmt.Errorf("stop %s: %w", name, err)
	}
	s.mu.Lock()
	s.active = ""
	s.mu.Unlock()
	s.changed(events.Event{Type: "worker", Name: name})
	return nil
}

func (s *Scheduler) jobDir(id int64) string {
	return filepath.Join(s.lib.Dir, "work", strconv.FormatInt(id, 10))
}

// prepare makes a clean job folder with the input files and builds the submission.
func (s *Scheduler) prepare(ctx context.Context, job store.Job) (workers.Submission, error) {
	if k, ok := s.kinds.Kind(job.Kind); ok && k.Output == "lora" {
		var p training.Params
		if err := json.Unmarshal(job.Params, &p); err != nil {
			return workers.Submission{}, err
		}
		if len(job.Inputs) != 0 {
			return workers.Submission{}, errors.New("training takes no media inputs")
		}
		if err := s.lib.Training.ValidateSnapshot(p); err != nil {
			return workers.Submission{}, err
		}
		if p.ResumeFrom > 0 {
			if err := s.lib.Training.ValidateResume(p.ResumeFrom, p); err != nil {
				return workers.Submission{}, err
			}
		}
	}
	dir := s.jobDir(job.ID)
	if err := os.RemoveAll(dir); err != nil {
		return workers.Submission{}, err
	}
	if err := os.MkdirAll(filepath.Join(dir, "in"), 0o755); err != nil {
		return workers.Submission{}, err
	}
	sub := workers.Submission{ID: job.ID, Kind: job.Kind, Params: job.Params, Inputs: map[string][]workers.InputFile{}}
	for _, in := range job.Inputs {
		var item store.Item
		var err error
		if in.ItemID != nil {
			item, err = s.lib.Store.Item(ctx, *in.ItemID)
		} else {
			item, err = s.lib.Store.Output(ctx, *in.SourceJob, in.SourceOutput)
		}
		if err != nil {
			return sub, fmt.Errorf("%s: %w", in.Field, err)
		}
		name := fmt.Sprintf("in/%s-%d%s", in.Field, in.Position, filepath.Ext(item.File))
		if err := linkOrCopy(s.lib.MediaPath(item), filepath.Join(dir, name)); err != nil {
			return sub, err
		}
		sub.Inputs[in.Field] = append(sub.Inputs[in.Field], workers.InputFile{File: name, Media: item.Media, Data: in.Data})
	}
	return sub, nil
}

func linkOrCopy(src, dst string) error {
	if err := os.Link(src, dst); err == nil {
		return nil
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// check polls the running job and finishes it, or stops it when the watchdog fires.
func (s *Scheduler) check(ctx context.Context) error {
	cur := s.current
	if cur.terminal != nil {
		s.finish(ctx, cur.terminal.state, cur.terminal.update)
		return nil
	}
	id := cur.job.ID
	now := s.now()
	s.lastUsed = now
	status, err := s.workers[cur.job.Worker].Status(ctx, id)
	switch {
	case errors.Is(err, workers.ErrUnknownJob):
		s.finish(ctx, "failed", store.JobUpdate{Error: "the worker lost the job (did it restart?)"})
		return nil
	case err != nil:
		if up, runErr := s.containers.Running(ctx, cur.job.Worker); runErr == nil && !up {
			s.finish(ctx, "failed", store.JobUpdate{Error: "the worker stopped"})
			return nil
		}
		return s.watchdog(ctx, now) // a passing problem: keep waiting; the watchdog has the last word
	}
	switch status.State {
	case "done":
		s.complete(ctx, status)
	case "failed":
		s.finish(ctx, "failed", store.JobUpdate{Error: status.Error, Meta: status.Meta})
	case "cancelled":
		s.finish(ctx, "cancelled", store.JobUpdate{})
	default:
		if status.Progress != nil {
			raw, _ := json.Marshal(status.Progress)
			if string(raw) != cur.progress {
				cur.progress, cur.lastProgress = string(raw), now
				s.lib.Store.SetProgress(ctx, id, raw)
				s.changed(events.Event{Type: "job", ID: id})
			}
		}
		return s.watchdog(ctx, now)
	}
	return nil
}

func (s *Scheduler) watchdog(ctx context.Context, now time.Time) error {
	cur := s.current
	var reason string
	switch {
	case now.Sub(cur.started) > cur.maxRuntime:
		reason = fmt.Sprintf("stopped: longer than the maximum runtime of %s", cur.maxRuntime)
	case now.Sub(cur.lastProgress) > s.cfg.Stall:
		reason = fmt.Sprintf("stopped: no progress for %s", s.cfg.Stall)
	default:
		return nil
	}
	s.workers[cur.job.Worker].Cancel(ctx, cur.job.ID)
	s.finish(ctx, "failed", store.JobUpdate{Error: reason})
	return s.stopActive(ctx) // a hung worker may not obey cancel
}

// complete imports the outputs as items (skipping ones a previous attempt imported) and marks the job done.
// If one output fails, the job fails and none of its outputs stay in the library.
func (s *Scheduler) complete(ctx context.Context, status workers.Status) {
	job := s.current.job
	k, _ := s.kinds.Kind(job.Kind)
	switch k.Output {
	case "lora":
		s.completeLoRA(ctx, job, status)
		return
	case "scene":
		if len(status.Outputs) != 1 || (status.Outputs[0].File != "out/scene.zip" && status.Outputs[0].File != "scene.zip") {
			s.finish(ctx, "failed", store.JobUpdate{Error: "expected one scene.zip output"})
			return
		}
	}
	dir := s.jobDir(job.ID)
	var imported []int64
	for n, out := range status.Outputs {
		if item, err := s.lib.Store.Output(ctx, job.ID, n); err == nil {
			imported = append(imported, item.ID) // a previous attempt imported it already
			continue
		}
		item, err := s.importOutput(ctx, dir, out.File, store.Item{Origin: store.OriginJob, JobID: &job.ID, Output: n, Kind: job.Kind, Media: k.Output})
		if err != nil {
			for _, id := range imported {
				s.lib.Delete(ctx, id)
			}
			s.finish(ctx, "failed", store.JobUpdate{Error: fmt.Sprintf("output %d: %v", n, err)})
			return
		}
		imported = append(imported, item.ID)
	}
	for _, id := range imported {
		s.changed(events.Event{Type: "item", ID: id, Owner: job.Owner})
	}
	s.finish(ctx, "done", store.JobUpdate{Meta: status.Meta})
}

// importOutput imports one output file; it must be a regular file inside the job folder.
func (s *Scheduler) importOutput(ctx context.Context, dir, file string, meta store.Item) (store.Item, error) {
	path := filepath.Join(dir, filepath.Clean("/"+file)) // Clean of a rooted path cannot leave dir
	if info, err := os.Lstat(path); err != nil {
		return store.Item{}, err
	} else if !info.Mode().IsRegular() {
		return store.Item{}, fmt.Errorf("%s is not a regular file", file)
	}
	return s.lib.Import(ctx, path, meta)
}

// finish ends the running job and cleans its folder.
func (s *Scheduler) finish(ctx context.Context, state string, u store.JobUpdate) {
	cur := s.current
	id := cur.job.ID
	u.Finished = true
	cur.terminal = &terminalUpdate{state: state, update: u}
	if err := s.transition(ctx, id, []string{"running"}, state, u); err != nil {
		// Keep current and its work until the authoritative terminal update
		// succeeds. In particular, a durable LoRA import can be retried safely.
		return
	}
	os.RemoveAll(s.jobDir(id))
	s.mu.Lock()
	s.current = nil
	s.lastUsed = s.now()
	s.mu.Unlock()
}

// requeue cancels the running job at its worker and puts it back in the queue, at its place.
func (s *Scheduler) requeue(ctx context.Context) {
	job := s.current.job
	s.lib.Store.SetProgress(ctx, job.ID, nil)
	// Queued first: a cancel from the user from now on cancels the queued job.
	s.transition(ctx, job.ID, []string{"running"}, "queued", store.JobUpdate{})
	if k, ok := s.kinds.Kind(job.Kind); ok && k.Output == "lora" {
		s.drainTraining(ctx, job)
	} else {
		s.workers[job.Worker].Cancel(ctx, job.ID)
	}
	os.RemoveAll(s.jobDir(job.ID))
	s.mu.Lock()
	s.current = nil
	s.mu.Unlock()
}

func (s *Scheduler) fail(ctx context.Context, id int64, from []string, reason string) {
	s.transition(ctx, id, from, "failed", store.JobUpdate{Finished: true, Error: reason})
}

func (s *Scheduler) transition(ctx context.Context, id int64, from []string, to string, u store.JobUpdate) error {
	err := s.lib.Store.Transition(ctx, id, from, to, u)
	if err == nil {
		s.changed(events.Event{Type: "job", ID: id})
	} else if !errors.Is(err, store.ErrState) {
		log.Printf("scheduler: job %d %v -> %s: %v", id, from, to, err)
	}
	return err
}

// Cancel stops a job: a queued or starting job at once, a running job through its worker.
func (s *Scheduler) Cancel(ctx context.Context, id int64) error {
	err := s.lib.Store.Transition(ctx, id, []string{"queued", "starting"}, "cancelled", store.JobUpdate{Finished: true})
	if err == nil {
		s.changed(events.Event{Type: "job", ID: id})
		return nil
	}
	if !errors.Is(err, store.ErrState) {
		return err
	}
	s.mu.Lock()
	cur := s.current
	s.mu.Unlock()
	if cur == nil || cur.job.ID != id {
		return store.ErrState
	}
	return s.workers[cur.job.Worker].Cancel(ctx, id) // the next check sees the cancelled state
}

// completeLoRA bypasses ffprobe and the gallery: training has exactly one final
// managed safetensors file, associated with the authoritative job in metadata.
func (s *Scheduler) completeLoRA(ctx context.Context, job store.Job, status workers.Status) {
	fail := func(err error) { s.finish(ctx, "failed", store.JobUpdate{Error: "training output: " + err.Error()}) }
	if len(status.Outputs) != 1 {
		fail(errors.New("expected exactly one final LoRA"))
		return
	}
	var p training.Params
	if err := json.Unmarshal(job.Params, &p); err != nil {
		fail(err)
		return
	}
	meta := map[string]any{}
	if len(status.Meta) != 0 && string(status.Meta) != "null" {
		if err := json.Unmarshal(status.Meta, &meta); err != nil || meta == nil {
			fail(errors.New("worker metadata must be an object"))
			return
		}
	}
	lora, err := s.lib.Training.ImportLoRA(job.ID, p, s.jobDir(job.ID), status.Outputs[0].File)
	if err != nil {
		fail(err)
		return
	}
	meta["lora_id"] = lora.ID
	raw, _ := json.Marshal(meta)
	s.finish(ctx, "done", store.JobUpdate{Meta: raw})
}

func (s *Scheduler) drainTraining(ctx context.Context, job store.Job) {
	// One deadline includes the cancel HTTP call and all polling; the worker may
	// acknowledge cancel immediately while saving its last completed checkpoint.
	ctx, cancel := context.WithTimeout(ctx, s.cfg.TrainingCancelTimeout)
	defer cancel()
	w := s.workers[job.Worker]
	if err := w.Cancel(ctx, job.ID); err != nil {
		// A lost response does not prove that cancel was not accepted.
		log.Printf("scheduler: training cancel job %d: %v", job.ID, err)
	}
	for ctx.Err() == nil {
		status, err := w.Status(ctx, job.ID)
		if errors.Is(err, workers.ErrUnknownJob) {
			return
		}
		if err == nil && slices.Contains([]string{"done", "failed", "cancelled"}, status.State) {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(s.cfg.ReadyPoll):
		}
	}
}
