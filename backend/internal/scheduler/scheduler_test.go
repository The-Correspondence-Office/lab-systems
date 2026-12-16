package scheduler

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"labd/internal/kinds"
	"labd/internal/library"
	"labd/internal/store"
	"labd/internal/testmedia"
	"labd/internal/workers"
)

const manifestA = `{"worker":"a","kinds":[
 {"id":"a.image","title":"A","form":"a","output":"image","max_runtime_s":100,
  "params":{"type":"object","properties":{"seed":{"type":"integer"}}},
  "inputs":[{"field":"image","media":["image"],"min":0,"max":2}]}]}`
const manifestB = `{"worker":"b","kinds":[
 {"id":"b.image","title":"B","form":"b","output":"image",
  "params":{"type":"object"},"inputs":[{"field":"image","media":["image"],"min":0,"max":1}]}]}`

// fakeWorker keeps job states that the test controls.
type fakeWorker struct {
	notReady  bool
	mu        sync.Mutex
	t         *testing.T
	work      string
	png       string
	submitted []workers.Submission
	statuses  map[int64]workers.Status
	cancels   []int64
	submitErr error
}

func (w *fakeWorker) Health(context.Context) (workers.Health, error) {
	return workers.Health{Ready: !w.notReady}, nil
}

func (w *fakeWorker) Availability(context.Context) (map[string]*string, error) {
	reason := "no model"
	return map[string]*string{"a.image": nil, "b.image": &reason}, nil
}

func (w *fakeWorker) Submit(_ context.Context, s workers.Submission) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.submitErr != nil {
		return w.submitErr
	}
	w.submitted = append(w.submitted, s)
	w.statuses[s.ID] = workers.Status{State: "running"}
	return nil
}

func (w *fakeWorker) Status(_ context.Context, id int64) (workers.Status, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	st, ok := w.statuses[id]
	if !ok {
		return st, workers.ErrUnknownJob
	}
	return st, nil
}

func (w *fakeWorker) Cancel(_ context.Context, id int64) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.cancels = append(w.cancels, id)
	return nil
}

// finish writes n output images for a job and reports it done.
func (w *fakeWorker) finish(id int64, n int) {
	w.t.Helper()
	w.mu.Lock()
	defer w.mu.Unlock()
	st := workers.Status{State: "done", Meta: json.RawMessage(`{"seed":7}`)}
	for i := range n {
		name := filepath.Join("out", "o"+string(rune('0'+i))+".png")
		dst := filepath.Join(w.work, itoa(id), name)
		os.MkdirAll(filepath.Dir(dst), 0o755)
		data, _ := os.ReadFile(w.png)
		os.WriteFile(dst, data, 0o644)
		st.Outputs = append(st.Outputs, struct {
			File string `json:"file"`
		}{name})
	}
	w.statuses[id] = st
}

func (w *fakeWorker) set(id int64, st workers.Status) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.statuses[id] = st
}

type fakeContainers struct {
	mu      sync.Mutex
	running map[string]bool
	log     []string
}

func (c *fakeContainers) Start(_ context.Context, name string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.running[name] = true
	c.log = append(c.log, "start "+name)
	return nil
}

func (c *fakeContainers) Stop(_ context.Context, name string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.running[name] = false
	c.log = append(c.log, "stop "+name)
	return nil
}

func (c *fakeContainers) Running(_ context.Context, name string) (bool, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.running[name], nil
}

type env struct {
	t     *testing.T
	ctx   context.Context
	lib   *library.Library
	s     *Scheduler
	a, b  *fakeWorker
	boxes *fakeContainers
	now   time.Time
}

func newEnv(t *testing.T) *env {
	t.Helper()
	testmedia.Need(t)
	lib, err := library.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { lib.Close() })
	reg, err := kinds.Load(map[string][]byte{"a": []byte(manifestA), "b": []byte(manifestB)})
	if err != nil {
		t.Fatal(err)
	}
	png := testmedia.PNG(t, "16x16")
	work := filepath.Join(lib.Dir, "work")
	e := &env{t: t, ctx: context.Background(), lib: lib,
		a:     &fakeWorker{t: t, work: work, png: png, statuses: map[int64]workers.Status{}},
		b:     &fakeWorker{t: t, work: work, png: png, statuses: map[int64]workers.Status{}},
		boxes: &fakeContainers{running: map[string]bool{}},
		now:   time.Unix(1000, 0)}
	e.s = New(lib, reg, map[string]Worker{"a": e.a, "b": e.b}, e.boxes,
		Config{IdleStop: 30 * time.Minute, Stall: 10 * time.Minute, StartTimeout: time.Minute, ReadyPoll: time.Millisecond})
	e.s.now = func() time.Time { return e.now }
	return e
}

func (e *env) queue(kind string, inputs ...store.Input) int64 {
	e.t.Helper()
	k, _ := e.s.kinds.Kind(kind)
	id, err := e.lib.Store.AddJob(e.ctx, store.Job{Kind: kind, Worker: k.Worker, Params: json.RawMessage(`{}`), State: "queued"}, inputs)
	if err != nil {
		e.t.Fatal(err)
	}
	return id
}

func (e *env) step() {
	e.t.Helper()
	if err := e.s.Step(e.ctx); err != nil {
		e.t.Fatal(err)
	}
}

func (e *env) job(id int64) store.Job {
	e.t.Helper()
	job, err := e.lib.Store.Job(e.ctx, id)
	if err != nil {
		e.t.Fatal(err)
	}
	return job
}

func (e *env) state(id int64) string { return e.job(id).State }

func itoa(n int64) string { return strconv.FormatInt(n, 10) }

func TestRunsAJobAndImportsItsOutputs(t *testing.T) {
	e := newEnv(t)
	upload, _ := e.lib.Import(e.ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginUpload})
	id := e.queue("a.image", store.Input{Field: "image", ItemID: &upload.ID, Data: json.RawMessage(`{"role":"style"}`)})

	e.step()
	if e.state(id) != "running" || !slices.Equal(e.boxes.log, []string{"start a"}) {
		t.Fatalf("state %s, containers %v", e.state(id), e.boxes.log)
	}
	sub := e.a.submitted[0]
	in := sub.Inputs["image"][0]
	if sub.ID != id || in.File != "in/image-0.png" || in.Media != "image" || string(in.Data) != `{"role":"style"}` {
		t.Fatalf("submission %+v", sub)
	}
	if _, err := os.Stat(filepath.Join(e.lib.Dir, "work", itoa(id), in.File)); err != nil {
		t.Fatalf("input file: %v", err)
	}
	if a := e.s.Availability(); a["a.image"] != nil || *a["b.image"] != "no model" {
		t.Fatalf("availability %v", a)
	}

	e.a.set(id, workers.Status{State: "running", Progress: &workers.Progress{Step: 2, Total: 4}})
	e.step()
	if string(e.job(id).Progress) != `{"step":2,"total":4}` {
		t.Fatalf("progress %s", e.job(id).Progress)
	}

	e.a.finish(id, 2)
	e.step()
	job := e.job(id)
	if job.State != "done" || string(job.Meta) != `{"seed":7}` || job.Finished == nil {
		t.Fatalf("job %+v", job)
	}
	for n := range 2 {
		item, err := e.lib.Store.Output(e.ctx, id, n)
		if err != nil || item.Origin != store.OriginJob || item.Kind != "a.image" {
			t.Fatalf("output %d: %+v %v", n, item, err)
		}
	}
	if _, err := os.Stat(filepath.Join(e.lib.Dir, "work", itoa(id))); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("work folder left: %v", err)
	}
}

func TestSwitchingWorkersStopsTheOldOne(t *testing.T) {
	e := newEnv(t)
	first, second := e.queue("a.image"), e.queue("b.image")
	e.step()
	e.a.finish(first, 1)
	e.step() // finishes first
	e.step() // starts second
	if e.state(second) != "running" || !slices.Equal(e.boxes.log, []string{"start a", "stop a", "start b"}) {
		t.Fatalf("state %s, containers %v", e.state(second), e.boxes.log)
	}
}

func TestLinkedInputsWaitForTheirSource(t *testing.T) {
	e := newEnv(t)
	source := e.queue("a.image")
	linked := e.queue("b.image", store.Input{Field: "image", SourceJob: &source, SourceOutput: 1})
	e.step()
	e.step() // source still running: the linked job waits
	if e.state(linked) != "queued" {
		t.Fatalf("linked job %s", e.state(linked))
	}
	e.a.finish(source, 2)
	e.step()
	e.step()
	if e.state(linked) != "running" || e.b.submitted[0].Inputs["image"][0].File != "in/image-0.png" {
		t.Fatalf("linked job %s %+v", e.state(linked), e.b.submitted)
	}

	failing := e.queue("a.image")
	blocked := e.queue("a.image", store.Input{Field: "image", SourceJob: &failing})
	e.b.finish(linked, 1)
	e.step()
	e.step()
	e.a.set(failing, workers.Status{State: "failed", Error: "boom"})
	e.step()
	e.step()
	if job := e.job(blocked); job.State != "failed" || job.Error != "input image: source job "+itoa(failing)+" failed" {
		t.Fatalf("blocked job %+v", job)
	}
}

func TestCancel(t *testing.T) {
	e := newEnv(t)
	queued := e.queue("a.image")
	if err := e.s.Cancel(e.ctx, queued); err != nil || e.state(queued) != "cancelled" {
		t.Fatalf("cancel queued: %v %s", err, e.state(queued))
	}
	running := e.queue("a.image")
	e.step()
	if err := e.s.Cancel(e.ctx, running); err != nil || !slices.Equal(e.a.cancels, []int64{running}) {
		t.Fatalf("cancel running: %v %v", err, e.a.cancels)
	}
	e.a.set(running, workers.Status{State: "cancelled"})
	e.step()
	if e.state(running) != "cancelled" {
		t.Fatalf("running job %s", e.state(running))
	}
	if err := e.s.Cancel(e.ctx, running); !errors.Is(err, store.ErrState) {
		t.Fatalf("cancel a finished job: %v", err)
	}
}

func TestWatchdog(t *testing.T) {
	e := newEnv(t)
	slow := e.queue("a.image") // max_runtime_s 100
	e.step()
	e.now = e.now.Add(101 * time.Second)
	e.step()
	if job := e.job(slow); job.State != "failed" || !strings.Contains(job.Error, "runtime") {
		t.Fatalf("slow job %+v", job)
	}
	if !slices.Equal(e.boxes.log, []string{"start a", "stop a"}) {
		t.Fatalf("containers %v", e.boxes.log)
	}

	stalled := e.queue("b.image") // default max runtime, stall after 10 minutes without progress
	e.step()
	e.b.set(stalled, workers.Status{State: "running", Progress: &workers.Progress{Step: 1, Total: 9}})
	e.step()
	e.now = e.now.Add(9 * time.Minute)
	e.step()
	if e.state(stalled) != "running" {
		t.Fatal("stopped before the stall limit")
	}
	e.now = e.now.Add(2 * time.Minute)
	e.step()
	if job := e.job(stalled); job.State != "failed" || !strings.Contains(job.Error, "progress") {
		t.Fatalf("stalled job %+v", job)
	}
}

func TestIdleWorkersStop(t *testing.T) {
	e := newEnv(t)
	id := e.queue("a.image")
	e.step()
	e.a.finish(id, 1)
	e.step()
	e.now = e.now.Add(29 * time.Minute)
	e.step()
	if e.boxes.running["a"] != true {
		t.Fatal("stopped too early")
	}
	e.now = e.now.Add(2 * time.Minute)
	e.step()
	if e.boxes.running["a"] {
		t.Fatal("idle worker still running")
	}
}

func TestRejectedAndBusySubmissions(t *testing.T) {
	e := newEnv(t)
	e.a.submitErr = workers.RejectedError{Message: "steps must be 4 to 8"}
	rejected := e.queue("a.image")
	e.step()
	if job := e.job(rejected); job.State != "failed" || job.Error != "steps must be 4 to 8" {
		t.Fatalf("rejected job %+v", job)
	}
	e.a.submitErr = workers.ErrBusy
	busy := e.queue("a.image")
	e.step()
	if e.state(busy) != "queued" {
		t.Fatalf("busy job %s", e.state(busy))
	}
}

func TestRecovery(t *testing.T) {
	e := newEnv(t)
	known, lost, starting := e.queue("a.image"), e.queue("a.image"), e.queue("a.image")
	for _, id := range []int64{known, lost} {
		e.lib.Store.Transition(e.ctx, id, []string{"queued"}, "running", store.JobUpdate{Started: true})
	}
	e.lib.Store.Transition(e.ctx, starting, []string{"queued"}, "starting", store.JobUpdate{Started: true})
	e.boxes.running["a"] = true
	e.a.set(known, workers.Status{State: "running"})

	if err := e.s.Recover(e.ctx); err != nil {
		t.Fatal(err)
	}
	if e.state(known) != "running" || e.state(lost) != "failed" || e.state(starting) != "queued" {
		t.Fatalf("known %s, lost %s, starting %s", e.state(known), e.state(lost), e.state(starting))
	}
	e.a.finish(known, 1)
	e.step()
	if e.state(known) != "done" {
		t.Fatalf("recovered job %s", e.state(known))
	}
}

func TestRecoverStopsWorkersItDoesNotAdopt(t *testing.T) {
	e := newEnv(t)
	e.boxes.running["a"], e.boxes.running["b"] = true, true
	if err := e.s.Recover(e.ctx); err != nil {
		t.Fatal(err)
	}
	if e.boxes.running["a"] || e.boxes.running["b"] {
		t.Fatalf("leftover workers still running: %v", e.boxes.log)
	}
}

func TestCancelDuringWorkerStartSubmitsNothing(t *testing.T) {
	e := newEnv(t)
	id := e.queue("a.image")
	e.s.afterWorkerReady = func() { e.s.Cancel(e.ctx, id) }
	e.step()
	if e.state(id) != "cancelled" || len(e.a.submitted) != 0 {
		t.Fatalf("state %s, submitted %v", e.state(id), e.a.submitted)
	}
	if _, err := os.Stat(e.s.jobDir(id)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("work folder left: %v", err)
	}
}

func TestCancelRightAfterSubmitReachesTheWorker(t *testing.T) {
	e := newEnv(t)
	id := e.queue("a.image")
	e.s.afterSubmit = func() {
		if err := e.s.Cancel(e.ctx, id); err != nil {
			t.Errorf("cancel: %v", err)
		}
	}
	e.step()
	if !slices.Equal(e.a.cancels, []int64{id}) {
		t.Fatalf("cancels %v", e.a.cancels)
	}
}

func TestSymlinkOutputsAndPartialImportsFail(t *testing.T) {
	e := newEnv(t)
	id := e.queue("a.image")
	e.step()
	e.a.finish(id, 2)
	link := filepath.Join(e.s.jobDir(id), "out", "o1.png")
	os.Remove(link)
	os.Symlink(e.a.png, link)
	e.step()
	if job := e.job(id); job.State != "failed" || !strings.Contains(job.Error, "regular file") {
		t.Fatalf("job %+v", job)
	}
	if _, err := e.lib.Store.Output(e.ctx, id, 0); !errors.Is(err, store.ErrNotFound) {
		t.Fatalf("output 0 of the failed job stayed: %v", err)
	}
}

func TestZeroConfigGetsSafeDefaults(t *testing.T) {
	s := New(nil, nil, nil, nil, Config{})
	if s.cfg.Stall < time.Minute || s.cfg.StartTimeout < time.Minute || s.cfg.IdleStop < time.Minute {
		t.Fatalf("config %+v", s.cfg)
	}
}

func TestAWorkerThatDiesWhileStartingFailsTheJobAtOnce(t *testing.T) {
	e := newEnv(t)
	e.a.notReady = true
	e.s.cfg.StartTimeout = time.Hour
	e.s.afterStart = func() { e.boxes.running["a"] = false } // the container exits right after start
	id := e.queue("a.image")
	done := make(chan struct{})
	go func() { e.step(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the scheduler waited for a dead worker")
	}
	if job := e.job(id); job.State != "failed" || !strings.Contains(job.Error, "stopped") {
		t.Fatalf("job %+v", job)
	}
}

func TestPauseFreesTheGPUAndHoldsTheQueue(t *testing.T) {
	e := newEnv(t)
	first := e.queue("a.image")
	e.step()
	e.lib.Store.SetProgress(e.ctx, first, json.RawMessage(`{"step":3}`))
	second := e.queue("a.image")

	e.s.SetPaused(true)
	e.step()
	if got := e.job(first); got.State != "queued" || got.Progress != nil {
		t.Fatalf("running job not back in the queue: %+v", got)
	}
	if !slices.Contains(e.a.cancels, first) || e.boxes.running["a"] {
		t.Fatalf("job not cancelled at the worker or worker still running: %v %v", e.a.cancels, e.boxes.log)
	}
	e.step()
	if e.boxes.running["a"] || e.state(first) != "queued" || e.state(second) != "queued" {
		t.Fatalf("a paused queue started work: %v", e.boxes.log)
	}
	if paused, worker := e.s.State(); !paused || worker != "" {
		t.Fatalf("state %v %q", paused, worker)
	}

	e.s.SetPaused(false)
	e.step()
	if e.state(first) != "running" || !e.boxes.running["a"] {
		t.Fatalf("resume did not run the first job again: %s %v", e.state(first), e.boxes.log)
	}
	if paused, worker := e.s.State(); paused || worker != "a" {
		t.Fatalf("state %v %q", paused, worker)
	}
}

func TestPauseStopsAnIdleWorkerAtOnce(t *testing.T) {
	e := newEnv(t)
	id := e.queue("a.image")
	e.step()
	e.a.finish(id, 1)
	e.step()
	e.s.SetPaused(true)
	e.step()
	if e.boxes.running["a"] {
		t.Fatal("idle worker still running after pause")
	}
}

func TestPauseKeepsAJobThatJustFinished(t *testing.T) {
	e := newEnv(t)
	id := e.queue("a.image")
	e.step()
	e.a.finish(id, 1)
	e.s.SetPaused(true)
	e.step()
	if e.state(id) != "done" || slices.Contains(e.a.cancels, id) {
		t.Fatalf("finished job %s, cancels %v", e.state(id), e.a.cancels)
	}
}

func TestPauseWhileAWorkerStartsSubmitsNothing(t *testing.T) {
	e := newEnv(t)
	e.a.notReady = true
	id := e.queue("a.image")
	e.s.afterStart = func() { e.s.SetPaused(true) }
	e.step()
	if e.state(id) != "queued" || len(e.a.submitted) != 0 {
		t.Fatalf("job %s, submitted %d", e.state(id), len(e.a.submitted))
	}
	e.step()
	if e.boxes.running["a"] {
		t.Fatal("worker still running while paused")
	}
}

func TestMeshResultAsRetextureInput(t *testing.T) {
	e := newEnv(t)
	err := e.s.kinds.Replace("a", []byte(`{"worker":"a","kinds":[
 {"id":"hunyuan3d.shape","params":{},"inputs":[{"field":"image","media":["image"],"min":1,"max":1}],"output":"mesh"},
 {"id":"hunyuan3d.retexture","params":{},"inputs":[{"field":"image","media":["image"],"min":1,"max":1},{"field":"mesh","media":["mesh"],"min":1,"max":1}],"output":"mesh"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	photo, err := e.lib.Import(e.ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginUpload})
	if err != nil {
		t.Fatal(err)
	}
	image := store.Input{Field: "image", ItemID: &photo.ID}
	source := e.queue("hunyuan3d.shape", image)
	linked := e.queue("hunyuan3d.retexture", image, store.Input{Field: "mesh", SourceJob: &source})
	e.step()
	data := testmedia.GLB(testmedia.Triangle, nil)
	if err := os.WriteFile(filepath.Join(e.s.jobDir(source), "result.glb"), data, 0600); err != nil {
		t.Fatal(err)
	}
	var result workers.Status
	if err := json.Unmarshal([]byte(`{"state":"done","outputs":[{"file":"result.glb"}]}`), &result); err != nil {
		t.Fatal(err)
	}
	e.a.set(source, result)
	e.step()
	e.step()
	if e.state(linked) != "running" {
		t.Fatalf("source %+v linked %+v", e.job(source), e.job(linked))
	}
	in := e.a.submitted[1].Inputs["mesh"][0]
	got, err := os.ReadFile(filepath.Join(e.s.jobDir(linked), in.File))
	if err != nil || !slices.Equal(got, data) || in.Media != "mesh" || in.File != "in/mesh-0.glb" {
		t.Fatalf("staged mesh %+v: %v", in, err)
	}
}

func TestSceneResult(t *testing.T) {
	e := newEnv(t)
	if err := e.s.kinds.Replace("a", []byte(`{"worker":"a","kinds":[{"id":"worldmirror.video","params":{},"output":"scene"}]}`)); err != nil {
		t.Fatal(err)
	}
	id := e.queue("worldmirror.video")
	finishScene(t, e, id, testmedia.SceneZip(t, 0, "scene.json", "preview.jpg", "scene.splat"))
}

func TestFDAnyoneSceneInput(t *testing.T) {
	e := newEnv(t)
	if err := e.s.kinds.Replace("a", []byte(`{"worker":"a","kinds":[{"id":"fdanyone.views","params":{},"output":"scene"},{"id":"fdanyone.reconstruct","params":{},"output":"scene"}]}`)); err != nil {
		t.Fatal(err)
	}
	source := e.queue("fdanyone.views")
	linked := e.queue("fdanyone.reconstruct", store.Input{Field: "views", SourceJob: &source})
	data := testmedia.SceneZip(t, 0, "scene.json", "preview.jpg", "view_000.mp4", "cameras.json", "metadata.json", "view_001.mp4", "view_002.mp4", "view_003.mp4", "view_004.mp4", "view_005.mp4")
	finishScene(t, e, source, data)
	e.step()
	if e.state(linked) != "running" {
		t.Fatal(e.job(linked))
	}
	in := e.a.submitted[1].Inputs["views"][0]
	got, err := os.ReadFile(filepath.Join(e.s.jobDir(linked), in.File))
	if err != nil || !slices.Equal(got, data) || in.Media != "scene" || in.File != "in/views-0.zip" {
		t.Fatalf("staged scene %+v: %v", in, err)
	}
}

func finishScene(t *testing.T, e *env, id int64, data []byte) {
	t.Helper()
	e.step()
	dir := filepath.Join(e.s.jobDir(id), "out")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "scene.zip"), data, 0600); err != nil {
		t.Fatal(err)
	}
	var result workers.Status
	if err := json.Unmarshal([]byte(`{"state":"done","outputs":[{"file":"out/scene.zip"}]}`), &result); err != nil {
		t.Fatal(err)
	}
	e.a.set(id, result)
	e.step()
	item, err := e.lib.Store.Output(e.ctx, id, 0)
	if err != nil || e.state(id) != "done" || item.Media != "scene" {
		t.Fatalf("job %+v: %v", e.job(id), err)
	}
}

func TestMissingModelBeforeWorkerStart(t *testing.T) {
	e := newEnv(t)
	path := t.TempDir() + "/neutral.npz"
	e.s.cfg.RequiredFiles = map[string]string{"views": path}
	if reason := e.s.Availability()["views"]; reason == nil || !strings.Contains(*reason, "neutral.npz") {
		t.Fatal(reason)
	}
	if err := os.WriteFile(path, []byte("model"), 0600); err != nil {
		t.Fatal(err)
	}
	if e.s.Availability()["views"] != nil {
		t.Fatal("model installed")
	}
}
