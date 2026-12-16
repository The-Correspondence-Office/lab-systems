package scheduler

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"labd/internal/store"
	"labd/internal/training"
	"labd/internal/workers"
)

const trainManifest = `{"worker":"moss-train","kinds":[{"id":"moss.train","output":"lora","params":{"type":"object"},"inputs":[]}]}`

func trainingJob(t *testing.T, e *env, bases ...string) int64 {
	t.Helper()
	base, worker, kind := "sft", "moss-train", "moss.train"
	if len(bases) > 0 {
		base, worker, kind = bases[0], "krea-train", "krea.train"
	}
	if err := e.s.kinds.Replace(worker, []byte(strings.ReplaceAll(trainManifest, "moss", strings.TrimSuffix(worker, "-train")))); err != nil {
		t.Fatal(err)
	}
	e.s.workers[worker] = e.a
	d, err := e.lib.Training.Create("test", 0)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(e.a.png)
	d, err = e.lib.Training.AddImage(e.ctx, d.ID, "x.png", bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	d.Config.Base = base
	d, err = e.lib.Training.Update(d.ID, d.Revision, d.Name, d.Instructions, d.Config, []training.ImageEdit{{ID: d.Images[0].ID, Caption: "a cat"}})
	if err != nil {
		t.Fatal(err)
	}
	snap, err := e.lib.Training.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(training.Params{Config: snap.Config, Dataset: snap.ID})
	id, err := e.lib.Store.AddJob(e.ctx, store.Job{Kind: kind, Worker: worker, Params: raw, State: "queued"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return id
}
func finalLoRA(t *testing.T, e *env, id int64) workers.Status {
	t.Helper()
	header := []byte(`{"layer.lora_A.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint64(raw, uint64(len(header)))
	raw = append(raw, header...)
	raw = append(raw, 0, 0, 0, 0)
	path := filepath.Join(e.s.jobDir(id), "out", "final.safetensors")
	os.MkdirAll(filepath.Dir(path), 0755)
	os.WriteFile(path, raw, 0600)
	var st workers.Status
	json.Unmarshal([]byte(`{"state":"done","outputs":[{"file":"out/final.safetensors"}],"meta":{"steps":1}}`), &st)
	return st
}
func TestTrainingImportsOnlyManagedLoRA(t *testing.T) {
	e := newEnv(t)
	id := trainingJob(t, e)
	e.step()
	e.a.set(id, finalLoRA(t, e, id))
	e.step()
	job, _ := e.lib.Store.Job(e.ctx, id)
	var meta map[string]any
	json.Unmarshal(job.Meta, &meta)
	if job.State != "done" || meta["lora_id"] == nil || meta["steps"] != float64(1) {
		t.Fatalf("job %+v", job)
	}
	list, err := e.lib.Training.LoRAs()
	if err != nil || len(list) != 1 || list[0].JobID != id {
		t.Fatalf("catalog %+v %v", list, err)
	}
	items, _, _ := e.lib.Store.Items(e.ctx, store.Filter{})
	if len(items) != 0 {
		t.Fatal("LoRA went into media library")
	}
}
func TestTrainingRejectsWrongOutputCount(t *testing.T) {
	for _, count := range []int{0, 2} {
		t.Run(itoa(int64(count)), func(t *testing.T) {
			e := newEnv(t)
			id := trainingJob(t, e)
			e.step()
			st := finalLoRA(t, e, id)
			if count == 0 {
				st.Outputs = nil
			} else {
				st.Outputs = append(st.Outputs, st.Outputs[0])
			}
			e.a.set(id, st)
			e.step()
			job, _ := e.lib.Store.Job(e.ctx, id)
			list, _ := e.lib.Training.LoRAs()
			if job.State != "failed" || len(list) != 0 {
				t.Fatalf("job %+v catalog %+v", job, list)
			}
		})
	}
}

type drainingWorker struct {
	*fakeWorker
	cancelled   bool
	polls       int
	blockCancel bool
}

func (w *drainingWorker) Cancel(ctx context.Context, id int64) error {
	w.cancelled = true
	if w.blockCancel {
		<-ctx.Done()
		return ctx.Err()
	}
	return w.fakeWorker.Cancel(ctx, id)
}
func (w *drainingWorker) Status(ctx context.Context, id int64) (workers.Status, error) {
	if w.cancelled {
		w.polls++
		if w.polls >= 2 {
			return workers.Status{State: "cancelled"}, nil
		}
	}
	return w.fakeWorker.Status(ctx, id)
}
func TestTrainingFreeGPUDrainsAndKeepsRun(t *testing.T) {
	e := newEnv(t)
	id := trainingJob(t, e)
	w := &drainingWorker{fakeWorker: e.a}
	e.s.workers["moss-train"] = w
	e.s.cfg.TrainingCancelTimeout = 20 * time.Millisecond
	e.step()
	run := filepath.Join(e.lib.Dir, "training", "runs", itoa(id))
	os.MkdirAll(run, 0755)
	checkpoint := filepath.Join(run, "checkpoint.safetensors")
	os.WriteFile(checkpoint, []byte("saved"), 0600)
	e.s.SetPaused(true)
	e.step()
	job, _ := e.lib.Store.Job(e.ctx, id)
	if job.State != "queued" || w.polls < 2 || e.boxes.running["moss-train"] {
		t.Fatalf("job %+v polls %d boxes %v", job, w.polls, e.boxes.running)
	}
	if _, err := os.Stat(checkpoint); err != nil {
		t.Fatal("durable state deleted")
	}
}
func TestTrainingCancelDeadlineIncludesCancelRequest(t *testing.T) {
	e := newEnv(t)
	trainingJob(t, e)
	w := &drainingWorker{fakeWorker: e.a, blockCancel: true}
	e.s.workers["moss-train"] = w
	e.s.cfg.TrainingCancelTimeout = 5 * time.Millisecond
	e.step()
	e.s.SetPaused(true)
	start := time.Now()
	e.step()
	if time.Since(start) > time.Second {
		t.Fatal("cancel was not bounded")
	}
	if !w.cancelled || e.boxes.running["moss-train"] {
		t.Fatal("worker not stopped")
	}
}

type cancelErrorWorker struct{ *drainingWorker }

func (w *cancelErrorWorker) Cancel(context.Context, int64) error {
	w.cancelled = true
	return errors.New("cancel response was lost")
}
func TestTrainingDrainsAfterAmbiguousCancelError(t *testing.T) {
	e := newEnv(t)
	trainingJob(t, e)
	w := &cancelErrorWorker{&drainingWorker{fakeWorker: e.a}}
	e.s.workers["moss-train"] = w
	e.s.cfg.TrainingCancelTimeout = 20 * time.Millisecond
	e.step()
	e.s.SetPaused(true)
	e.step()
	if w.polls < 2 {
		t.Fatal("stopped immediately after ambiguous cancel error")
	}
}

func TestTrainingCompletionSurvivesTerminalTransitionFailure(t *testing.T) {
	e := newEnv(t)
	id := trainingJob(t, e)
	e.step()
	status := finalLoRA(t, e, id)
	e.a.set(id, status)
	ctx, cancel := context.WithCancel(e.ctx)
	cancel()
	e.s.complete(ctx, status) // Import is durable; the authoritative job update fails.
	job, err := e.lib.Store.Job(e.ctx, id)
	if err != nil || job.State != "running" {
		t.Fatalf("job %+v %v", job, err)
	}
	loras, err := e.lib.Training.LoRAs()
	if err != nil || len(loras) != 1 {
		t.Fatalf("persisted LoRA %+v %v", loras, err)
	}
	if e.s.current == nil {
		t.Error("forgot completion after transition failure")
	}
	if _, err := os.Stat(e.s.jobDir(id)); err != nil {
		t.Error("deleted work after transition failure:", err)
	}
	if e.s.current == nil {
		return
	}
	// Even if disposable output is lost, retry completes from the verified catalog.
	if err := os.RemoveAll(e.s.jobDir(id)); err != nil {
		t.Fatal(err)
	}
	e.s.current = nil // Simulate labd recovery with only persisted state.
	e.s.active = ""
	if err := e.s.Recover(e.ctx); err != nil {
		t.Fatal(err)
	}
	e.step()
	job, err = e.lib.Store.Job(e.ctx, id)
	var meta map[string]any
	json.Unmarshal(job.Meta, &meta)
	if err != nil || job.State != "done" || meta["lora_id"] != loras[0].ID {
		t.Fatalf("retried completion %+v %v", job, err)
	}
}

func TestTrainingCompletionRetriesWithoutWorkerStatus(t *testing.T) {
	e := newEnv(t)
	id := trainingJob(t, e)
	e.step()
	status := finalLoRA(t, e, id)
	ctx, cancel := context.WithCancel(e.ctx)
	cancel()
	e.s.complete(ctx, status)
	// The terminal outcome is already known; a worker poll must not replace it.
	e.a.set(id, workers.Status{State: "failed", Error: "worker state was lost"})
	e.step()
	job, err := e.lib.Store.Job(e.ctx, id)
	if err != nil || job.State != "done" {
		t.Fatalf("discarded pending completion: %+v %v", job, err)
	}
}

func TestKreaTrainingSharesFIFOAndImportsManagedAdapter(t *testing.T) {
	e := newEnv(t)
	first := e.queue("b.image")
	id := trainingJob(t, e, "krea2")
	after := e.queue("b.image")
	e.step()
	if e.state(first) != "running" || e.state(id) != "queued" {
		t.Fatal("training bypassed shared FIFO")
	}
	e.b.finish(first, 1)
	e.step()
	e.step()
	if e.state(id) != "running" || e.state(after) != "queued" || e.boxes.running["b"] || !e.boxes.running["krea-train"] {
		t.Fatal("training did not hold sole worker lease")
	}
	e.a.set(id, finalLoRA(t, e, id))
	e.step()
	all, err := e.lib.Training.LoRAs()
	if err != nil || len(all) != 1 || all[0].Base != "krea2" || all[0].JobID != id {
		t.Fatalf("managed catalog: %+v %v", all, err)
	}
	e.step()
	if e.state(after) != "running" || e.boxes.running["krea-train"] {
		t.Fatal("training did not release shared worker lease")
	}
}
func TestKreaTrainingGracefulRequeue(t *testing.T) {
	e := newEnv(t)
	id := trainingJob(t, e, "krea2")
	w := &drainingWorker{fakeWorker: e.a}
	e.s.workers["krea-train"] = w
	e.s.cfg.TrainingCancelTimeout = 20 * time.Millisecond
	e.step()
	e.s.SetPaused(true)
	e.step()
	if e.state(id) != "queued" || !w.cancelled || w.polls < 2 || e.boxes.running["krea-train"] {
		t.Fatalf("requeue: %+v, worker: %+v", e.job(id), w)
	}
}
