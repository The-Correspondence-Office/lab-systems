package store

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"
)

func jobIDs(jobs []Job) []int64 {
	out := []int64{}
	for _, job := range jobs {
		out = append(out, job.ID)
	}
	return out
}

func TestJobsRoundTripWithInputs(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	item := addItem(t, s, Item{Origin: OriginUpload})
	source := addJob(t, s, "mock.image", "queued")
	id, err := s.AddJob(ctx, Job{Kind: "mock.video", Worker: "mock", Params: json.RawMessage(`{"seed":5}`), State: "queued"}, []Input{
		{Field: "start", ItemID: &item.ID, Data: json.RawMessage(`{"crop":{"x":1}}`)},
		{Field: "refs", Position: 1, SourceJob: &source, SourceOutput: 2},
	})
	if err != nil {
		t.Fatal(err)
	}
	job, err := s.Job(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	if job.Kind != "mock.video" || string(job.Params) != `{"seed":5}` || job.State != "queued" || job.Created == 0 || len(job.Inputs) != 2 {
		t.Fatalf("job %+v", job)
	}
	if in := job.Inputs[0]; in.Field != "start" || *in.ItemID != item.ID || string(in.Data) != `{"crop":{"x":1}}` {
		t.Fatalf("input 0 %+v", in)
	}
	if in := job.Inputs[1]; *in.SourceJob != source || in.SourceOutput != 2 || in.ItemID != nil {
		t.Fatalf("input 1 %+v", in)
	}
	if _, err := s.Job(ctx, 999); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing job: %v", err)
	}
}

func TestQueueOrderAndMove(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	a, b, c := addJob(t, s, "k", "queued"), addJob(t, s, "k", "queued"), addJob(t, s, "k", "queued")
	queued := func() []int64 {
		jobs, err := s.Queued(ctx)
		if err != nil {
			t.Fatal(err)
		}
		return jobIDs(jobs)
	}
	if got := queued(); !equal(got, []int64{a, b, c}) {
		t.Fatalf("order %v", got)
	}
	if err := s.Move(ctx, c, &a); err != nil { // c before a
		t.Fatal(err)
	}
	if err := s.Move(ctx, a, nil); err != nil { // a to the end
		t.Fatal(err)
	}
	if got := queued(); !equal(got, []int64{c, b, a}) {
		t.Fatalf("after moves %v", got)
	}
	if err := s.Move(ctx, b, &b); err != nil {
		t.Fatalf("move before itself: %v", err)
	}
	s.Transition(ctx, b, []string{"queued"}, "running", JobUpdate{})
	if err := s.Move(ctx, b, nil); !errors.Is(err, ErrState) {
		t.Fatalf("move running job: %v", err)
	}
	if err := s.Move(ctx, a, &b); !errors.Is(err, ErrState) {
		t.Fatalf("move before running job: %v", err)
	}
}

func TestTransitionsAreConditional(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	s.now = func() time.Time { return time.UnixMilli(1000) }
	id := addJob(t, s, "k", "queued")
	if err := s.Transition(ctx, id, []string{"queued"}, "starting", JobUpdate{Started: true}); err != nil {
		t.Fatal(err)
	}
	if err := s.Transition(ctx, id, []string{"queued"}, "cancelled", JobUpdate{Finished: true}); !errors.Is(err, ErrState) {
		t.Fatalf("cancel a starting job as queued: %v", err)
	}
	if err := s.Transition(ctx, 999, []string{"queued"}, "cancelled", JobUpdate{}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing job: %v", err)
	}
	s.SetProgress(ctx, id, json.RawMessage(`{"step":3,"total":8}`))
	if err := s.Transition(ctx, id, []string{"starting", "running"}, "failed", JobUpdate{Finished: true, Error: "boom", Meta: json.RawMessage(`{"seed":1}`)}); err != nil {
		t.Fatal(err)
	}
	job, _ := s.Job(ctx, id)
	if job.State != "failed" || job.Error != "boom" || *job.Started != 1000 || *job.Finished != 1000 ||
		string(job.Progress) != `{"step":3,"total":8}` || string(job.Meta) != `{"seed":1}` {
		t.Fatalf("job %+v", job)
	}
}

func TestRetryCopiesAFinishedJob(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	item := addItem(t, s, Item{Origin: OriginUpload})
	id := addJob(t, s, "k", "failed", Input{Field: "image", ItemID: &item.ID, Data: json.RawMessage(`{"role":"style"}`)})
	copyID, err := s.Retry(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	copied, _ := s.Job(ctx, copyID)
	if copied.State != "queued" || copied.Kind != "k" || len(copied.Inputs) != 1 || string(copied.Inputs[0].Data) != `{"role":"style"}` {
		t.Fatalf("copy %+v", copied)
	}
	if _, err := s.Retry(ctx, copyID); !errors.Is(err, ErrState) {
		t.Fatalf("retry a queued job: %v", err)
	}
	s.Transition(ctx, copyID, []string{"queued"}, "cancelled", JobUpdate{})
	if _, err := s.DeleteItem(ctx, item.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Retry(ctx, id); !errors.Is(err, ErrGone) {
		t.Fatalf("retry without its input: %v", err)
	}
}

func TestRetryAllCopiesJobsAsOneBatch(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	first, second, active := addJob(t, s, "k", "done"), addJob(t, s, "k", "failed"), addJob(t, s, "k", "queued")
	ids, err := s.RetryAll(ctx, []int64{first, second})
	if err != nil || len(ids) != 2 {
		t.Fatalf("retry: %v %v", ids, err)
	}
	a, _ := s.Job(ctx, ids[0])
	b, _ := s.Job(ctx, ids[1])
	if a.State != "queued" || b.State != "queued" || a.Created != b.Created {
		t.Fatalf("copies are not one queued batch: %+v %+v", a, b)
	}
	if _, err := s.RetryAll(ctx, []int64{first, active}); !errors.Is(err, ErrState) {
		t.Fatalf("retry with an active job: %v", err)
	}
	if jobs, _ := s.Queued(ctx); len(jobs) != 3 {
		t.Fatalf("a refused batch must add nothing: %d queued", len(jobs))
	}
}

func TestJobListAndLinkedOutputs(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	done := addJob(t, s, "k", "done")
	queued := addJob(t, s, "k", "queued")
	running := addJob(t, s, "k", "running")
	jobs, err := s.Jobs(ctx, 0, 10)
	if err != nil || !equal(jobIDs(jobs), []int64{running, queued, done}) {
		t.Fatalf("jobs %v %v", jobIDs(jobs), err)
	}
	if got, _ := s.JobsInState(ctx, "running"); !equal(jobIDs(got), []int64{running}) {
		t.Fatalf("running jobs %v", jobIDs(got))
	}
	out := addItem(t, s, Item{JobID: &done, Output: 1})
	if got, err := s.Output(ctx, done, 1); err != nil || got.ID != out.ID {
		t.Fatalf("output %+v %v", got, err)
	}
	if _, err := s.Output(ctx, done, 0); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing output: %v", err)
	}
}

func TestAddJobsShareOneCreationTime(t *testing.T) {
	s := open(t)
	ticks := int64(0)
	s.now = func() time.Time { ticks++; return time.UnixMilli(ticks) }
	ids, err := s.AddJobs(context.Background(), []Job{{Kind: "k", Worker: "w", Params: json.RawMessage(`{}`), State: "queued"},
		{Kind: "k", Worker: "w", Params: json.RawMessage(`{}`), State: "queued"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	a, _ := s.Job(context.Background(), ids[0])
	b, _ := s.Job(context.Background(), ids[1])
	if a.Created != b.Created {
		t.Fatalf("created %d and %d", a.Created, b.Created)
	}
}

func TestTrainingJobsFiltersBeforePagination(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	old := addJob(t, s, "moss.train", "done")
	for i := 0; i < 60; i++ {
		addJob(t, s, "mock.image", "done")
	}
	krea := addJob(t, s, "krea.train", "cancelled")
	latest := addJob(t, s, "moss.train", "queued")
	page, err := s.TrainingJobs(ctx, 0, 0, 1)
	if err != nil || len(page) != 2 || page[0].ID != latest || page[1].ID != krea {
		t.Fatalf("first+lookahead: %+v %v", page, err)
	}
	page, err = s.TrainingJobs(ctx, 0, krea, 1)
	if err != nil || len(page) != 1 || page[0].ID != old {
		t.Fatalf("older: %+v %v", page, err)
	}
	for _, args := range [][2]int{{-1, 1}, {0, 0}, {0, 101}} {
		if _, err = s.TrainingJobs(ctx, 0, int64(args[0]), args[1]); err == nil {
			t.Fatal("accepted invalid pagination")
		}
	}
}
