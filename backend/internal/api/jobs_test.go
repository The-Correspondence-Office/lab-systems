package api

import (
	"context"
	"encoding/json"
	"testing"

	"labd/internal/kinds"
	"labd/internal/store"
	"labd/internal/testmedia"
)

const testManifest = `{"worker":"mock","kinds":[
 {"id":"mock.image","title":"Mock image","form":"mock","output":"image",
  "params":{"type":"object","additionalProperties":false,"required":["prompt"],
   "properties":{"prompt":{"type":"string"},"seed":{"type":"integer","minimum":-1,"maximum":2147483647,"default":-1},
                 "steps":{"type":"integer","default":4}}},
  "inputs":[{"field":"image","media":["image"],"min":0,"max":2,"roles":["style","identity"]}]},
 {"id":"mock.video","title":"Mock video","form":"mock","output":"video",
  "params":{"type":"object"},"inputs":[{"field":"start_image","media":["image"],"min":1,"max":1}]}]}`

// fakeQueue records what the API asks of the scheduler.
type fakeQueue struct {
	wakes     int
	cancelled []int64
	cancelErr error
	paused    bool
	worker    string
}

func (q *fakeQueue) SetPaused(p bool)      { q.paused = p }
func (q *fakeQueue) State() (bool, string) { return q.paused, q.worker }

func (q *fakeQueue) Wake() { q.wakes++ }
func (q *fakeQueue) Cancel(_ context.Context, id int64) error {
	q.cancelled = append(q.cancelled, id)
	return q.cancelErr
}
func (q *fakeQueue) Availability() map[string]*string {
	reason := "no checkpoint"
	return map[string]*string{"mock.video": &reason}
}

func newJobFixture(t *testing.T) (*fixture, *fakeQueue) {
	t.Helper()
	reg, err := kinds.Load(map[string][]byte{"mock": []byte(testManifest)})
	if err != nil {
		t.Fatal(err)
	}
	q := &fakeQueue{}
	f := newFixtureWith(t, func(o *Options) { o.Kinds, o.Queue = reg, q })
	return f, q
}

func TestKinds(t *testing.T) {
	f, _ := newJobFixture(t)
	res, body := f.do("GET", "/api/kinds", nil)
	var out struct {
		Kinds []struct {
			ID        string  `json:"id"`
			Available bool    `json:"available"`
			Reason    *string `json:"reason"`
		} `json:"kinds"`
	}
	json.Unmarshal(body, &out)
	if res.StatusCode != 200 || len(out.Kinds) != 2 || !out.Kinds[0].Available || out.Kinds[1].Available || *out.Kinds[1].Reason != "no checkpoint" {
		t.Fatalf("kinds %d %s", res.StatusCode, body)
	}
}

func TestQueueJobs(t *testing.T) {
	f, q := newJobFixture(t)
	upload := f.upload(testmedia.PNG(t, "8x8"))
	code, out := f.json("POST", "/api/jobs", map[string]any{
		"kind": "mock.image", "params": map[string]any{"prompt": "cat", "seed": 5}, "count": 2,
		"inputs": map[string]any{"image": []any{map[string]any{"item": upload["id"], "role": "style"}}},
	})
	if code != 201 || len(out["jobs"].([]any)) != 2 || q.wakes != 1 {
		t.Fatalf("queue: %d %v (wakes %d)", code, out, q.wakes)
	}
	first := int64(out["jobs"].([]any)[0].(float64))
	job, err := f.lib.Store.Job(context.Background(), first)
	if err != nil || string(job.Params) != `{"prompt":"cat","seed":5,"steps":4}` || job.Worker != "mock" ||
		len(job.Inputs) != 1 || string(job.Inputs[0].Data) != `{"role":"style"}` {
		t.Fatalf("job %+v %v", job, err)
	}

	// A video from output 0 of the first queued job.
	code, out = f.json("POST", "/api/jobs", map[string]any{
		"kind": "mock.video", "params": map[string]any{},
		"inputs": map[string]any{"start_image": []any{map[string]any{"job": first, "output": 0}}},
	})
	if code != 201 {
		t.Fatalf("linked job: %d %v", code, out)
	}
	linked, _ := f.lib.Store.Job(context.Background(), int64(out["jobs"].([]any)[0].(float64)))
	if in := linked.Inputs[0]; in.SourceJob == nil || *in.SourceJob != first || in.ItemID != nil {
		t.Fatalf("linked input %+v", in)
	}

	for name, body := range map[string]map[string]any{
		"unknown kind":     {"kind": "nope", "params": map[string]any{}},
		"bad params":       {"kind": "mock.image", "params": map[string]any{"steps": 3}},
		"missing input":    {"kind": "mock.video", "params": map[string]any{}},
		"wrong media":      {"kind": "mock.video", "params": map[string]any{}, "inputs": map[string]any{"start_image": []any{map[string]any{"job": linked.ID}}}},
		"unknown item":     {"kind": "mock.image", "params": map[string]any{"prompt": "x"}, "inputs": map[string]any{"image": []any{map[string]any{"item": 999}}}},
		"item and job":     {"kind": "mock.image", "params": map[string]any{"prompt": "x"}, "inputs": map[string]any{"image": []any{map[string]any{"item": upload["id"], "job": first}}}},
		"too many":         {"kind": "mock.image", "params": map[string]any{"prompt": "x"}, "count": 999},
		"negative count":   {"kind": "mock.image", "params": map[string]any{"prompt": "x"}, "count": -5},
		"item with output": {"kind": "mock.image", "params": map[string]any{"prompt": "x"}, "inputs": map[string]any{"image": []any{map[string]any{"item": upload["id"], "output": 1}}}},
		"unknown role":     {"kind": "mock.image", "params": map[string]any{"prompt": "x"}, "inputs": map[string]any{"image": []any{map[string]any{"item": upload["id"], "role": "boss"}}}},
		"role not a text":  {"kind": "mock.image", "params": map[string]any{"prompt": "x"}, "inputs": map[string]any{"image": []any{map[string]any{"item": upload["id"], "role": 3}}}},
		"negative output":  {"kind": "mock.video", "params": map[string]any{}, "inputs": map[string]any{"start_image": []any{map[string]any{"job": first, "output": -1}}}},
	} {
		if code, out := f.json("POST", "/api/jobs", body); code != 400 {
			t.Errorf("%s: %d %v", name, code, out)
		}
	}
}

func TestJobListCancelMoveRetry(t *testing.T) {
	f, q := newJobFixture(t)
	ctx := context.Background()
	add := func(state string) int64 {
		id, _ := f.lib.Store.AddJob(ctx, store.Job{Kind: "mock.image", Worker: "mock", Params: json.RawMessage(`{"prompt":"x"}`), State: state}, nil)
		return id
	}
	done, a, b := add("done"), add("queued"), add("queued")
	_, out := f.json("GET", "/api/jobs", nil)
	if jobs := out["jobs"].([]any); len(jobs) != 3 || jobs[0].(map[string]any)["id"] != float64(a) {
		t.Fatalf("jobs %v", out)
	}
	if code, _ := f.json("POST", "/api/jobs/"+itoa(b)+"/move", map[string]any{"before": a}); code != 200 {
		t.Fatalf("move: %d", code)
	}
	if queued, _ := f.lib.Store.Queued(ctx); queued[0].ID != b {
		t.Fatalf("order after move: %d first", queued[0].ID)
	}
	if code, _ := f.json("POST", "/api/jobs/"+itoa(done)+"/move", map[string]any{"before": nil}); code != 409 {
		t.Fatalf("move a finished job: %d", code)
	}
	if code, _ := f.json("DELETE", "/api/jobs/"+itoa(a), nil); code != 200 || q.cancelled[0] != a {
		t.Fatalf("cancel: %d %v", code, q.cancelled)
	}
	q.cancelErr = store.ErrState
	if code, _ := f.json("DELETE", "/api/jobs/"+itoa(done), nil); code != 409 {
		t.Fatalf("cancel a finished job: %d", code)
	}
	code, out := f.json("POST", "/api/jobs/"+itoa(done)+"/retry", nil)
	if code != 201 || out["id"] == nil {
		t.Fatalf("retry: %d %v", code, out)
	}
	code, out = f.json("POST", "/api/jobs/retry", map[string]any{"jobs": []int64{done, done}})
	if copies, _ := out["jobs"].([]any); code != 201 || len(copies) != 2 {
		t.Fatalf("batch retry: %d %v", code, out)
	}
	if code, _ := f.json("POST", "/api/jobs/retry", map[string]any{"jobs": []int64{}}); code != 400 {
		t.Fatalf("empty batch retry: %d", code)
	}
	if code, _ := f.json("POST", "/api/jobs/"+itoa(b)+"/retry", nil); code != 409 {
		t.Fatalf("retry a queued job: %d", code)
	}
	if code, _ := f.json("GET", "/api/jobs/999", nil); code != 404 {
		t.Fatalf("missing job: %d", code)
	}
}

func TestItemDetailsIncludeTheJob(t *testing.T) {
	f, _ := newJobFixture(t)
	ctx := context.Background()
	upload := f.upload(testmedia.PNG(t, "8x8"))
	uploadID := int64(upload["id"].(float64))
	id, _ := f.lib.Store.AddJob(ctx, store.Job{Kind: "mock.image", Worker: "mock", Params: json.RawMessage(`{"prompt":"x"}`), State: "done"},
		[]store.Input{{Field: "image", ItemID: &uploadID}})
	result, _ := f.lib.Import(ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginJob, JobID: &id})
	code, out := f.json("GET", "/api/items/"+itoa(result.ID), nil)
	job, _ := out["job"].(map[string]any)
	if code != 200 || job == nil || job["kind"] != "mock.image" || len(job["inputs"].([]any)) != 1 {
		t.Fatalf("item: %d %v", code, out)
	}
	code, out = f.json("GET", "/api/jobs/"+itoa(id), nil)
	if code != 200 || len(out["outputs"].([]any)) != 1 {
		t.Fatalf("job outputs: %d %v", code, out)
	}
}

func TestSchedulerPause(t *testing.T) {
	f, q := newJobFixture(t)
	q.worker = "mock"
	code, out := f.json("GET", "/api/scheduler", nil)
	if code != 200 || out["paused"] != false || out["worker"] != "mock" {
		t.Fatalf("state %d %v", code, out)
	}
	code, out = f.json("PUT", "/api/scheduler", map[string]any{"paused": true})
	if code != 200 || !q.paused || out["paused"] != true {
		t.Fatalf("pause %d %v", code, out)
	}
	q.worker = ""
	if _, out = f.json("GET", "/api/scheduler", nil); out["worker"] != nil {
		t.Fatalf("no worker should be null: %v", out)
	}
	if code, _ = f.json("PUT", "/api/scheduler", map[string]any{"paused": "yes"}); code != 400 {
		t.Fatalf("bad body: %d", code)
	}
}
