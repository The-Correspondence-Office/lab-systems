package api

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"labd/internal/store"
	"labd/internal/training"
)

func kreaTrainingFixture(t *testing.T) *fixture {
	t.Helper()
	f, _ := newTrainingFixture(t)
	raw := strings.ReplaceAll(apiTrainManifest, "moss", "krea")
	server := f.srv.Config.Handler.(*Server)
	if err := server.kinds.Replace("krea-train", []byte(raw)); err != nil {
		t.Fatal(err)
	}
	return f
}

func TestKreaTrainingLifecycle(t *testing.T) {
	f := kreaTrainingFixture(t)
	d := apiDatasetImage(t, f)
	d.Config.Base = "krea2"
	var err error
	d, err = f.lib.Training.Update(d.ID, d.Revision, d.Name, d.Instructions, d.Config, []training.ImageEdit{{ID: d.Images[0].ID, Caption: "a cat"}})
	if err != nil {
		t.Fatal(err)
	}
	code, out := f.json("POST", "/api/training/datasets/"+d.ID+"/train", map[string]any{"revision": d.Revision})
	if code != 201 {
		t.Fatalf("queue: %d %v", code, out)
	}
	id := int64(out["id"].(float64))
	ctx := context.Background()
	job, _ := f.lib.Store.Job(ctx, id)
	var p training.Params
	if err := json.Unmarshal(job.Params, &p); err != nil {
		t.Fatal(err)
	}
	if job.Kind != "krea.train" || job.Worker != "krea-train" || p.Base != "krea2" || len(job.Inputs) != 0 {
		t.Fatalf("job: %+v, params: %+v", job, p)
	}
	for _, path := range []string{"checkpoints", "previews"} {
		if code, out := f.json("GET", fmt.Sprintf("/api/training/runs/%d/%s", id, path), nil); code != 200 {
			t.Fatalf("%s: %d %v", path, code, out)
		}
	}
	if code, out := f.json("POST", "/api/jobs", map[string]any{"kind": "krea.train", "params": p}); code != 400 || !strings.Contains(fmt.Sprint(out["error"]), "/api/training/") {
		t.Fatalf("generic queue: %d %v", code, out)
	}
	f.lib.Store.Transition(ctx, id, []string{"queued"}, "failed", store.JobUpdate{Finished: true})
	run := filepath.Join(f.lib.Dir, "training", "runs", itoa(id))
	if err := os.MkdirAll(run, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(run, "checkpoint.safetensors"), []byte("checkpoint"), 0600); err != nil {
		t.Fatal(err)
	}
	code, out = f.json("POST", fmt.Sprintf("/api/training/runs/%d/resume", id), map[string]any{})
	if code != 201 {
		t.Fatalf("resume: %d %v", code, out)
	}
	resumed, _ := f.lib.Store.Job(ctx, int64(out["id"].(float64)))
	if err := json.Unmarshal(resumed.Params, &p); err != nil {
		t.Fatal(err)
	}
	if resumed.Kind != "krea.train" || p.ResumeFrom != id {
		t.Fatalf("resumed: %+v %+v", resumed, p)
	}
	code, out = f.json("POST", fmt.Sprintf("/api/jobs/%d/retry", id), nil)
	if code != 201 {
		t.Fatalf("fresh retry: %d %v", code, out)
	}
	fresh, _ := f.lib.Store.Job(ctx, int64(out["id"].(float64)))
	if err := json.Unmarshal(fresh.Params, &p); err != nil {
		t.Fatal(err)
	}
	if fresh.Kind != "krea.train" || p.ResumeFrom != 0 {
		t.Fatalf("fresh: %+v %+v", fresh, p)
	}
}

func TestTrainingRejectsCrossFamilyRunIdentity(t *testing.T) {
	f := kreaTrainingFixture(t)
	p := training.Params{Config: training.DefaultConfig("mismatched"), Dataset: strings.Repeat("a", 32)}
	raw, _ := json.Marshal(p)
	id, err := f.lib.Store.AddJob(context.Background(), store.Job{Kind: "krea.train", Worker: "krea-train", Params: raw, State: "failed"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"previews", "checkpoints"} {
		if code, _ := f.json("GET", fmt.Sprintf("/api/training/runs/%d/%s", id, path), nil); code != 409 {
			t.Fatalf("mismatched %s: %d", path, code)
		}
	}
	if code, _ := f.json("POST", fmt.Sprintf("/api/jobs/%d/retry", id), nil); code != 400 {
		t.Fatalf("mismatched retry: %d", code)
	}
}

func TestKreaRAWPreviewPolicy(t *testing.T) {
	for _, override := range []int{0, 7} {
		t.Run(fmt.Sprint(override), func(t *testing.T) {
			f := kreaTrainingFixture(t)
			id, c, data := previewJob(t, f, func(c *training.Config) { c.Base = "krea2"; c.PreviewSteps = override })
			// previewJob is a MOSS fixture. Bind the same immutable config to a Krea job.
			old, _ := f.lib.Store.Job(context.Background(), id)
			id, err := f.lib.Store.AddJob(context.Background(), store.Job{Kind: "krea.train", Worker: "krea-train", Params: old.Params, State: "queued"}, nil)
			if err != nil {
				t.Fatal(err)
			}
			dir, m := previewSet(t, f, id, 0, c, data)
			steps := override
			if steps == 0 {
				steps = 52
			}
			m["inference_steps"], m["guidance_scale"] = steps, 4.5
			writePreviewManifest(t, dir, m)
			url := fmt.Sprintf("/api/training/runs/%d/previews", id)
			if code, out := f.json("GET", url, nil); code != 200 || len(out["previews"].([]any)) != 1 {
				t.Fatalf("RAW preview: %d %v", code, out)
			}
			m["guidance_scale"] = 3
			writePreviewManifest(t, dir, m)
			if code, _ := f.json("GET", url, nil); code != 400 {
				t.Fatalf("MOSS settings accepted for Krea: %d", code)
			}
		})
	}
}
