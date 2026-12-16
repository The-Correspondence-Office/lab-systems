package api

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"labd/internal/store"
	"labd/internal/testmedia"
	"labd/internal/training"
)

// notFound asserts that each request of bob answers 404.
func notFound(t *testing.T, f *fixture, requests ...[2]string) {
	t.Helper()
	for _, req := range requests {
		var body any
		if req[0] != "GET" && req[0] != "DELETE" {
			body = map[string]any{}
		}
		if code, out := f.json(req[0], req[1], body); code != http.StatusNotFound {
			t.Errorf("%s %s: %d %v", req[0], req[1], code, out)
		}
	}
}

func TestUsersSeeOnlyTheirOwnGalleryAndJobs(t *testing.T) {
	f, q := newJobFixture(t)
	bob := f.as(f.addUser("bob", "password", false))
	upload := f.upload(testmedia.PNG(t, "8x8"))
	item := itoa(int64(upload["id"].(float64)))
	_, out := f.json("POST", "/api/jobs", map[string]any{"kind": "mock.image", "params": map[string]any{"prompt": "secret"}})
	job := itoa(int64(out["jobs"].([]any)[0].(float64)))

	if _, out := bob.json("GET", "/api/items", nil); len(out["items"].([]any)) != 0 {
		t.Fatal("bob sees the admin's items:", out)
	}
	notFound(t, bob, [2]string{"GET", "/api/items/" + item}, [2]string{"GET", "/media/" + item}, [2]string{"GET", "/thumbs/" + item},
		[2]string{"DELETE", "/api/items/" + item}, [2]string{"GET", "/api/jobs/" + job}, [2]string{"DELETE", "/api/jobs/" + job},
		[2]string{"POST", "/api/jobs/" + job + "/retry"})
	if code, _ := bob.json("PUT", "/api/items/"+item+"/favorite", map[string]any{"favorite": true}); code != http.StatusNotFound {
		t.Error("bob marks the admin's item:", code)
	}
	for _, input := range []map[string]any{{"item": upload["id"]}, {"job": out["jobs"].([]any)[0], "output": 0}} {
		if code, _ := bob.json("POST", "/api/jobs", map[string]any{"kind": "mock.video", "inputs": map[string]any{"start_image": []any{input}}}); code != http.StatusBadRequest {
			t.Error("bob uses the admin's data as input:", input, code)
		}
	}
	if len(q.cancelled) != 0 {
		t.Fatal("bob cancelled:", q.cancelled)
	}

	// The queue is shared but anonymized.
	_, list := bob.json("GET", "/api/jobs", nil)
	jobs := list["jobs"].([]any)
	if len(jobs) != 1 {
		t.Fatal(list)
	}
	other := jobs[0].(map[string]any)
	if other["other"] != true || other["params"] != nil || other["inputs"] != nil || other["kind"] != "mock.image" {
		t.Fatal("the queue shows another user's job:", other)
	}
	if _, list := f.json("GET", "/api/jobs", nil); list["jobs"].([]any)[0].(map[string]any)["params"] == nil {
		t.Fatal("the owner does not see their params")
	}
	if code, _ := bob.json("PUT", "/api/scheduler", map[string]any{"paused": true}); code != http.StatusForbidden {
		t.Fatal("bob pauses the queue:", code)
	}
}

func TestOnlyAdminsControlOtherUsersJobs(t *testing.T) {
	f, q := newJobFixture(t)
	bob := f.as(f.addUser("bob", "password", false))
	queue := func(g *fixture) int64 {
		_, out := g.json("POST", "/api/jobs", map[string]any{"kind": "mock.image", "params": map[string]any{"prompt": "x"}})
		return int64(out["jobs"].([]any)[0].(float64))
	}
	adminJob, bobFirst, bobSecond := queue(f), queue(bob), queue(bob)
	if code, _ := bob.json("POST", "/api/jobs/"+itoa(bobSecond)+"/move", map[string]any{"before": adminJob}); code != http.StatusForbidden {
		t.Fatal("bob jumps ahead of the admin's job:", code)
	}
	if code, _ := bob.json("POST", "/api/jobs/"+itoa(bobSecond)+"/move", map[string]any{"before": bobFirst}); code != http.StatusOK {
		t.Fatal("bob reorders his own jobs:", code)
	}
	if code, _ := f.json("DELETE", "/api/jobs/"+itoa(bobFirst), nil); code != http.StatusOK || len(q.cancelled) != 1 {
		t.Fatal("the admin cancels bob's job:", code)
	}
}

func TestUsersSeeOnlyTheirOwnTraining(t *testing.T) {
	f, _ := newTrainingFixture(t)
	bob := f.as(f.addUser("bob", "password", false))
	d := apiDatasetImage(t, f)
	ds := "/api/training/datasets/" + d.ID
	if _, out := bob.json("GET", "/api/training/datasets", nil); len(out["datasets"].([]any)) != 0 {
		t.Fatal("bob sees the admin's dataset:", out)
	}
	notFound(t, bob, [2]string{"GET", ds}, [2]string{"PUT", ds}, [2]string{"DELETE", ds}, [2]string{"POST", ds + "/train"},
		[2]string{"GET", ds + "/images/" + d.Images[0].ID}, [2]string{"POST", ds + "/suggest"})
	if res, _ := bob.do("POST", ds+"/images?name=x.png", strings.NewReader("x")); res.StatusCode != http.StatusNotFound {
		t.Fatal("bob uploads into the admin's dataset:", res.StatusCode)
	}

	id, p := checkpointJob(t, f)
	run := "/api/training/runs/" + itoa(id)
	notFound(t, bob, [2]string{"GET", run + "/checkpoints"}, [2]string{"GET", run + "/previews"}, [2]string{"POST", run + "/resume"})
	if _, out := bob.json("GET", "/api/training/runs", nil); len(out["runs"].([]any)) != 0 {
		t.Fatal("bob sees the admin's runs:", out)
	}

	l := apiLoRA(t, f, id, p)
	if _, out := bob.json("GET", "/api/training/loras", nil); len(out["loras"].([]any)) != 0 {
		t.Fatal("bob sees the admin's LoRA:", out)
	}
	notFound(t, bob, [2]string{"GET", "/api/training/loras/" + l.ID + "/download"})
	if _, out := f.json("GET", "/api/training/loras", nil); len(out["loras"].([]any)) != 1 {
		t.Fatal("the admin does not see their LoRA:", out)
	}
}

// apiLoRA publishes a tiny LoRA as the result of training job id.
func apiLoRA(t *testing.T, f *fixture, id int64, p training.Params) training.LoRA {
	t.Helper()
	dir := t.TempDir()
	header := []byte(`{"a.lora_A.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)
	raw := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	raw = append(append(raw, header...), 0, 0, 0, 0)
	os.WriteFile(filepath.Join(dir, "final.safetensors"), raw, 0o600)
	l, err := f.lib.Training.ImportLoRA(id, p, dir, "final.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	return l
}

func TestUsersGenerateOnlyWithTheirOwnLoRAs(t *testing.T) {
	f, _ := newJobFixture(t)
	bob := f.as(f.addUser("bob", "password", false))
	d := apiDatasetImage(t, f)
	snap, _ := f.lib.Training.Snapshot(d.ID, d.Revision)
	raw, _ := json.Marshal(training.Params{Config: snap.Config, Dataset: snap.ID})
	id, _ := f.lib.Store.AddJob(context.Background(), store.Job{Kind: "moss.train", Worker: "moss-train", State: "done", Params: raw}, nil)
	l := apiLoRA(t, f, id, training.Params{Config: snap.Config, Dataset: snap.ID})
	image := f.upload(testmedia.PNG(t, "8x8"))
	request := func(g *fixture) int {
		code, _ := g.json("POST", "/api/jobs", map[string]any{"kind": "mock.video",
			"params": map[string]any{"trained_loras": []any{map[string]any{"id": l.ID, "strength": 1}}},
			"inputs": map[string]any{"start_image": []any{map[string]any{"item": image["id"]}}}})
		return code
	}
	if code := request(f); code != http.StatusCreated {
		t.Fatal("the owner cannot use their LoRA:", code)
	}
	bobImage := bob.upload(testmedia.PNG(t, "8x8"))
	image = bobImage
	if code := request(bob); code != http.StatusBadRequest {
		t.Fatal("bob uses the admin's LoRA:", code)
	}
}

func TestEnhanceUsesOnlyTheUsersImages(t *testing.T) {
	f, _, base := newEnhanceFixture(t)
	bob := f.as(f.addUser("bob", "password", false))
	f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye"}})
	image := f.upload(testmedia.PNG(t, "8x8"))
	code, out := bob.json("POST", "/api/enhance", map[string]any{"kind": "mock.video", "prompt": "a cat",
		"images": []any{map[string]any{"item": image["id"], "label": "Image 1", "role": "style"}}})
	if code != http.StatusBadRequest || !strings.Contains(fmt.Sprint(out["error"]), "not found") {
		t.Fatal("bob's prompt saw the admin's image:", code, out)
	}
	if code, _ := bob.json("POST", "/api/enhance/models", map[string]any{"base_url": ""}); code != http.StatusForbidden {
		t.Fatal("bob makes the server call a model list:", code)
	}
}
