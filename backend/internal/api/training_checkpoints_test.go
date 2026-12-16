package api

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"labd/internal/store"
	"labd/internal/training"
)

func checkpointJob(t *testing.T, f *fixture) (int64, training.Params) {
	t.Helper()
	d := apiDatasetImage(t, f)
	snap, err := f.lib.Training.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	p := training.Params{Config: snap.Config, Dataset: snap.ID}
	raw, _ := json.Marshal(p)
	id, err := f.lib.Store.AddJob(context.Background(), store.Job{Kind: "moss.train", Worker: "moss-train", State: "queued", Params: raw}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return id, p
}
func apiCheckpoint(t *testing.T, f *fixture, id int64, p training.Params, step int) {
	t.Helper()
	run := filepath.Join(f.lib.Dir, "training", "runs", itoa(id))
	dir := filepath.Join(run, "checkpoints", fmt.Sprintf("step-%09d-%s", step, strings.Repeat("c", 32)))
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	save := func(path string, v any) {
		raw, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	fp := strings.Repeat("a", 64)
	save(filepath.Join(run, "run.json"), map[string]any{"config": p.Config, "dataset": p.Dataset, "fingerprint": fp, "resume_from": p.ResumeFrom})
	header := []byte(`{"layer.lora_A.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)
	data := make([]byte, 8)
	binary.LittleEndian.PutUint64(data, uint64(len(header)))
	data = append(data, header...)
	data = append(data, 0, 0, 0, 0)
	files := map[string]string{}
	for name, raw := range map[string][]byte{"adapter.safetensors": data, "optimizer.pt": []byte("state")} {
		sum := sha256.Sum256(raw)
		files[name] = hex.EncodeToString(sum[:])
		if err := os.WriteFile(filepath.Join(dir, name), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	save(filepath.Join(dir, "manifest.json"), map[string]any{"fingerprint": fp, "step": step, "files": files})
}
func TestTrainingCheckpointAPI(t *testing.T) {
	f, _ := newTrainingFixture(t)
	id, p := checkpointJob(t, f)
	base := "/api/training/runs/" + itoa(id) + "/checkpoints"
	code, out := f.json("GET", base, nil)
	if code != 200 || len(out["checkpoints"].([]any)) != 0 {
		t.Fatalf("pending: %d %v", code, out)
	}
	apiCheckpoint(t, f, id, p, 311)
	code, out = f.json("GET", base, nil)
	if code != 200 {
		t.Fatalf("list %d %v", code, out)
	}
	ck := out["checkpoints"].([]any)[0].(map[string]any)
	if ck["step"] != float64(311) || ck["lora"] != nil || ck["sha256"] == nil || ck["size"] == nil {
		t.Fatal(ck)
	}
	if strings.Contains(fmt.Sprint(out), "optimizer.pt") || strings.Contains(fmt.Sprint(out), "manifest.json") {
		t.Fatal("leaked storage paths")
	}
	code, l := f.json("PUT", base+"/311", map[string]any{"nickname": "favorite"})
	if code != 200 || l["nickname"] != "favorite" || l["name"] != p.Name || l["step"] != float64(311) {
		t.Fatalf("promote %d %v", code, l)
	}
	code, renamed := f.json("PUT", base+"/311", map[string]any{"nickname": "renamed"})
	if code != 200 || l["id"] != renamed["id"] || l["sha256"] != renamed["sha256"] || renamed["name"] != p.Name {
		t.Fatalf("rename %d %v", code, renamed)
	}
	code, out = f.json("GET", base, nil)
	if code != 200 {
		t.Fatal(out)
	}
	linked := out["checkpoints"].([]any)[0].(map[string]any)["lora"].(map[string]any)
	if linked["url"] != l["url"] || linked["nickname"] != "renamed" {
		t.Fatal(linked)
	}
	for _, raw := range []string{`{}`, `null`, `{"nickname":null}`, `{"nickname":""}`, `{"nickname":"  "}`, `{"nickname":"a\nb"}`, `{"nickname":"x","name":"bad"}`, `{"nickname":"x","path":"/tmp"}`, `{"nickname":"x"} {}`, `{"nickname":"a","nickname":"b"}`, `{"Nickname":"favorite"}`, `{"nickname":"first","Nickname":"second"}`} {
		res, body := f.do("PUT", base+"/311", strings.NewReader(raw), "Content-Type", "application/json")
		if res.StatusCode != 400 {
			t.Errorf("accepted body %s: %d %s", raw, res.StatusCode, body)
		}
	}
	for _, selector := range []string{"0", "-1", "0311", "x", "1001", "1"} {
		code, out = f.json("PUT", base+"/"+selector, map[string]any{"nickname": "test"})
		if code != 404 {
			t.Errorf("selector %s: %d %v", selector, code, out)
		}
	}
	for _, job := range []store.Job{
		{Kind: "mock.image", Worker: "mock", Params: json.RawMessage(`{}`), State: "done"},
		{Kind: "moss.train", Worker: "wrong", Params: mustParams(t, p), State: "done"},
	} {
		other, err := f.lib.Store.AddJob(context.Background(), job, nil)
		if err != nil {
			t.Fatal(err)
		}
		url := "/api/training/runs/" + itoa(other) + "/checkpoints"
		if code, _ = f.json("GET", url, nil); code != 404 {
			t.Fatal(code)
		}
	}
	for _, url := range []string{"/api/training/runs/x/checkpoints", "/api/training/runs/999999/checkpoints"} {
		if code, _ = f.json("GET", url, nil); code != 404 {
			t.Fatal(code)
		}
	}
}
func mustParams(t *testing.T, p training.Params) json.RawMessage {
	t.Helper()
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}
func TestTrainingRunHistory(t *testing.T) {
	f, _ := newTrainingFixture(t)
	ctx := context.Background()
	old, _ := checkpointJob(t, f)
	for i := 0; i < 60; i++ {
		if _, err := f.lib.Store.AddJob(ctx, store.Job{Kind: "mock.image", Worker: "mock", State: "done", Params: json.RawMessage(`{}`)}, nil); err != nil {
			t.Fatal(err)
		}
	}
	newest, _ := checkpointJob(t, f)
	code, out := f.json("GET", "/api/training/runs?limit=1", nil)
	if code != 200 {
		t.Fatalf("history %d %v", code, out)
	}
	runs := out["runs"].([]any)
	if len(runs) != 1 || runs[0].(map[string]any)["id"] != float64(newest) || out["next_before"] != float64(newest) {
		t.Fatal(out)
	}
	code, out = f.json("GET", "/api/training/runs?limit=1&before="+itoa(newest), nil)
	if code != 200 || len(out["runs"].([]any)) != 1 || out["runs"].([]any)[0].(map[string]any)["id"] != float64(old) || out["next_before"] != nil {
		t.Fatalf("old run missing %d %v", code, out)
	}
	for _, query := range []string{"limit=0", "limit=101", "limit=x", "before=0", "before=-1", "before=x", "limit=1&limit=2", "path=/tmp"} {
		if code, out = f.json("GET", "/api/training/runs?"+query, nil); code != 400 {
			t.Errorf("bad history query %s: %d %v", query, code, out)
		}
	}
}

func TestTrainingCheckpointRunBoundary(t *testing.T) {
	f, _ := newTrainingFixture(t)
	ctx := context.Background()
	_, p := checkpointJob(t, f)
	for _, tc := range []struct {
		name   string
		params json.RawMessage
		inputs []store.Input
		want   int
	}{
		{name: "invalid frozen params", params: json.RawMessage(`{"name":"bad","dataset":"invalid"}`), want: 409},
		{name: "client inputs", params: mustParams(t, p), inputs: []store.Input{{Field: "injected"}}, want: 404},
	} {
		t.Run(tc.name, func(t *testing.T) {
			id, err := f.lib.Store.AddJob(ctx, store.Job{Kind: "moss.train", Worker: "moss-train", State: "queued", Params: tc.params}, tc.inputs)
			if err != nil {
				t.Fatal(err)
			}
			base := "/api/training/runs/" + itoa(id) + "/checkpoints"
			if code, out := f.json("GET", base, nil); code != tc.want {
				t.Fatalf("list: %d %v", code, out)
			}
			if code, out := f.json("PUT", base+"/1", map[string]any{"nickname": "name"}); code != tc.want {
				t.Fatalf("put: %d %v", code, out)
			}
		})
	}
}
