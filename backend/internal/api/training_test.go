package api

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"labd/internal/kinds"
	"labd/internal/store"
	"labd/internal/training"
)

const apiTrainManifest = `{"worker":"moss-train","kinds":[{"id":"moss.train","output":"lora","inputs":[],"params":{"type":"object","required":["name","dataset"],"properties":{"name":{"type":"string"},"dataset":{"type":"string"},"steps":{"type":"integer","minimum":1}}}}]}`

func newTrainingFixture(t *testing.T) (*fixture, *fakeQueue) {
	t.Helper()
	reg, err := kinds.Load(map[string][]byte{"moss-train": []byte(apiTrainManifest)})
	if err != nil {
		t.Fatal(err)
	}
	q := &fakeQueue{}
	return newFixtureWith(t, func(o *Options) { o.Kinds = reg; o.Queue = q }), q
}
func apiDataset(t *testing.T, f *fixture) training.Dataset {
	t.Helper()
	code, out := f.json("POST", "/api/training/datasets", map[string]any{"name": "portrait"})
	if code != 201 {
		t.Fatalf("create %d %v", code, out)
	}
	d, err := f.lib.Training.Get(out["id"].(string))
	if err != nil {
		t.Fatal(err)
	}
	return d
}
func apiDatasetImage(t *testing.T, f *fixture) training.Dataset {
	t.Helper()
	d := apiDataset(t, f)
	var b bytes.Buffer
	b.Write(pngForAPI(t))
	res, raw := f.do("POST", "/api/training/datasets/"+d.ID+"/images?name=cat.png", &b)
	if res.StatusCode != 201 {
		t.Fatalf("upload %d %s", res.StatusCode, raw)
	}
	d, _ = f.lib.Training.Get(d.ID)
	return d
}
func pngForAPI(t *testing.T) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewRGBA(image.Rect(0, 0, 16, 8))); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestTrainingDatasetCRUDAndImages(t *testing.T) {
	f, _ := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	base := "/api/training/datasets/" + d.ID
	code, out := f.json("GET", base, nil)
	if code != 200 || out["revision"] != float64(d.Revision) {
		t.Fatalf("get %d %v", code, out)
	}
	image := out["images"].([]any)[0].(map[string]any)
	for _, field := range []string{"url", "thumb"} {
		res, raw := f.do("GET", image[field].(string), nil)
		if res.StatusCode != 200 || len(raw) == 0 {
			t.Fatalf("%s %d %s", field, res.StatusCode, raw)
		}
	}
	edits := []training.ImageEdit{{ID: d.Images[0].ID, Caption: "a cat", Tags: []string{"cat"}}}
	body := map[string]any{"revision": d.Revision, "name": "renamed", "instructions": "notes", "config": d.Config, "images": edits}
	code, out = f.json("PUT", base, body)
	if code != 200 || out["revision"] != float64(d.Revision+1) {
		t.Fatalf("update %d %v", code, out)
	}
	if code, _ = f.json("PUT", base, body); code != 409 {
		t.Fatalf("stale %d", code)
	}
	body["revision"] = d.Revision + 1
	body["images"] = []training.ImageEdit{}
	if code, _ = f.json("PUT", base, body); code != 400 {
		t.Fatalf("missing image %d", code)
	}
	code, out = f.json("DELETE", base+"/images/"+d.Images[0].ID, nil)
	if code != 200 || len(out["images"].([]any)) != 0 {
		t.Fatalf("remove %d %v", code, out)
	}
	if code, _ = f.json("DELETE", base, nil); code != 200 {
		t.Fatalf("delete %d", code)
	}
	if code, _ = f.json("GET", base, nil); code != 404 {
		t.Fatalf("gone %d", code)
	}
	code, out = f.json("GET", "/api/training/datasets", nil)
	if code != 200 || len(out["datasets"].([]any)) != 0 {
		t.Fatalf("list %d %v", code, out)
	}
}

func TestTrainingStrictBodiesLimitsAndOrigins(t *testing.T) {
	f, _ := newTrainingFixture(t)
	for _, raw := range []string{`{"name":"x","path":"/tmp"}`, `{"name":"x"} {}`, `null`, strings.Repeat(" ", maxTrainingJSONBytes) + `{"name":"x"}`} {
		res, body := f.do("POST", "/api/training/datasets", strings.NewReader(raw), "Content-Type", "application/json")
		if res.StatusCode != 400 && res.StatusCode != 413 {
			t.Errorf("bad JSON %d %s", res.StatusCode, body)
		}
	}
	d := apiDataset(t, f)
	base := "/api/training/datasets/" + d.ID
	// Training JSON gets 4 MiB, not the generic API's 64 KiB.
	body := map[string]any{"revision": d.Revision, "name": d.Name, "instructions": "", "config": d.Config, "images": []training.ImageEdit{}}
	raw, _ := json.Marshal(body)
	res, data := f.do("PUT", base, strings.NewReader(strings.Repeat(" ", 1500<<10)+string(raw)), "Content-Type", "application/json")
	if res.StatusCode != 200 {
		t.Fatalf("paired caption body allowance %d %s", res.StatusCode, data)
	}
	res, _ = f.do("POST", base+"/images", bytes.NewReader(pngForAPI(t)), "Origin", "https://evil.invalid")
	if res.StatusCode != 403 {
		t.Fatalf("origin %d", res.StatusCode)
	}
	res, _ = f.do("POST", base+"/images", strings.NewReader("not image"))
	if res.StatusCode != 400 && res.StatusCode != 415 {
		t.Fatalf("invalid image %d", res.StatusCode)
	}
	// No 32-MiB allocation: reject an oversized declared body immediately.
	req, _ := http.NewRequest("POST", f.srv.URL+base+"/images", nil)
	req.ContentLength = training.MaxImageBytes + 1
	req.Header.Set("Authorization", "Bearer "+f.admin.key)
	recorder := &captureResponse{header: http.Header{}}
	New(Options{Lib: f.lib}).ServeHTTP(recorder, req)
	if recorder.code != 413 {
		t.Fatalf("upload limit %d", recorder.code)
	}
}

type captureResponse struct {
	header http.Header
	code   int
}

func (w *captureResponse) Header() http.Header  { return w.header }
func (w *captureResponse) WriteHeader(code int) { w.code = code }
func (w *captureResponse) Write(b []byte) (int, error) {
	if w.code == 0 {
		w.code = 200
	}
	return len(b), nil
}

func TestTrainingQueueResumeAndFreshRetry(t *testing.T) {
	f, q := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	base := "/api/training/datasets/" + d.ID + "/train"
	if code, _ := f.json("POST", base, map[string]any{"revision": d.Revision - 1}); code != 409 {
		t.Fatalf("stale train %d", code)
	}
	code, out := f.json("POST", base, map[string]any{"revision": d.Revision})
	if code != 201 || q.wakes != 1 {
		t.Fatalf("train %d %v wakes %d", code, out, q.wakes)
	}
	id := int64(out["id"].(float64))
	ctx := context.Background()
	job, _ := f.lib.Store.Job(ctx, id)
	var p training.Params
	if err := json.Unmarshal(job.Params, &p); err != nil {
		t.Fatal(err)
	}
	if job.Kind != "moss.train" || job.Worker != "moss-train" || len(job.Inputs) != 0 || p.ResumeFrom != 0 {
		t.Fatalf("job %+v params %+v", job, p)
	}
	if _, err := f.lib.Training.GetSnapshot(p.Dataset); err != nil {
		t.Fatal(err)
	}
	resume := fmt.Sprintf("/api/training/runs/%d/resume", id)
	if code, _ = f.json("POST", resume, map[string]any{}); code != 409 {
		t.Fatalf("active resume %d", code)
	}
	f.lib.Store.Transition(ctx, id, []string{"queued"}, "failed", store.JobUpdate{Finished: true, Error: "interrupted"})
	if code, _ = f.json("POST", resume, map[string]any{}); code != 409 {
		t.Fatalf("missing state resume %d", code)
	}
	run := filepath.Join(f.lib.Dir, "training", "runs", itoa(id))
	os.MkdirAll(run, 0755)
	os.WriteFile(filepath.Join(run, "checkpoint.safetensors"), []byte("checkpoint"), 0600)
	code, out = f.json("POST", resume, map[string]any{})
	if code != 201 {
		t.Fatalf("resume %d %v", code, out)
	}
	resumed := int64(out["id"].(float64))
	copy, _ := f.lib.Store.Job(ctx, resumed)
	var cp training.Params
	json.Unmarshal(copy.Params, &cp)
	if cp.ResumeFrom != id || !cp.Config.Equal(p.Config) || cp.Dataset != p.Dataset {
		t.Fatalf("resumed %+v", cp)
	}
	f.lib.Store.Transition(ctx, resumed, []string{"queued"}, "cancelled", store.JobUpdate{Finished: true})
	code, out = f.json("POST", "/api/jobs/"+itoa(resumed)+"/retry", nil)
	if code != 201 {
		t.Fatalf("retry %d %v", code, out)
	}
	fresh, _ := f.lib.Store.Job(ctx, int64(out["id"].(float64)))
	json.Unmarshal(fresh.Params, &cp)
	if cp.ResumeFrom != 0 {
		t.Fatal("generic retry resumed an old run")
	}
}

func TestTrainingLoRACatalogAndDownload(t *testing.T) {
	f, _ := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	snap, err := f.lib.Training.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	header := []byte(`{"a.lora_A.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint64(raw, uint64(len(header)))
	raw = append(raw, header...)
	raw = append(raw, 0, 0, 0, 0)
	os.WriteFile(filepath.Join(dir, "final.safetensors"), raw, 0600)
	l, err := f.lib.Training.ImportLoRA(5, training.Params{Config: snap.Config, Dataset: snap.ID}, dir, "final.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	code, out := f.json("GET", "/api/training/loras", nil)
	if code != 200 || len(out["loras"].([]any)) != 1 {
		t.Fatalf("catalog %d %v", code, out)
	}
	url := out["loras"].([]any)[0].(map[string]any)["url"].(string)
	res, data := f.do("GET", url, nil)
	if res.StatusCode != 200 || !bytes.Equal(data, raw) || !strings.Contains(res.Header.Get("Content-Disposition"), l.ID+".safetensors") {
		t.Fatalf("download %d %s", res.StatusCode, data)
	}
	if code, _ = f.json("GET", "/api/training/loras/unknown/download", nil); code != 404 {
		t.Fatalf("missing LoRA %d", code)
	}
}

func TestTrainingResumeAcceptsNoPayload(t *testing.T) {
	f, _ := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	code, out := f.json("POST", "/api/training/datasets/"+d.ID+"/train", map[string]any{"revision": d.Revision})
	if code != 201 {
		t.Fatal(code, out)
	}
	id := int64(out["id"].(float64))
	res, _ := f.do("POST", "/api/training/runs/"+itoa(id)+"/resume", nil)
	if res.StatusCode != 409 {
		t.Fatalf("bodyless resume should reach job-state validation, got %d", res.StatusCode)
	}
}

func TestGenericQueueRejectsTrainingLifecycleBypass(t *testing.T) {
	f, q := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	snap, err := f.lib.Training.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	for _, resume := range []int64{0, 123} {
		p := training.Params{Config: snap.Config, Dataset: snap.ID, ResumeFrom: resume}
		code, out := f.json("POST", "/api/jobs", map[string]any{"kind": "moss.train", "params": p})
		if code != 400 || !strings.Contains(fmt.Sprint(out["error"]), "/api/training/") {
			t.Errorf("generic training queue %d: %d %v", resume, code, out)
		}
	}
	jobs, err := f.lib.Store.Jobs(context.Background(), 0, 50)
	if err != nil || len(jobs) != 0 || q.wakes != 0 {
		t.Fatalf("queued training through generic endpoint: %+v %v wakes %d", jobs, err, q.wakes)
	}
}

func TestTrainingRejectedQueueDoesNotLeakSnapshots(t *testing.T) {
	for _, mode := range []string{"missing kind", "invalid contract", "invalid config schema", "enqueue failure"} {
		t.Run(mode, func(t *testing.T) {
			f, _ := newTrainingFixture(t)
			d := apiDatasetImage(t, f)
			server := f.srv.Config.Handler.(*Server)
			switch mode {
			case "missing kind":
				server.kinds, _ = kinds.Load(nil)
			case "invalid contract":
				if err := server.kinds.Replace("moss-train", []byte(strings.Replace(apiTrainManifest, `"output":"lora"`, `"output":"image"`, 1))); err != nil {
					t.Fatal(err)
				}
			case "invalid config schema":
				if err := server.kinds.Replace("moss-train", []byte(strings.Replace(apiTrainManifest, `"minimum":1`, `"minimum":1,"maximum":1`, 1))); err != nil {
					t.Fatal(err)
				}
			case "enqueue failure":
				if err := f.lib.Store.Close(); err != nil {
					t.Fatal(err)
				}
			}
			if mode != "enqueue failure" {
				// Preflight must reject before touching/copying source images.
				path, err := f.lib.Training.ImagePath(d.ID, d.Images[0].ID)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.Remove(path); err != nil {
					t.Fatal(err)
				}
			}
			code, out := f.json("POST", "/api/training/datasets/"+d.ID+"/train", map[string]any{"revision": d.Revision})
			want := 400
			if mode == "enqueue failure" {
				want = 500
			}
			if code != want {
				t.Fatalf("rejection: %d %v", code, out)
			}
			entries, err := os.ReadDir(filepath.Join(f.lib.Dir, "training", "snapshots"))
			if err != nil || len(entries) != 0 {
				t.Fatalf("leaked rejected snapshot: %v %v", entries, err)
			}
		})
	}
}

func TestTrainingContinueToMoreSteps(t *testing.T) {
	f, _ := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	code, out := f.json("POST", "/api/training/datasets/"+d.ID+"/train", map[string]any{"revision": d.Revision})
	if code != 201 {
		t.Fatal(code, out)
	}
	id := int64(out["id"].(float64))
	ctx := context.Background()
	job, _ := f.lib.Store.Job(ctx, id)
	var p training.Params
	json.Unmarshal(job.Params, &p)
	f.lib.Store.Transition(ctx, id, []string{"queued"}, "done", store.JobUpdate{Finished: true})
	run := filepath.Join(f.lib.Dir, "training", "runs", itoa(id))
	os.MkdirAll(run, 0755)
	os.WriteFile(filepath.Join(run, "latest.json"), []byte("{}"), 0600)
	resume := fmt.Sprintf("/api/training/runs/%d/resume", id)
	for _, body := range []map[string]any{{}, {"steps": p.Steps}, {"steps": p.Steps - 1}, {"steps": 20001}, {"steps": p.Steps + 1, "rank": 4}} {
		if code, out = f.json("POST", resume, body); code < 400 || code >= 500 {
			t.Errorf("continue %v: %d %v", body, code, out)
		}
	}
	code, out = f.json("POST", resume, map[string]any{"steps": p.Steps + 500})
	if code != 201 {
		t.Fatalf("continue %d %v", code, out)
	}
	next, _ := f.lib.Store.Job(ctx, int64(out["id"].(float64)))
	var np training.Params
	json.Unmarshal(next.Params, &np)
	want := p.Config
	want.Steps += 500
	if np.ResumeFrom != id || np.Dataset != p.Dataset || !np.Config.Equal(want) {
		t.Fatalf("continued %+v", np)
	}
	// The continued run can be retried fresh and resumed again with its own step count.
	f.lib.Store.Transition(ctx, next.ID, []string{"queued"}, "cancelled", store.JobUpdate{Finished: true})
	os.MkdirAll(filepath.Join(f.lib.Dir, "training", "runs", itoa(next.ID)), 0755)
	os.WriteFile(filepath.Join(f.lib.Dir, "training", "runs", itoa(next.ID), "latest.json"), []byte("{}"), 0600)
	if code, out = f.json("POST", "/api/training/runs/"+itoa(next.ID)+"/resume", nil); code != 201 {
		t.Fatalf("resume continued run %d %v", code, out)
	}
	if code, out = f.json("POST", "/api/jobs/"+itoa(next.ID)+"/retry", nil); code != 201 {
		t.Fatalf("retry continued run %d %v", code, out)
	}
}

func TestTrainingCaptionPairs(t *testing.T) {
	f, _ := newTrainingFixture(t)
	s := f.lib.Training
	d := apiDatasetImage(t, f)
	for range 2 {
		var err error
		d, err = s.AddImage(context.Background(), d.ID, "cat.png", bytes.NewReader(pngForAPI(t)))
		if err != nil {
			t.Fatal(err)
		}
	}
	edits := []map[string]any{}
	for i, im := range d.Images {
		edits = append(edits, map[string]any{"id": im.ID, "caption": fmt.Sprintf("short%d", i), "detailed_caption": fmt.Sprintf("detail%d", i), "tags": []string{}})
	}
	edits[1]["detailed_caption"] = " "
	body := map[string]any{"revision": d.Revision, "name": d.Name, "config": d.Config, "images": edits}
	put := func(want int) {
		t.Helper()
		code, out := f.json("PUT", "/api/training/datasets/"+d.ID, body)
		if code != want {
			t.Fatalf("PUT %d %v", code, out)
		}
		if code == 200 {
			d.Revision++
			body["revision"] = d.Revision
		}
	}
	body["caption_mode"] = "random"
	put(400)
	body["caption_mode"] = "mixed"
	edits[0]["detailed_caption"] = strings.Repeat("x", 2001)
	put(400)
	edits[0]["detailed_caption"] = "detail0"
	put(200)
	for _, edit := range edits {
		delete(edit, "detailed_caption")
	}
	delete(body, "caption_mode") // old editor must not erase either field
	put(200)
	for _, tc := range []struct {
		mode string
		want []string
	}{
		{"mixed", []string{"short0", "short1", "detail2"}},
		{"detailed", []string{"detail0", "short1", "detail2"}},
		{"short", []string{"short0", "short1", "short2"}},
	} {
		if tc.mode != "mixed" {
			body["caption_mode"] = tc.mode
			put(200)
		}
		for range 2 {
			snap, err := s.Snapshot(d.ID, d.Revision)
			if err != nil {
				t.Fatal(err)
			}
			snap, err = s.GetSnapshot(snap.ID)
			if err != nil {
				t.Fatal(err)
			}
			raw, _ := json.Marshal(snap)
			if bytes.Contains(raw, []byte("detailed_caption")) || bytes.Contains(raw, []byte("caption_mode")) {
				t.Fatal("dataset fields in worker manifest")
			}
			for i, im := range snap.Images {
				if im.Caption != tc.want[i] {
					t.Fatalf("%s %d: %q", tc.mode, i, im.Caption)
				}
			}
		}
	}
}

func TestTrainingMask(t *testing.T) {
	f, _ := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	path := "/api/training/datasets/" + d.ID + "/images/" + d.Images[0].ID + "/mask"
	var buf bytes.Buffer
	m := image.NewGray(image.Rect(0, 0, 16, 8))
	m.Pix[0] = 255
	if err := png.Encode(&buf, m); err != nil {
		t.Fatal(err)
	}
	for _, req := range []struct {
		method, query string
		status        int
	}{{"PUT", "?revision=2", 200}, {"GET", "", 200}, {"DELETE", "?revision=2", 409}, {"DELETE", "?revision=3", 200}, {"GET", "", 404}} {
		res, raw := f.do(req.method, path+req.query, bytes.NewReader(buf.Bytes()))
		if res.StatusCode != req.status {
			t.Fatalf("%s: %d %s", req.method, res.StatusCode, raw)
		}
	}
}

func TestTrainingDeleteMaskedImageRequiresCurrentRevision(t *testing.T) {
	f, _ := newTrainingFixture(t)
	d := apiDatasetImage(t, f)
	id := d.Images[0].ID
	path := "/api/training/datasets/" + d.ID + "/images/" + id
	var buf bytes.Buffer
	m := image.NewGray(image.Rect(0, 0, 16, 8))
	m.Pix[0] = 255
	if err := png.Encode(&buf, m); err != nil {
		t.Fatal(err)
	}
	saved, err := f.lib.Training.SetMask(d.ID, id, d.Revision, buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	for _, query := range []string{"", fmt.Sprintf("?revision=%d", d.Revision)} {
		if code, _ := f.json("DELETE", path+query, nil); code != 409 {
			t.Fatalf("delete %q: %d", query, code)
		}
	}
	if _, err := f.lib.Training.MaskPNG(d.ID, id); err != nil {
		t.Fatal(err)
	}
	if code, _ := f.json("DELETE", fmt.Sprintf("%s?revision=%d", path, saved.Revision), nil); code != 200 {
		t.Fatalf("current revision: %d", code)
	}
}
