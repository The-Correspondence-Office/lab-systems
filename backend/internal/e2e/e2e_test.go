// Package e2e runs labd's parts against the real mock worker process.
package e2e

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"
	"time"

	"labd/internal/api"
	"labd/internal/auth"
	"labd/internal/kinds"
	"labd/internal/library"
	"labd/internal/procs"
	"labd/internal/scheduler"
	"labd/internal/testmedia"
	"labd/internal/workers"
)

func TestMockWorkerEndToEnd(t *testing.T) {
	testmedia.Need(t)
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("needs python3")
	}
	ctx, cancel := context.WithCancel(context.Background())
	lib, err := library.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "..", "..", "..", "workers")
	l, _ := net.Listen("tcp", "127.0.0.1:0")
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()
	runner := procs.New(filepath.Join(lib.Dir, "work"), map[string]procs.Spec{"mock": {
		Command: []string{"python3", filepath.Join(root, "mock", "mock_worker.py")},
		Env:     []string{"PYTHONPATH=" + filepath.Join(root, "sdk")},
		Port:    port,
	}})
	manifest, err := runner.Manifest(ctx, "mock")
	if err != nil {
		t.Fatal(err)
	}
	reg, err := kinds.Load(map[string][]byte{"mock": manifest})
	if err != nil {
		t.Fatal(err)
	}
	sched := scheduler.New(lib, reg, map[string]scheduler.Worker{"mock": workers.New(runner.URL("mock"))}, runner,
		scheduler.Config{Poll: 20 * time.Millisecond, ReadyPoll: 20 * time.Millisecond, StartTimeout: 20 * time.Second,
			IdleStop: time.Hour, Stall: time.Minute})
	stopped := make(chan struct{})
	go func() { sched.Run(ctx); close(stopped) }()
	auth.Iterations = 1000
	user, err := lib.Store.CreateUser(ctx, "e2e", auth.HashPassword("e2e password"), false)
	if err != nil {
		t.Fatal(err)
	}
	key, keyHash := auth.NewToken(auth.KeyPrefix)
	if _, err := lib.Store.CreateKey(ctx, user.ID, "e2e", auth.KeyHint(key), keyHash); err != nil {
		t.Fatal(err)
	}
	handler := api.New(api.Options{Lib: lib, Kinds: reg, Queue: sched})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Header.Set("Authorization", "Bearer "+key) // a bot with an API key
		handler.ServeHTTP(w, r)
	}))
	t.Cleanup(func() { // in order: no more requests, no more scheduling, then the worker and the database
		srv.Close()
		cancel()
		<-stopped
		runner.Stop(context.Background(), "mock")
		lib.Close()
	})

	post := func(body any) []int64 {
		data, _ := json.Marshal(body)
		res, err := http.Post(srv.URL+"/api/jobs", "application/json", bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		raw, _ := io.ReadAll(res.Body)
		var out struct{ Jobs []int64 }
		if json.Unmarshal(raw, &out); res.StatusCode != 201 {
			t.Fatalf("queue: %d %s", res.StatusCode, raw)
		}
		return out.Jobs
	}
	get := func(path string, out any) {
		res, err := http.Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		json.NewDecoder(res.Body).Decode(out)
	}

	// Two images, then a video from output 0 of the second image, queued before the images exist.
	images := post(map[string]any{"kind": "mock.image", "params": map[string]any{"prompt": "cat", "steps": 2, "step_ms": 10}, "count": 2})
	video := post(map[string]any{"kind": "mock.video", "params": map[string]any{"prompt": "cat walks", "steps": 2, "step_ms": 10, "duration": 1},
		"inputs": map[string]any{"start_image": []any{map[string]any{"job": images[1], "output": 0}}}})[0]
	failing := post(map[string]any{"kind": "mock.image", "params": map[string]any{"prompt": "x", "steps": 3, "fail_at": 2, "step_ms": 10}})[0]

	type jobView struct {
		State   string
		Error   string
		Meta    json.RawMessage
		Outputs []struct{ Media, URL string }
	}
	wait := func(id int64, state string) jobView {
		deadline := time.Now().Add(30 * time.Second)
		for {
			var job jobView
			get("/api/jobs/"+strconv.FormatInt(id, 10), &job)
			if job.State == state {
				return job
			}
			if time.Now().After(deadline) {
				t.Fatalf("job %d: %+v, want %s", id, job, state)
			}
			time.Sleep(50 * time.Millisecond)
		}
	}
	for _, id := range images {
		if job := wait(id, "done"); len(job.Outputs) != 1 || job.Outputs[0].Media != "image" {
			t.Fatalf("image job %d: %+v", id, job)
		}
	}
	if job := wait(video, "done"); job.Outputs[0].Media != "video" {
		t.Fatalf("video job: %+v", job)
	}
	if job := wait(failing, "failed"); job.Error != "planned failure at step 2" {
		t.Fatalf("failing job: %+v", job)
	}
	var page struct{ Items []struct{ Media string } }
	get("/api/items?origin=job", &page)
	if len(page.Items) != 3 || page.Items[0].Media != "video" {
		t.Fatalf("gallery %+v", page)
	}
}
