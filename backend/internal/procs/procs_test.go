package procs

import (
	"context"
	"encoding/json"
	"net"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"labd/internal/workers"
)

func freePort(t *testing.T) int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

func mockSpec(t *testing.T) Spec {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("needs python3")
	}
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "..", "..", "..", "workers")
	return Spec{
		Command: []string{"python3", filepath.Join(root, "mock", "mock_worker.py")},
		Env:     []string{"PYTHONPATH=" + filepath.Join(root, "sdk")},
		Port:    freePort(t),
	}
}

func TestStartStopAndManifest(t *testing.T) {
	p := New(t.TempDir(), map[string]Spec{"mock": mockSpec(t)})
	ctx := context.Background()
	raw, err := p.Manifest(ctx, "mock")
	if err != nil {
		t.Fatal(err)
	}
	var m struct{ Worker string }
	if json.Unmarshal(raw, &m); m.Worker != "mock" {
		t.Fatalf("manifest %s", raw)
	}
	if up, _ := p.Running(ctx, "mock"); up {
		t.Fatal("running before start")
	}
	if err := p.Start(ctx, "mock"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Stop(ctx, "mock") })
	client := workers.New(p.URL("mock"))
	deadline := time.Now().Add(10 * time.Second)
	for {
		if h, err := client.Health(ctx); err == nil && h.Ready {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("mock worker never became ready")
		}
		time.Sleep(50 * time.Millisecond)
	}
	if up, _ := p.Running(ctx, "mock"); !up {
		t.Fatal("not running after start")
	}
	if err := p.Start(ctx, "mock"); err != nil {
		t.Fatalf("second start: %v", err)
	}
	p.StopAll(ctx)
	if up, _ := p.Running(ctx, "mock"); up {
		t.Fatal("running after stop")
	}
	if err := p.Stop(ctx, "mock"); err != nil {
		t.Fatalf("second stop: %v", err)
	}
	if err := p.Start(ctx, "nope"); err == nil {
		t.Fatal("started an unknown worker")
	}
}
