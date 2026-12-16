package podman

import (
	"context"
	"strings"
	"testing"

	"labd/internal/config"
)

// fakePodman answers podman commands from a small in-memory state.
type fakePodman struct {
	calls      []string
	imageID    string
	containers map[string]string // container name -> image id
	running    map[string]bool
}

func (f *fakePodman) run(_ context.Context, args ...string) ([]byte, error) {
	call := strings.Join(args, " ")
	f.calls = append(f.calls, call)
	if args[0] == "--cdi-spec-dir" {
		args = args[2:]
	}
	name := args[len(args)-1]
	switch {
	case args[0] == "image" && args[1] == "inspect":
		return []byte("sha256:" + f.imageID + "\n"), nil
	case args[0] == "container" && args[1] == "inspect":
		image, ok := f.containers[name]
		if !ok {
			return nil, &ExitError{Code: 125, Stderr: "Error: no such container " + name}
		}
		if strings.Contains(call, "{{.State.Running}}") {
			return []byte(map[bool]string{true: "true\n", false: "false\n"}[f.running[name]]), nil
		}
		return []byte(image + "\n"), nil
	case args[0] == "create":
		f.containers[nameFlag(args)] = f.imageID
	case args[0] == "start":
		f.running[name] = true
	case args[0] == "stop":
		if _, ok := f.containers[name]; !ok {
			return nil, &ExitError{Code: 125, Stderr: "Error: no such container " + name}
		}
		f.running[name] = false
	case args[0] == "rm":
		delete(f.containers, name)
	case args[0] == "run":
		return []byte(`{"worker":"qwen","kinds":[]}`), nil
	}
	return nil, nil
}

func nameFlag(args []string) string {
	for i, a := range args {
		if a == "--name" {
			return args[i+1]
		}
	}
	return ""
}

func newPodman(t *testing.T) (*Podman, *fakePodman) {
	t.Helper()
	fake := &fakePodman{imageID: "sha-1", containers: map[string]string{}, running: map[string]bool{}}
	cfg := config.Config{CDISpecDir: "/cdi", Workers: []config.Worker{
		{Name: "qwen", Image: "localhost/lab-worker-qwen:latest", Port: 18101, GPU: true,
			Mounts: []string{"/mnt/models:/models:ro"}, Env: []string{"HF_HUB_OFFLINE=1"}},
		{Name: "mock", Command: []string{"python3"}, Port: 18100},
	}}
	return New(cfg, "/data/work", fake.run), fake
}

func TestStartCreatesTheContainerOnce(t *testing.T) {
	p, fake := newPodman(t)
	ctx := context.Background()
	if up, err := p.Running(ctx, "qwen"); err != nil || up {
		t.Fatalf("running before start: %v %v", up, err)
	}
	if err := p.Start(ctx, "qwen"); err != nil {
		t.Fatal(err)
	}
	create := find(fake.calls, "create")
	for _, want := range []string{
		"--cdi-spec-dir /cdi create --name lab-worker-qwen --label lab.worker=qwen",
		"-p 127.0.0.1:18101:8000", "-v /data/work:/lab/work", "-e LAB_PORT=8000", "-e LAB_HOST=0.0.0.0", "-e LAB_WORK=/lab/work",
		"--device nvidia.com/gpu=all", "--security-opt label=disable", "--init", "-v /mnt/models:/models:ro", "-e HF_HUB_OFFLINE=1",
		"sha-1 serve",
	} {
		if !strings.Contains(create, want) {
			t.Errorf("create misses %q:\n%s", want, create)
		}
	}
	if up, _ := p.Running(ctx, "qwen"); !up {
		t.Fatal("not running after start")
	}
	if start := find(fake.calls, "start lab-worker-qwen"); !strings.HasPrefix(start, "--cdi-spec-dir /cdi start") {
		t.Fatalf("start without the CDI folder: %q", start)
	}
	p.Stop(ctx, "qwen")
	fake.calls = nil
	p.Start(ctx, "qwen")
	if find(fake.calls, "create") != "" {
		t.Fatalf("created again with the same image: %v", fake.calls)
	}
}

func TestStartRecreatesAfterAnImageChange(t *testing.T) {
	p, fake := newPodman(t)
	ctx := context.Background()
	p.Start(ctx, "qwen")
	p.Stop(ctx, "qwen")
	fake.imageID = "sha-2"
	fake.calls = nil
	if err := p.Start(ctx, "qwen"); err != nil {
		t.Fatal(err)
	}
	if find(fake.calls, "rm --force --ignore lab-worker-qwen") == "" || find(fake.calls, "create") == "" {
		t.Fatalf("not recreated: %v", fake.calls)
	}
}

func TestStopAndRemoveTolerateMissingContainers(t *testing.T) {
	p, _ := newPodman(t)
	ctx := context.Background()
	if err := p.Stop(ctx, "qwen"); err != nil {
		t.Fatalf("stop missing: %v", err)
	}
	if err := p.Remove(ctx, "qwen"); err != nil {
		t.Fatalf("remove missing: %v", err)
	}
	if err := p.Start(ctx, "mock"); err == nil {
		t.Fatal("started a process worker with podman")
	}
}

func TestManifestIsCachedPerImage(t *testing.T) {
	p, fake := newPodman(t)
	ctx := context.Background()
	for range 2 {
		m, err := p.Manifest(ctx, "qwen")
		if err != nil || !strings.Contains(string(m), `"worker":"qwen"`) {
			t.Fatalf("manifest %s %v", m, err)
		}
	}
	if runs := strings.Count(strings.Join(fake.calls, "\n"), "run --rm --network none"); runs != 1 {
		t.Fatalf("manifest ran %d times: %v", runs, fake.calls)
	}
}

func find(calls []string, part string) string {
	for _, c := range calls {
		if strings.Contains(c, part) {
			return c
		}
	}
	return ""
}
