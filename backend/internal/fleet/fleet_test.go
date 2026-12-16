package fleet

import (
	"context"
	"strings"
	"testing"

	"labd/internal/config"
	"labd/internal/kinds"
)

func TestRoutesByWorkerType(t *testing.T) {
	var calls []string
	run := func(_ context.Context, args ...string) ([]byte, error) {
		calls = append(calls, strings.Join(args, " "))
		if args[0] == "container" {
			return []byte("false\n"), nil
		}
		return nil, nil
	}
	cfg := config.Config{Workers: []config.Worker{
		{Name: "gpu", Image: "localhost/gpu:latest", Port: 18101},
		{Name: "local", Command: []string{"true"}, Port: 18102},
	}}
	f := New(cfg, "/work", "/repo", run)
	ctx := context.Background()
	if up, err := f.Running(ctx, "gpu"); err != nil || up || len(calls) != 1 {
		t.Fatalf("podman route: %v %v %v", up, err, calls)
	}
	if up, err := f.Running(ctx, "local"); err != nil || up || len(calls) != 1 {
		t.Fatalf("process route: %v %v %v", up, err, calls)
	}
	if _, err := f.Running(ctx, "nope"); err == nil {
		t.Fatal("unknown worker accepted")
	}
	if f.URL("gpu") != "http://127.0.0.1:18101" || f.URL("local") != "http://127.0.0.1:18102" {
		t.Fatalf("urls %s %s", f.URL("gpu"), f.URL("local"))
	}
	if got := f.Names(); len(got) != 2 || got[0] != "gpu" {
		t.Fatalf("names %v", got)
	}
}

func TestSyncKindsFollowsImageChanges(t *testing.T) {
	imageID, title := "one", "First"
	run := func(_ context.Context, args ...string) ([]byte, error) {
		switch args[0] {
		case "image":
			return []byte(imageID), nil
		case "run":
			return []byte(`{"worker":"gpu","kinds":[{"id":"gpu.image","title":"` + title + `","output":"image","params":{"type":"object"}}]}`), nil
		}
		return nil, nil
	}
	f := New(config.Config{Workers: []config.Worker{{Name: "gpu", Image: "localhost/gpu:latest", Port: 18101}}}, "/work", "/repo", run)
	reg, _ := kinds.Load(nil)
	ctx := context.Background()
	if errs := f.SyncKinds(ctx, reg); len(errs) != 0 {
		t.Fatal(errs)
	}
	if k, ok := reg.Kind("gpu.image"); !ok || k.Title != "First" {
		t.Fatalf("kind %+v %v", k, ok)
	}
	imageID, title = "two", "Second"
	f.SyncKinds(ctx, reg)
	if k, _ := reg.Kind("gpu.image"); k.Title != "Second" {
		t.Fatalf("not refreshed: %+v", k)
	}
}
