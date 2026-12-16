package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func write(t *testing.T, text string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "workers.toml")
	os.WriteFile(path, []byte(text), 0o644)
	return path
}

func TestLoad(t *testing.T) {
	cfg, err := Load(write(t, `
cdi_spec_dir = "/mnt/lab/cdi"

[[worker]]
name = "qwen"
image = "localhost/lab-worker-qwen:latest"
port = 18101
gpu = true
mounts = ["/mnt/models:/models:ro"]
env = ["HF_HUB_OFFLINE=1"]

[[worker]]
name = "mock"
command = ["python3", "workers/mock/mock_worker.py"]
port = 18100
env = ["PYTHONPATH=workers/sdk"]
`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.CDISpecDir != "/mnt/lab/cdi" || len(cfg.Workers) != 2 {
		t.Fatalf("config %+v", cfg)
	}
	q := cfg.Workers[0]
	if q.Name != "qwen" || !q.Podman() || !q.GPU || q.Port != 18101 || q.Mounts[0] != "/mnt/models:/models:ro" {
		t.Fatalf("qwen %+v", q)
	}
	if m := cfg.Workers[1]; m.Podman() || m.Command[0] != "python3" {
		t.Fatalf("mock %+v", m)
	}
}

func TestLoadRejectsBadConfigs(t *testing.T) {
	for name, text := range map[string]string{
		"duplicate name": "[[worker]]\nname=\"a\"\nimage=\"x\"\nport=1\n[[worker]]\nname=\"a\"\nimage=\"y\"\nport=2\n",
		"duplicate port": "[[worker]]\nname=\"a\"\nimage=\"x\"\nport=1\n[[worker]]\nname=\"b\"\nimage=\"y\"\nport=1\n",
		"image and cmd":  "[[worker]]\nname=\"a\"\nimage=\"x\"\ncommand=[\"y\"]\nport=1\n",
		"neither":        "[[worker]]\nname=\"a\"\nport=1\n",
		"bad name":       "[[worker]]\nname=\"A b\"\nimage=\"x\"\nport=1\n",
		"no port":        "[[worker]]\nname=\"a\"\nimage=\"x\"\n",
		"unknown key":    "[[worker]]\nname=\"a\"\nimage=\"x\"\nport=1\ngpus=true\n",
		"bad mount":      "[[worker]]\nname=\"a\"\nimage=\"x\"\nport=1\nmounts=[\"relative:/x\"]\n",
	} {
		if _, err := Load(write(t, text)); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := Load(filepath.Join(t.TempDir(), "missing.toml")); err == nil || !strings.Contains(err.Error(), "missing.toml") {
		t.Errorf("missing file: %v", err)
	}
}
