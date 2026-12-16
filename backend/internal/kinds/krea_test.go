package kinds

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestKreaManifestModelDefaults(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 required for manifest test")
	}
	root, err := filepath.Abs("../../../workers")
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(python, filepath.Join(root, "krea", "krea_worker.py"), "manifest")
	cmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "sdk")+string(os.PathListSeparator)+filepath.Join(root, "comfy")+string(os.PathListSeparator)+filepath.Join(root, "moss"))
	manifest, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("manifest: %v %s", err, manifest)
	}
	r, err := Load(map[string][]byte{"krea": manifest})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, input, model string
		steps, cfg         float64
	}{
		{"legacy", `{"prompt":"circle"}`, "dark-beast-3", 8, 1},
		{"RAW", `{"prompt":"circle","model":"krea2-raw"}`, "krea2-raw", 52, 4.5},
		{"Turbo", `{"prompt":"circle","model":"krea2-turbo"}`, "krea2-turbo", 8, 1},
		{"explicit RAW", `{"prompt":"circle","model":"krea2-raw","steps":8,"cfg":1}`, "krea2-raw", 8, 1},
		{"partial RAW", `{"prompt":"circle","model":"krea2-raw","steps":7}`, "krea2-raw", 7, 4.5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			jobs, err := r.Prepare("krea.t2i", []byte(tc.input), 1, func() int64 { return 42 })
			if err != nil {
				t.Fatal(err)
			}
			var p map[string]any
			if err := json.Unmarshal(jobs[0], &p); err != nil {
				t.Fatal(err)
			}
			if p["model"] != tc.model || p["steps"] != tc.steps || p["cfg"] != tc.cfg {
				t.Fatalf("prepared: %v", p)
			}
		})
	}
}
