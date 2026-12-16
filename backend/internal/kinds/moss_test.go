package kinds

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// Exercise the shipped manifest, not a copy of the worker's schema.
func TestMossManifest(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is required for worker manifest tests")
	}
	root, err := filepath.Abs("../../../workers")
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(python, filepath.Join(root, "moss", "moss_worker.py"), "manifest")
	cmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "sdk")+string(os.PathListSeparator)+filepath.Join(root, "comfy"))
	manifest, err := cmd.Output()
	if err != nil {
		t.Fatalf("MOSS manifest: %v", err)
	}
	r, err := Load(map[string][]byte{"moss": manifest})
	if err != nil {
		t.Fatal(err)
	}
	k, ok := r.Kind("moss.t2i")
	if !ok || k.Worker != "moss" || k.Output != "image" || len(k.Inputs) != 0 {
		t.Fatalf("kind: %+v", k)
	}
	if k.Enhance != "moss" {
		t.Errorf("MOSS-specific enhancement: got %q, want moss", k.Enhance)
	}
	for _, length := range []int{16000, 16001} {
		t.Run(fmt.Sprintf("prompt_length_%d", length), func(t *testing.T) {
			raw, err := json.Marshal(map[string]string{"prompt": strings.Repeat("猫", length)})
			if err != nil {
				t.Fatal(err)
			}
			_, err = r.Prepare(k.ID, raw, 1, func() int64 { return 42 })
			if (err == nil) != (length == 16000) {
				t.Errorf("prompt length %d: %v", length, err)
			}
		})
	}
	jobs, err := r.Prepare(k.ID, json.RawMessage(`{"prompt":"a poster"}`), 2, func() int64 { return 42 })
	if err != nil {
		t.Fatal(err)
	}
	var p map[string]any
	if err := json.Unmarshal(jobs[0], &p); err != nil {
		t.Fatal(err)
	}
	if p["profile"] != "standard" {
		t.Errorf("old requests must select standard, got %v", p["profile"])
	}
	for name, want := range map[string]any{"prompt": "a poster", "negative_prompt": "", "width": float64(1024),
		"height": float64(1024), "steps": float64(50), "cfg": float64(3), "seed": float64(42), "model": "auto"} {
		if p[name] != want {
			t.Errorf("%s: got %v, want %v", name, p[name], want)
		}
	}
	if loras, ok := p["loras"].([]any); !ok || len(loras) != 0 {
		t.Errorf("default LoRAs: %v", p["loras"])
	}
	for _, input := range []string{
		`{"prompt":"cat","model":"base"}`,
		`{"prompt":"cat","model":"base","profile":"standard"}`,
	} {
		jobs, err := r.Prepare(k.ID, json.RawMessage(input), 1, func() int64 { return 42 })
		if err != nil {
			t.Fatalf("Base/Standard %s: %v", input, err)
		}
		var got map[string]any
		if err := json.Unmarshal(jobs[0], &got); err != nil {
			t.Fatal(err)
		}
		for name, want := range map[string]any{"model": "base", "profile": "standard", "steps": float64(50), "cfg": float64(3)} {
			if got[name] != want {
				t.Errorf("Base/Standard %s %s: got %v, want %v", input, name, got[name], want)
			}
		}
	}
	for _, bad := range []string{
		`{}`, `{"prompt":""}`, `{"prompt":"cat","width":1000}`, `{"prompt":"cat","height":256}`,
		`{"prompt":"cat","width":2064}`, `{"prompt":"cat","steps":0}`, `{"prompt":"cat","steps":101}`,
		`{"prompt":"cat","cfg":-1}`, `{"prompt":"cat","cfg":21}`, `{"prompt":"cat","model":"unknown"}`,
		`{"prompt":"cat","sampler":"invalid"}`, `{"prompt":"cat","seed":-2}`,
	} {
		if _, err := r.Prepare(k.ID, json.RawMessage(bad), 1, func() int64 { return 42 }); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
	if err := CheckInputs(k, map[string][]Entry{"references": {{Media: "image"}}}); err == nil {
		t.Error("MOSS must reject image references")
	}
	for _, profile := range []string{"sft-4step", "sft-8step", "base-8step", "dmd2-8step"} {
		steps := 8
		if profile == "sft-4step" {
			steps = 4
		}
		input := []byte(fmt.Sprintf(`{"prompt":"cat","profile":%q,"steps":%d,"cfg":1}`, profile, steps))
		jobs, err := r.Prepare(k.ID, input, 1, func() int64 { return 42 })
		if err != nil {
			t.Fatalf("%s: %v", profile, err)
		}
		var got map[string]any
		if err := json.Unmarshal(jobs[0], &got); err != nil {
			t.Fatal(err)
		}
		if got["profile"] != profile || got["model"] != "auto" || got["steps"] != float64(steps) || got["cfg"] != float64(1) {
			t.Fatalf("%s: %v", profile, got)
		}
	}
	for _, bad := range []string{
		`{"prompt":"cat","profile":"unknown"}`,
		`{"prompt":"cat","profile":"sft-4step","cfg":1}`,
		`{"prompt":"cat","profile":"base-8step","steps":8}`,
		`{"prompt":"cat","profile":"sft-4step","steps":3,"cfg":1}`,
		`{"prompt":"cat","profile":"sft-8step","steps":7,"cfg":1}`,
		`{"prompt":"cat","profile":"base-8step","steps":9,"cfg":1}`,
		`{"prompt":"cat","profile":"dmd2-8step","steps":8,"cfg":2}`,
		`{"prompt":"cat","profile":"sft-4step","steps":4,"cfg":1,"negative_prompt":"bad"}`,
	} {
		if _, err := r.Prepare(k.ID, json.RawMessage(bad), 1, func() int64 { return 42 }); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
	// Conditional UI recommendations do not override the API's top-level defaults.
	moody, err := r.Prepare(k.ID, json.RawMessage(`{"prompt":"cat","model":"moody-moss-v1"}`), 1, func() int64 { return 42 })
	if err != nil {
		t.Fatal(err)
	}
	var moodyParams map[string]any
	if err := json.Unmarshal(moody[0], &moodyParams); err != nil {
		t.Fatal(err)
	}
	if moodyParams["steps"] != float64(50) || moodyParams["cfg"] != float64(3) {
		t.Fatalf("Moody API defaults: %v", moodyParams)
	}
	for _, good := range []string{
		`{"prompt":"cat","model":"moody-moss-v1","steps":25,"cfg":3}`,
		`{"prompt":"cat","model":"kromoss-v1"}`,
		`{"prompt":"cat","model":"kromoss-v1","profile":"dmd2-8step","steps":8,"cfg":1}`,
		`{"prompt":"cat","loras":[{"id":"lenovo","strength":0},{"id":"nicegirls","strength":3},{"id":"analog-2000s","strength":0.7}]}`,
	} {
		if _, err := r.Prepare(k.ID, json.RawMessage(good), 1, func() int64 { return 42 }); err != nil {
			t.Errorf("rejected %s: %v", good, err)
		}
	}
	for _, model := range []string{"base", "moody-moss-v1", "kromoss-v1"} {
		for _, profile := range []string{"sft-4step", "sft-8step", "base-8step", "dmd2-8step"} {
			if model == "kromoss-v1" && profile == "dmd2-8step" {
				continue
			}
			bad := fmt.Sprintf(`{"prompt":"cat","model":%q,"profile":%q,"steps":8,"cfg":1}`, model, profile)
			if _, err := r.Prepare(k.ID, json.RawMessage(bad), 1, func() int64 { return 42 }); err == nil {
				t.Errorf("accepted incompatible selection %s", bad)
			}
		}
	}
	for _, loras := range []string{
		`null`, `{}`, `[{}]`, `[{"id":"unknown","strength":0}]`, `[{"id":"lenovo"}]`,
		`[{"id":"lenovo","strength":-0.1}]`, `[{"id":"nicegirls","strength":3.1}]`,
		`[{"id":"lenovo","strength":"0.7"}]`, `[{"id":"lenovo","strength":true}]`,
		`[{"id":"lenovo","strength":null}]`, `[{"id":"lenovo","strength":1,"extra":true}]`,
		`[{"id":"lenovo","strength":1},{"id":"lenovo","strength":0}]`,
		`[{"id":"nicegirls","strength":1},{"id":"nicegirls","strength":1}]`,
		`[{"id":"lenovo","strength":0},{"id":"nicegirls","strength":0},{"id":"analog-2000s","strength":0},{"id":"lenovo","strength":0}]`,
	} {
		bad := `{"prompt":"cat","loras":` + loras + `}`
		if _, err := r.Prepare(k.ID, json.RawMessage(bad), 1, func() int64 { return 42 }); err == nil {
			t.Errorf("accepted malformed LoRAs %s", bad)
		}
	}
}
