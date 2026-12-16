package kinds

import (
	"encoding/json"
	"strings"
	"testing"
)

const mockManifest = `{
  "worker": "mock",
  "kinds": [
    {"id": "mock.image", "title": "Mock image", "form": "mock", "output": "image", "max_runtime_s": 60,
     "params": {"type": "object", "additionalProperties": false, "required": ["prompt"],
       "properties": {"prompt": {"type": "string", "minLength": 1},
                      "seed": {"type": "integer", "minimum": -1, "maximum": 2147483647, "default": -1},
                      "steps": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8}}},
     "inputs": []},
    {"id": "mock.video", "title": "Mock video", "form": "mock", "output": "video",
     "params": {"type": "object", "properties": {"prompt": {"type": "string"}}},
     "inputs": [{"field": "start_image", "media": ["image"], "min": 1, "max": 1},
                {"field": "refs", "media": ["image", "audio"], "min": 0, "max": 3, "roles": ["style", "identity"]}]}
  ]
}`

func registry(t *testing.T) *Registry {
	t.Helper()
	r, err := Load(map[string][]byte{"mock": []byte(mockManifest)})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestLoadAndLookup(t *testing.T) {
	r := registry(t)
	k, ok := r.Kind("mock.image")
	if !ok || k.Worker != "mock" || k.Output != "image" || k.MaxRuntimeS != 60 {
		t.Fatalf("kind %+v %v", k, ok)
	}
	if k, _ := r.Kind("mock.video"); k.MaxRuntimeS != DefaultMaxRuntimeS {
		t.Fatalf("default runtime: %d", k.MaxRuntimeS)
	}
	if got := len(r.All()); got != 2 {
		t.Fatalf("all: %d", got)
	}
	if _, ok := r.Kind("nope"); ok {
		t.Fatal("unknown kind found")
	}
}

func TestLoadRejectsBadManifests(t *testing.T) {
	for name, m := range map[string]string{
		"worker mismatch": strings.Replace(mockManifest, `"worker": "mock"`, `"worker": "other"`, 1),
		"bad schema":      strings.Replace(mockManifest, `"minimum": 1, "maximum": 50`, `"minimum": "x"`, 1),
		"bad output":      strings.Replace(mockManifest, `"output": "image"`, `"output": "text"`, 1),
		"not json":        `{`,
	} {
		if _, err := Load(map[string][]byte{"mock": []byte(m)}); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	_, err := Load(map[string][]byte{"mock": []byte(mockManifest), "copy": []byte(strings.Replace(mockManifest, `"worker": "mock"`, `"worker": "copy"`, 1))})
	if err == nil || !strings.Contains(err.Error(), "already offered by") {
		t.Errorf("duplicate kinds: %v", err)
	}
}

func TestValidateParams(t *testing.T) {
	r := registry(t)
	if err := r.ValidateParams("mock.image", json.RawMessage(`{"prompt":"cat","steps":8}`)); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{`{"steps":8}`, `{"prompt":"cat","steps":99}`, `{"prompt":"cat","extra":1}`, `[]`, `{`} {
		if err := r.ValidateParams("mock.image", json.RawMessage(bad)); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
	if err := r.ValidateParams("nope", json.RawMessage(`{}`)); err == nil {
		t.Error("accepted unknown kind")
	}
}

func TestCheckInputs(t *testing.T) {
	r := registry(t)
	k, _ := r.Kind("mock.video")
	img, audio := Entry{Media: "image"}, Entry{Media: "audio", Role: "identity"}
	ok := map[string][]Entry{"start_image": {img}, "refs": {audio, img}}
	if err := CheckInputs(k, ok); err != nil {
		t.Fatal(err)
	}
	for name, in := range map[string]map[string][]Entry{
		"missing required":     {"refs": {img}},
		"too many":             {"start_image": {img, img}},
		"wrong media":          {"start_image": {{Media: "video"}}},
		"unknown field":        {"start_image": {img}, "other": {img}},
		"unknown role":         {"start_image": {img}, "refs": {{Media: "image", Role: "boss"}}},
		"role on no-role slot": {"start_image": {{Media: "image", Role: "style"}}},
	} {
		if err := CheckInputs(k, in); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestExpandResolvesSeeds(t *testing.T) {
	r := registry(t)
	k, _ := r.Kind("mock.image")
	next := int64(100)
	random := func() int64 { next++; return next }

	got, err := r.Prepare(k.ID, json.RawMessage(`{"prompt":"cat","seed":-1,"steps":8}`), 3, random)
	if err != nil {
		t.Fatal(err)
	}
	seeds := []int64{}
	for _, p := range got {
		var v struct{ Seed int64 }
		json.Unmarshal(p, &v)
		seeds = append(seeds, v.Seed)
	}
	if len(seeds) != 3 || seeds[0] != 101 || seeds[1] != 102 || seeds[2] != 103 {
		t.Fatalf("random seeds %v", seeds)
	}
	got, _ = r.Prepare(k.ID, json.RawMessage(`{"prompt":"cat","seed":7,"steps":8}`), 2, random)
	if string(got[0]) != `{"prompt":"cat","seed":7,"steps":8}` || string(got[1]) != `{"prompt":"cat","seed":8,"steps":8}` {
		t.Fatalf("fixed seeds %s %s", got[0], got[1])
	}
	got, _ = r.Prepare(k.ID, json.RawMessage(`{"prompt":"cat"}`), 1, random)
	if string(got[0]) != `{"prompt":"cat","seed":104,"steps":8}` {
		t.Fatalf("defaults and missing seed %s", got[0])
	}
	if _, err := r.Prepare(k.ID, json.RawMessage(`{"prompt":"cat","seed":2147483647}`), 2, random); err == nil {
		t.Error("a counted-up seed past the maximum was accepted")
	}
	if _, err := r.Prepare(k.ID, json.RawMessage(`null`), 1, random); err == nil {
		t.Error("null params accepted")
	}
	video, _ := r.Kind("mock.video")
	if got, _ := r.Prepare(video.ID, json.RawMessage(`{"prompt":"x"}`), 2, random); string(got[1]) != `{"prompt":"x"}` {
		t.Fatalf("kind without seed %s", got[1])
	}
	for _, count := range []int{0, MaxCount + 1} {
		if _, err := r.Prepare(k.ID, json.RawMessage(`{"prompt":"cat"}`), count, random); err == nil {
			t.Errorf("count %d accepted", count)
		}
	}
}

func TestReplaceUpdatesOneWorker(t *testing.T) {
	r := registry(t)
	newer := strings.Replace(mockManifest, `"title": "Mock video"`, `"title": "Mock video 2"`, 1)
	newer = strings.Replace(newer, `{"id": "mock.image"`, `{"id": "mock.picture"`, 1)
	if err := r.Replace("mock", []byte(newer)); err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Kind("mock.image"); ok {
		t.Fatal("a kind the worker dropped is still there")
	}
	if k, _ := r.Kind("mock.video"); k.Title != "Mock video 2" {
		t.Fatalf("kind not updated: %+v", k)
	}
	if err := r.Replace("mock", []byte(`{`)); err == nil {
		t.Fatal("bad manifest accepted")
	}
	if _, ok := r.Kind("mock.picture"); !ok {
		t.Fatal("a failed replace dropped the old kinds")
	}
	other := strings.Replace(newer, `"worker": "mock"`, `"worker": "copy"`, 1)
	if err := r.Replace("copy", []byte(other)); err == nil {
		t.Fatal("a kind id taken by another worker was accepted")
	}
}

func TestIfThenRules(t *testing.T) {
	m := `{"worker":"w","kinds":[{"id":"w.x","output":"image","params":{"type":"object",
	  "properties":{"profile":{"enum":["standard","turbo"]},"steps":{"type":"integer"}},
	  "allOf":[{"if":{"properties":{"profile":{"enum":["turbo"]}},"required":["profile"]},
	            "then":{"properties":{"steps":{"const":6}}}}]}}]}`
	r, err := Load(map[string][]byte{"w": []byte(m)})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.ValidateParams("w.x", json.RawMessage(`{"profile":"turbo","steps":40}`)); err == nil {
		t.Fatal("turbo with 40 steps accepted")
	}
	for _, ok := range []string{`{"profile":"turbo","steps":6}`, `{"profile":"standard","steps":40}`} {
		if err := r.ValidateParams("w.x", json.RawMessage(ok)); err != nil {
			t.Fatalf("%s: %v", ok, err)
		}
	}
}

func TestAnnotationsForTheFormAreAccepted(t *testing.T) {
	m := `{"worker":"w","kinds":[{"id":"w.x","output":"image","params":{"type":"object",
	  "x-sizes":[{"label":"1:1 · 1 MP","width":1024,"height":1024}],
	  "properties":{"steps":{"type":"integer","examples":[8,20]}}}}]}`
	r, err := Load(map[string][]byte{"w": []byte(m)})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.ValidateParams("w.x", json.RawMessage(`{"steps":12}`)); err != nil {
		t.Fatal(err)
	}
}

func TestPromptSlotsReachTheForm(t *testing.T) {
	m := `{"worker":"w","kinds":[{"id":"w.x","output":"image","params":{"type":"object"},
	  "inputs":[{"field":"image","media":["image"],"min":1,"max":1,"prompts":true}]}]}`
	r, err := Load(map[string][]byte{"w": []byte(m)})
	if err != nil {
		t.Fatal(err)
	}
	k, _ := r.Kind("w.x")
	out, _ := json.Marshal(k.Inputs)
	if !strings.Contains(string(out), `"prompts":true`) {
		t.Fatalf("inputs: %s", out)
	}
}

func TestMaskSlotsCanDrawOnAnotherSlot(t *testing.T) {
	m := `{"worker":"w","kinds":[{"id":"w.x","output":"video","params":{"type":"object"},
	  "inputs":[{"field":"source","media":["image","video"],"min":1,"max":1},
	            {"field":"mask","media":["image","video"],"min":1,"max":1,"draw":{"modes":["mask"],"on":"source"}}]}]}`
	r, err := Load(map[string][]byte{"w": []byte(m)})
	if err != nil {
		t.Fatal(err)
	}
	k, _ := r.Kind("w.x")
	out, _ := json.Marshal(k.Inputs)
	if !strings.Contains(string(out), `"on":"source"`) {
		t.Fatalf("inputs: %s", out)
	}
}
