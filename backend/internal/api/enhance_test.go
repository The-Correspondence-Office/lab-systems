package api

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"labd/internal/enhancer"
	"labd/internal/kinds"
	"labd/internal/testmedia"
)

const enhanceManifest = `{"worker":"mock","kinds":[
 {"id":"mock.video","title":"Mock video","form":"mock","output":"video","enhance":"h3","params":{"type":"object"},
  "inputs":[{"field":"start_image","media":["image"],"min":0,"max":1}]},
 {"id":"mock.plain","title":"No enhancer","form":"mock","output":"image","params":{"type":"object"}},
 {"id":"mock.moss","title":"Mock MOSS","form":"mock","output":"image","enhance":"moss","params":{"type":"object"}}]}`

type llmLog struct {
	body, auth, answer string
	beforeChat         func()
}

func newEnhanceFixture(t *testing.T) (*fixture, *llmLog, string) {
	t.Helper()
	last := &llmLog{}
	llm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		last.body, last.auth = string(data), r.Header.Get("Authorization")
		if strings.HasSuffix(r.URL.Path, "/models") {
			io.WriteString(w, `{"data":[{"id":"eye","labels":["vision"]}]}`)
			return
		}
		if last.beforeChat != nil {
			last.beforeChat()
		}
		if last.answer != "" {
			io.WriteString(w, last.answer)
			return
		}
		io.WriteString(w, `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Better prompt."}}]}`)
	}))
	t.Cleanup(llm.Close)
	port := llm.Listener.Addr().(*net.TCPAddr).Port
	reg, _ := kinds.Load(map[string][]byte{"mock": []byte(enhanceManifest)})
	f := newFixtureWith(t, func(o *Options) {
		o.Kinds = reg
		o.Enhancer = enhancer.NewClient(&enhancer.Guard{Hosts: []string{"localhost"}, LoopbackPorts: []int{port}})
		o.Settings = enhancer.NewStore(filepath.Join(o.Lib.Dir, "settings.json"))
	})
	return f, last, "http://localhost:" + strconv.Itoa(port) + "/v1"
}

func TestSettings(t *testing.T) {
	f, _, base := newEnhanceFixture(t)
	if code, out := f.json("GET", "/api/settings", nil); code != 200 || out["enhancer"].(map[string]any)["model"] != "" {
		t.Fatalf("empty settings: %d %v", code, out)
	}
	code, out := f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye", "api_key": "secret"}})
	if code != 200 || out["enhancer"].(map[string]any)["has_api_key"] != true || strings.Contains(mustString(out), "secret") {
		t.Fatalf("save: %d %v", code, out)
	}
	// Saving without a key keeps the stored key.
	f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye"}})
	if _, out := f.json("GET", "/api/settings", nil); out["enhancer"].(map[string]any)["has_api_key"] != true {
		t.Fatalf("key lost: %v", out)
	}
	for _, bad := range []map[string]any{
		{"base_url": "http://evil.example/v1", "model": "eye"},
		{"base_url": base, "model": "bad model id"},
	} {
		if code, _ := f.json("PUT", "/api/settings", map[string]any{"enhancer": bad}); code != 400 {
			t.Errorf("accepted %v: %d", bad, code)
		}
	}
	code, out = f.json("POST", "/api/enhance/models", map[string]any{})
	if code != 200 || len(out["models"].([]any)) != 1 {
		t.Fatalf("models: %d %v", code, out)
	}
}

func TestTheAPIKeyOnlyGoesWhereItWasSaved(t *testing.T) {
	f, last, base := newEnhanceFixture(t)
	f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye", "api_key": "secret"}})
	f.json("POST", "/api/enhance/models", map[string]any{"base_url": base + "/other-path"})
	if last.auth != "Bearer secret" {
		t.Fatalf("same origin, other path: auth %q", last.auth)
	}
	other := strings.Replace(base, "http://localhost", "http://LOCALHOST.", 1)
	f.json("POST", "/api/enhance/models", map[string]any{"base_url": other})
	if last.auth != "Bearer secret" {
		t.Fatalf("same host in other spelling: auth %q", last.auth)
	}
	last.auth = ""
	f.json("POST", "/api/enhance/models", map[string]any{"base_url": strings.Replace(base, "http:", "https:", 1)})
	if last.auth == "Bearer secret" {
		t.Fatal("the key went to another scheme")
	}
	// A new URL without a new key drops the stored key.
	f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": strings.Replace(base, "/v1", "/v2", 1), "model": "eye"}})
	if _, out := f.json("GET", "/api/settings", nil); out["enhancer"].(map[string]any)["has_api_key"] != true {
		t.Fatalf("same origin should keep the key: %v", out)
	}
	if code, _ := f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye", "api_key": "two\nlines"}}); code != 400 {
		t.Fatalf("multi-line key: %d", code)
	}
	if res, _ := f.do("POST", "/api/enhance/models", strings.NewReader(`{}`), "Content-Type", "application/json", "Origin", "http://evil.test"); res.StatusCode != 403 {
		t.Fatalf("cross-origin model list: %d", res.StatusCode)
	}
}

func TestEnhanceRoute(t *testing.T) {
	f, last, base := newEnhanceFixture(t)
	if code, _ := f.json("POST", "/api/enhance", map[string]any{"kind": "mock.video", "prompt": "fox"}); code != 409 {
		t.Fatalf("without settings: %d", code)
	}
	f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye"}})
	image := f.upload(testmedia.PNG(t, "64x64"))
	code, out := f.json("POST", "/api/enhance", map[string]any{
		"kind": "mock.video", "prompt": "fox", "context": map[string]any{"mode": "i2v", "duration": 5},
		"images": []any{map[string]any{"item": image["id"], "label": "Image 1", "role": "start frame"}},
	})
	if code != 200 || out["prompt"] != "Better prompt." {
		t.Fatalf("enhance: %d %v", code, out)
	}
	if !strings.Contains(last.body, "data:image/jpeg;base64,") || !strings.Contains(last.body, "start frame") {
		t.Fatalf("image not sent: %.300s", last.body)
	}
	for name, body := range map[string]map[string]any{
		"no enhancer for kind": {"kind": "mock.plain", "prompt": "fox"},
		"unknown kind":         {"kind": "nope", "prompt": "fox"},
		"unknown item":         {"kind": "mock.video", "prompt": "fox", "images": []any{map[string]any{"item": 99}}},
		"empty prompt":         {"kind": "mock.video", "prompt": " "},
	} {
		if code, _ := f.json("POST", "/api/enhance", body); code != 400 {
			t.Errorf("%s: %d", name, code)
		}
	}
}

func TestMossEnhanceRoute(t *testing.T) {
	f, last, base := newEnhanceFixture(t)
	f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye"}})
	last.answer = mustString(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{
		"role": "assistant", "content": `{"caption":"An ivory cup marked \"茶\"."}`}}}})
	body := map[string]any{"kind": "mock.moss", "prompt": "an ivory cup marked 茶", "context": map[string]any{"width": 1536, "height": 1024, "profile": "standard"}}
	code, out := f.json("POST", "/api/enhance", body)
	if code != 200 || out["prompt"] != `An ivory cup marked "茶".` || len(out["rules_sha256"].(string)) != 64 {
		t.Fatalf("MOSS enhancement: %d %v", code, out)
	}
	for _, want := range []string{"MOSS-Image", `\"width\":1536`, `\"height\":1024`} {
		if !strings.Contains(last.body, want) {
			t.Errorf("MOSS request misses %q", want)
		}
	}
	// The enhancer returns editable text, never a queued generation job.
	if code, jobs := f.json("GET", "/api/jobs", nil); code != 200 || len(jobs["jobs"].([]any)) != 0 {
		t.Fatalf("enhancement queued work: %d %v", code, jobs)
	}
	last.body = ""
	body["context"] = map[string]any{"width": 1000}
	if code, out := f.json("POST", "/api/enhance", body); code != 400 || last.body != "" {
		t.Fatalf("bad canvas reached LLM: %d %v", code, out)
	}
	body["context"] = map[string]any{"width": 1024, "height": 1024}
	last.answer = `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Not a JSON draft"}}]}`
	if code, out := f.json("POST", "/api/enhance", body); code != 502 {
		t.Fatalf("bad remote draft must leave prompt unchanged: %d %v", code, out)
	}
}

func mustString(v any) string { b, _ := json.Marshal(v); return string(b) }

func TestPromptGuideWithoutRemoteEnhancer(t *testing.T) {
	reg, err := kinds.Load(map[string][]byte{"mock": []byte(enhanceManifest), "ace": []byte(`{"worker":"ace","kinds":[{"id":"ace.t2m","title":"Music","form":"ace","output":"audio","params":{"type":"object"}}]}`)})
	if err != nil {
		t.Fatal(err)
	}
	f := newFixtureWith(t, func(o *Options) { o.Kinds = reg })
	_, out := f.json("GET", "/api/kinds", nil)
	links := map[string]string{}
	for _, entry := range out["kinds"].([]any) {
		k := entry.(map[string]any)
		links[k["id"].(string)], _ = k["prompt_guide"].(string)
	}
	if links["mock.video"] == "" || links["mock.plain"] != "" {
		t.Fatal(links)
	}
	if code, local := f.json("GET", links["ace.t2m"], nil); code != 200 || !strings.Contains(local["rules"].(string), "lyrics") {
		t.Fatal(local)
	}
	code, guide := f.json("GET", links["mock.video"], nil)
	if code != 200 || guide["kind"] != "mock.video" || !strings.Contains(guide["rules"].(string), "Video Prompt Writing Guide") {
		t.Fatalf("guide: %d", code)
	}
	for _, id := range []string{"mock.plain", "missing"} {
		if code, _ := f.json("GET", "/api/kinds/"+id+"/prompt-guide", nil); code != 404 {
			t.Errorf("%s: %d", id, code)
		}
	}
}

func TestDialogueGuides(t *testing.T) {
	for _, mode := range []string{"custom", "design", "clone"} {
		id := "qwen3tts." + mode
		reg, err := kinds.Load(map[string][]byte{"qwen3tts": []byte(`{"worker":"qwen3tts","kinds":[{"id":"` + id + `","title":"Speech","form":"speech","output":"audio","params":{"type":"object"}}]}`)})
		if err != nil {
			t.Fatal(err)
		}
		f := newFixtureWith(t, func(o *Options) { o.Kinds = reg })
		code, g := f.json("GET", "/api/kinds/"+id+"/prompt-guide", nil)
		rules, _ := g["rules"].(string)
		if code != 200 || !strings.Contains(rules, "max_new_tokens") {
			t.Errorf("%s: missing shot timing guidance", mode)
		}
		takes, _ := g["examples"].([]any)
		if (mode == "clone") != (len(takes) == 0) {
			t.Errorf("%s: wrong instruction examples", mode)
		}
		for _, take := range takes {
			if !strings.Contains(rules, take.(map[string]any)["instruction"].(string)) {
				t.Error("example missing from rules")
			}
		}
	}
}
