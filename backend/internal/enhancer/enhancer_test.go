package enhancer

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// fakeLLM is an OpenAI-compatible server that records the last chat request.
type fakeLLM struct {
	srv    *httptest.Server
	port   int
	last   map[string]any
	auth   string
	answer string // JSON body for chat completions
}

func newLLM(t *testing.T) *fakeLLM {
	t.Helper()
	f := &fakeLLM{answer: `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"<think>hmm</think>A red fox in snow."}}]}`}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"data":[{"id":"text-model","labels":["llm"]},{"id":"eye-model","labels":["vision"]},{"id":"embed-small","labels":["embeddings"]}]}`)
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		f.auth = r.Header.Get("Authorization")
		json.NewDecoder(r.Body).Decode(&f.last)
		io.WriteString(w, f.answer)
	})
	mux.HandleFunc("GET /v1/redirect/models", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://169.254.169.254/", http.StatusFound)
	})
	f.srv = httptest.NewServer(mux)
	t.Cleanup(f.srv.Close)
	f.port = f.srv.Listener.Addr().(*net.TCPAddr).Port
	return f
}

func (f *fakeLLM) base() string { return "http://localhost:" + strconv.Itoa(f.port) + "/v1" }

func guardFor(f *fakeLLM) *Guard {
	return &Guard{Hosts: []string{"localhost"}, LoopbackPorts: []int{f.port}}
}

func TestCheckURL(t *testing.T) {
	g := &Guard{Hosts: []string{"enhancer.example"}}
	if err := g.CheckURL("http://enhancer.example:13305/api/v1"); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{
		"ftp://enhancer.example/v1", "http://user:pw@enhancer.example/v1", "http://enhancer.example/v1?x=1", "http://enhancer.example/v1#f",
		"http://other.local/v1", "http://enhancer.example\\@evil/v1", "enhancer.example/v1", "", "http://enhancer.example:0/v1",
	} {
		if err := g.CheckURL(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
	if err := (&Guard{}).CheckURL("http://enhancer.example/v1"); !errors.Is(err, ErrDisabled) {
		t.Errorf("no approved hosts: %v", err)
	}
}

func TestBlockedAddresses(t *testing.T) {
	g := &Guard{LoopbackPorts: []int{9000}, local: func() []net.IP { return []net.IP{net.ParseIP("192.168.1.20")} }}
	for addr, port := range map[string]int{
		"127.0.0.1": 80, "::1": 80, "0.0.0.0": 80, "169.254.169.254": 80, "169.254.170.2": 80, "224.0.0.1": 80,
		"169.254.1.2": 80, "169.254.170.23": 80, "169.254.20.10": 80, "::ffff:169.254.1.2": 80, // all of IPv4 link-local
		"192.168.1.20": 80, "fd00:ec2::254": 80, "100.100.100.200": 80, "::ffff:127.0.0.1": 80,
	} {
		if err := g.checkIP(net.ParseIP(addr), port); err == nil {
			t.Errorf("%s allowed", addr)
		}
	}
	// mDNS names on a LAN often resolve to IPv6 link-local only (enhancer.example -> fe80::...%4); v1 allowed them.
	for addr, port := range map[string]int{"192.168.1.30": 80, "127.0.0.1": 9000, "fe80::dfac:5f1c:22d0:50f1": 13305} {
		if err := g.checkIP(net.ParseIP(addr), port); err != nil {
			t.Errorf("%s:%d refused: %v", addr, port, err)
		}
	}
}

func TestModelsListsChatModelsWithVision(t *testing.T) {
	f := newLLM(t)
	models, err := NewClient(guardFor(f)).Models(context.Background(), Settings{BaseURL: f.base()})
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 2 || models[0].ID != "text-model" || *models[0].Vision || !*models[1].Vision {
		t.Fatalf("models %+v", models)
	}
}

func TestEnhance(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	ctx := context.Background()
	settings := Settings{BaseURL: f.base(), Model: "eye-model", APIKey: "secret"}
	res, err := c.Enhance(ctx, Request{Settings: settings, Rules: "h3", Prompt: "fox", Context: json.RawMessage(`{"mode":"t2v"}`),
		Images: []Image{{Label: "Image 1", Role: "identity", DataURL: "data:image/jpeg;base64,/9j/"}}})
	if err != nil {
		t.Fatal(err)
	}
	if res.Prompt != "A red fox in snow." || res.Model != "eye-model" || len(res.RulesSHA256) != 64 || f.auth != "Bearer secret" {
		t.Fatalf("result %+v auth %q", res, f.auth)
	}
	messages := f.last["messages"].([]any)
	system := messages[0].(map[string]any)["content"].(string)
	if !strings.Contains(system, "Faithfulness is more important") || !strings.Contains(system, "H3") {
		t.Fatalf("system rules missing: %.200s", system)
	}
	user, _ := json.Marshal(messages[1])
	for _, want := range []string{"fox", `\"mode\":\"t2v\"`, "image_url", "identity"} {
		if !strings.Contains(string(user), want) {
			t.Errorf("user message misses %s: %s", want, user)
		}
	}

	settings.Model = "text-model"
	if _, err := c.Enhance(ctx, Request{Settings: settings, Rules: "qwen", Prompt: "fox",
		Images: []Image{{Label: "Image 1", DataURL: "data:image/jpeg;base64,/9j/"}}}); err == nil {
		t.Fatal("sent images to a text-only model")
	}
	if _, err := c.Enhance(ctx, Request{Settings: settings, Rules: "nope", Prompt: "fox"}); err == nil {
		t.Fatal("unknown rule set accepted")
	}
	f.answer = `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"狐狸","tool_calls":[],"refusal":""}}]}`
	if res, err := c.Enhance(ctx, Request{Settings: settings, Rules: "krea", Prompt: strings.Repeat("狐", 7000)}); err != nil || res.Prompt != "狐狸" {
		t.Fatalf("empty tool_calls and refusal, or the limit counts bytes: %+v %v", res, err)
	}
	f.answer = `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"x","tool_calls":[{"id":"1"}]}}]}`
	if _, err := c.Enhance(ctx, Request{Settings: settings, Rules: "qwen", Prompt: "fox"}); err == nil {
		t.Fatal("a tool call answer was accepted")
	}
	f.answer = `{"choices":[{"finish_reason":"length","message":{"role":"assistant","content":"A red"}}]}`
	if _, err := c.Enhance(ctx, Request{Settings: settings, Rules: "qwen", Prompt: "fox"}); err == nil || !strings.Contains(err.Error(), "token limit") {
		t.Fatalf("truncated answer: %v", err)
	}
	f.answer = `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"` + strings.Repeat("x", 8001) + `"}}]}`
	if _, err := c.Enhance(ctx, Request{Settings: settings, Rules: "krea", Prompt: "fox"}); err == nil {
		t.Fatal("answer over the Krea limit accepted")
	}
}

func TestLoopbackAndRedirectsAreRefused(t *testing.T) {
	f := newLLM(t)
	ctx := context.Background()
	strict := NewClient(&Guard{Hosts: []string{"localhost"}})
	if _, err := strict.Models(ctx, Settings{BaseURL: f.base()}); err == nil {
		t.Fatal("loopback allowed without a development port")
	}
	redirect := Settings{BaseURL: "http://localhost:" + strconv.Itoa(f.port) + "/v1/redirect"}
	if _, err := NewClient(guardFor(f)).Models(ctx, redirect); err == nil {
		t.Fatal("redirect followed")
	}
}

func TestSettingsStore(t *testing.T) {
	path := filepath.Join(t.TempDir(), "settings.json")
	s := NewStore(path)
	if got, err := s.Load(); err != nil || got != (Settings{}) {
		t.Fatalf("empty store: %+v %v", got, err)
	}
	want := Settings{BaseURL: "http://enhancer.example:13305/api/v1", Model: "gufo", APIKey: "k"}
	if err := s.Save(want); err != nil {
		t.Fatal(err)
	}
	if got, _ := NewStore(path).Load(); got != want {
		t.Fatalf("loaded %+v", got)
	}
	if info, _ := os.Stat(path); info.Mode().Perm() != 0o600 {
		t.Fatalf("mode %v", info.Mode().Perm())
	}
	if public := want.Public(); public.HasAPIKey != true || strings.Contains(mustJSON(public), "\"k\"") {
		t.Fatalf("public view leaks the key: %s", mustJSON(public))
	}
}

func mustJSON(v any) string { b, _ := json.Marshal(v); return string(b) }
