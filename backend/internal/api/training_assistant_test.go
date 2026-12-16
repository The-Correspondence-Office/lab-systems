package api

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"labd/internal/enhancer"
	"labd/internal/testmedia"
)

func newTrainingAssistantFixture(t *testing.T) (*fixture, *llmLog, map[string]any, string, string) {
	t.Helper()
	f, last, base := newEnhanceFixture(t)
	f.json("PUT", "/api/settings", map[string]any{"enhancer": map[string]any{"base_url": base, "model": "eye"}})
	code, dataset := f.json("POST", "/api/training/datasets", map[string]any{"name": "cups"})
	if code != http.StatusCreated {
		t.Fatalf("create dataset: %d %v", code, dataset)
	}
	id := dataset["id"].(string)
	data, err := os.ReadFile(testmedia.PNG(t, "64x32"))
	if err != nil {
		t.Fatal(err)
	}
	res, body := f.do("POST", "/api/training/datasets/"+id+"/images?name=cup.png", bytes.NewReader(data), "Content-Type", "image/png")
	if res.StatusCode != http.StatusCreated {
		t.Fatalf("dataset image: %d %s", res.StatusCode, body)
	}
	if err := json.Unmarshal(body, &dataset); err != nil {
		t.Fatal(err)
	}
	image := dataset["images"].([]any)[0].(map[string]any)
	return f, last, dataset, id, image["id"].(string)
}

func TestTrainingAssistantCaptionsAreReviewableProposals(t *testing.T) {
	f, last, dataset, id, image := newTrainingAssistantFixture(t)
	last.answer = mustString(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": mustString(map[string]any{"images": []any{map[string]any{"id": image, "caption": "An ivory ceramic cup marked 茶.", "tags": []string{"ceramic", "ivory"}}}})}}}})
	req := map[string]any{"revision": dataset["revision"], "instructions": "Learn ceramic styling, not identity.", "image_ids": []string{image}}
	code, result := f.json("POST", "/api/training/datasets/"+id+"/suggest", req)
	if code != 200 || result["revision"] != dataset["revision"] || len(result["images"].([]any)) != 1 || result["model"] != "eye" {
		t.Fatalf("proposal: %d %v", code, result)
	}
	if !strings.Contains(last.body, "data:image/jpeg;base64,") || !strings.Contains(last.body, "Learn ceramic") || strings.Contains(last.body, f.lib.Dir) {
		t.Fatalf("bad provider payload: %.500s", last.body)
	}
	_, saved := f.json("GET", "/api/training/datasets/"+id, nil)
	if saved["revision"] != dataset["revision"] || saved["images"].([]any)[0].(map[string]any)["caption"] != "" {
		t.Fatal("suggestion changed dataset")
	}
	_, jobs := f.json("GET", "/api/jobs", nil)
	if len(jobs["jobs"].([]any)) != 0 {
		t.Fatal("suggestion started training")
	}
	for _, bad := range []map[string]any{
		{"revision": 0, "instructions": "style", "image_ids": []string{image}},
		{"revision": dataset["revision"], "image_ids": []string{image, image}},
		{"revision": dataset["revision"], "image_ids": []string{"not-selected"}},
		{"revision": dataset["revision"], "instructions": strings.Repeat("x", 4001), "image_ids": []string{image}},
	} {
		last.body = ""
		code, _ := f.json("POST", "/api/training/datasets/"+id+"/suggest", bad)
		if code != 400 && code != 409 {
			t.Errorf("bad selection accepted: %d", code)
		}
		if last.body != "" {
			t.Error("bad request reached remote")
		}
	}
	if res, _ := f.do("POST", "/api/training/datasets/"+id+"/suggest", strings.NewReader(mustString(req)), "Content-Type", "application/json", "Origin", "http://evil.test"); res.StatusCode != 403 {
		t.Fatalf("cross-origin: %d", res.StatusCode)
	}
}

func TestTrainingAssistantConfigValidatesAllFieldsAndPreservesSelections(t *testing.T) {
	f, last, dataset, id, image := newTrainingAssistantFixture(t)
	edits := []any{map[string]any{"id": image, "caption": "An ivory cup.", "tags": []string{"ceramic"}}}
	req := map[string]any{"revision": dataset["revision"], "instructions": "learn cup style", "images": edits}
	config := dataset["config"].(map[string]any)
	answer := func(cfg any) string {
		return mustString(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": mustString(map[string]any{"config": cfg, "notes": []string{"Start conservatively."}})}}}})
	}
	last.answer = answer(config)
	code, result := f.json("POST", "/api/training/datasets/"+id+"/configure", req)
	if code != 200 || result["config"].(map[string]any)["base"] != config["base"] || result["revision"] != dataset["revision"] {
		t.Fatalf("config proposal: %d %v", code, result)
	}
	if strings.Contains(last.body, "image_url") || !strings.Contains(last.body, "An ivory cup") {
		t.Fatal("configuration did not use text-only proposed captions")
	}
	for _, change := range []map[string]any{{"steps": 20001}, {"base": "other"}, {"base": "base"}, {"name": "different"}, {"python": "evil"}, {"learning_rate": 0}, {"rank": 128}, {"Seed": 99}, {"seed": nil}, {"trigger": nil}} {
		bad := map[string]any{}
		for k, v := range config {
			bad[k] = v
		}
		for k, v := range change {
			bad[k] = v
		}
		last.answer = answer(bad)
		code, out := f.json("POST", "/api/training/datasets/"+id+"/configure", req)
		if code != 502 {
			t.Errorf("bad remote config accepted %v: %d %v", change, code, out)
		}
	}
	incomplete := map[string]any{}
	for k, v := range config {
		if k != "seed" {
			incomplete[k] = v
		}
	}
	last.answer = answer(incomplete)
	if code, out := f.json("POST", "/api/training/datasets/"+id+"/configure", req); code != 502 {
		t.Errorf("partial config accepted: %d %v", code, out)
	}
	last.body = ""
	req["images"] = []any{}
	if code, _ := f.json("POST", "/api/training/datasets/"+id+"/configure", req); code != 400 || last.body != "" {
		t.Fatal("incomplete image context reached LLM")
	}
	_, saved := f.json("GET", "/api/training/datasets/"+id, nil)
	if saved["revision"] != dataset["revision"] {
		t.Fatal("config proposal mutated dataset")
	}
}

func TestTrainingAssistantRejectsChangesDuringAnalysis(t *testing.T) {
	for _, endpoint := range []string{"suggest", "configure"} {
		t.Run(endpoint, func(t *testing.T) {
			f, last, dataset, id, image := newTrainingAssistantFixture(t)
			var draft any = map[string]any{"images": []any{map[string]any{"id": image, "caption": "A ceramic cup.", "tags": []string{}}}}
			req := map[string]any{"revision": dataset["revision"], "image_ids": []string{image}}
			if endpoint == "configure" {
				draft = map[string]any{"config": dataset["config"], "notes": []string{}}
				req = map[string]any{"revision": dataset["revision"], "images": []any{map[string]any{"id": image, "caption": "A ceramic cup.", "tags": []string{}}}}
			}
			last.answer = mustString(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": mustString(draft)}}}})
			entered, release := make(chan struct{}), make(chan struct{})
			last.beforeChat = func() { close(entered); <-release }
			defer func() {
				select {
				case <-release:
				default:
					close(release)
				}
			}()
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			done := make(chan *http.Response, 1)
			errors := make(chan error, 1)
			go func() {
				r, err := http.NewRequestWithContext(ctx, "POST", f.srv.URL+"/api/training/datasets/"+id+"/"+endpoint, strings.NewReader(mustString(req)))
				if err == nil {
					r.Header.Set("Content-Type", "application/json")
					r.Header.Set("Authorization", "Bearer "+f.admin.key)
					var response *http.Response
					response, err = http.DefaultClient.Do(r)
					if err == nil {
						done <- response
						return
					}
				}
				errors <- err
			}()
			select {
			case <-entered:
			case err := <-errors:
				t.Fatal(err)
			case response := <-done:
				response.Body.Close()
				t.Fatalf("request finished before analysis: %d", response.StatusCode)
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			// Source deletion must invalidate, not race an in-flight suggestion.
			if code, out := f.json("DELETE", "/api/training/datasets/"+id, nil); code != 200 && code != 204 {
				t.Fatalf("delete source dataset: %d %v", code, out)
			}
			close(release)
			select {
			case response := <-done:
				defer response.Body.Close()
				if response.StatusCode != 409 {
					t.Fatalf("stale analysis accepted: %d", response.StatusCode)
				}
			case err := <-errors:
				t.Fatal(err)
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
		})
	}
}

func TestTrainingCaptionAnalysisLeavesNoDeletedImageDerivative(t *testing.T) {
	f, last, dataset, id, image := newTrainingAssistantFixture(t)
	src, err := f.lib.Training.ImagePath(id, image)
	if err != nil {
		t.Fatal(err)
	}
	last.answer = mustString(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": mustString(map[string]any{"images": []any{map[string]any{"id": image, "caption": "A ceramic cup.", "tags": []string{}}}})}}}})
	if code, out := f.json("POST", "/api/training/datasets/"+id+"/suggest", map[string]any{"revision": dataset["revision"], "image_ids": []string{image}}); code != 200 {
		t.Fatalf("analyze: %d %v", code, out)
	}
	if code, out := f.json("DELETE", "/api/training/datasets/"+id+"/images/"+image, nil); code != 200 {
		t.Fatalf("delete: %d %v", code, out)
	}
	if _, err := os.Stat(src); !os.IsNotExist(err) {
		t.Fatalf("original survived deletion: %v", err)
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(src), "llm-"+image+".jpg")); !os.IsNotExist(err) {
		t.Fatalf("analysis derivative survived image deletion: %v", err)
	}
}

func TestTrainingConfigProposalKeepsPrivatePreviewSettings(t *testing.T) {
	f, last, dataset, id, image := newTrainingAssistantFixture(t)
	config := dataset["config"].(map[string]any)
	oldProposal := mustString(config)
	config["preview_prompts"] = []string{"PRIVATE evaluation prompt"}
	config["preview_steps"] = 17
	config["alpha"] = 8
	config["caption_dropout"] = 0.05
	config["preview_cfg"], config["preview_strengths"], config["preview_aspect"] = 2, []float64{1, 1.4}, "3:4"
	code, dataset := f.json("PUT", "/api/training/datasets/"+id, map[string]any{
		"revision": dataset["revision"], "name": dataset["name"], "config": config,
		"images": []any{map[string]any{"id": image, "caption": "A cup.", "tags": []string{}}},
	})
	if code != 200 {
		t.Fatalf("save preview settings: %d %v", code, dataset)
	}
	req := map[string]any{"revision": dataset["revision"], "images": []any{map[string]any{"id": image, "caption": "A cup.", "tags": []string{}}}}
	answer := func(proposal string) string {
		return mustString(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": `{"config":` + proposal + `,"notes":[]}`}}}})
	}
	last.answer = answer(oldProposal)
	code, result := f.json("POST", "/api/training/datasets/"+id+"/configure", req)
	if code != 200 {
		t.Fatalf("proposal: %d %v", code, result)
	}
	got := result["config"].(map[string]any)
	if got["alpha"] != float64(8) || got["caption_dropout"] != 0.05 || got["preview_cfg"] != float64(2) || got["preview_aspect"] != "3:4" || len(got["preview_strengths"].([]any)) != 2 {
		t.Fatalf("proposal dropped the saved alpha: %v", got)
	}
	if got["preview_steps"] != float64(17) || got["preview_prompts"].([]any)[0] != "PRIVATE evaluation prompt" {
		t.Fatalf("lost private settings: %v", got)
	}
	if strings.Contains(last.body, "PRIVATE") || strings.Contains(last.body, "preview_prompts") || strings.Contains(last.body, "preview_steps") || strings.Contains(last.body, "alpha") || strings.Contains(last.body, "caption_dropout") || strings.Contains(last.body, "preview_") {
		t.Fatal("preview settings leaked to remote LLM")
	}
	for _, proposal := range []string{
		strings.Replace(oldProposal, `"save_every":250`, `"save_every":1`, 1),
		strings.TrimSuffix(oldProposal, "}") + `,"preview_prompts":["evil"]}`,
	} {
		last.answer = answer(proposal)
		if code, result := f.json("POST", "/api/training/datasets/"+id+"/configure", req); code != 502 {
			t.Fatalf("accepted invalid merged/expanded proposal: %d %v", code, result)
		}
	}
}

func TestLocalCaptionsDisabledNeverUseRemote(t *testing.T) {
	f, last, dataset, id, image := newTrainingAssistantFixture(t)
	code, out := f.json("POST", "/api/training/datasets/"+id+"/suggest", map[string]any{"provider": "local", "revision": dataset["revision"], "image_ids": []string{image}})
	if code != 503 || last.body != "" {
		t.Fatalf("disabled: %d %v", code, out)
	}
}

func TestLocalCaptionProposal(t *testing.T) {
	f, last, dataset, id, image := newTrainingAssistantFixture(t)
	server := f.srv.Config.Handler.(*Server)
	llm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("sent credentials")
		}
		switch r.URL.Path {
		case "/v1/models":
			io.WriteString(w, `{"data":[{"id":"qwen3-vl"}]}`)
		case "/v1/chat/completions":
			data, _ := io.ReadAll(r.Body)
			for _, want := range []string{"data:image/jpeg;base64,", image, "describe color", "json_schema"} {
				if !bytes.Contains(data, []byte(want)) {
					t.Errorf("missing %s", want)
				}
			}
			answer := `{"images":[{"id":"` + image + `","caption":"A blue cup.","tags":["cup"]}]}`
			io.WriteString(w, `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":`+mustString(answer)+`}}]}`)
		default:
			t.Errorf("unexpected request %s", r.URL)
		}
	}))
	defer llm.Close()
	server.localCaptions = enhancer.NewLocalCaptions(llm.Listener.Addr().(*net.TCPAddr).Port)
	if err := os.Remove(filepath.Join(f.lib.Dir, "settings.json")); err != nil {
		t.Fatal(err)
	}
	_, settings := f.json("GET", "/api/settings", nil)
	if settings["enhancer"].(map[string]any)["local_captions"] != true {
		t.Fatal(settings)
	}
	path := "/api/training/datasets/" + id
	code, out := f.json("POST", path+"/suggest", map[string]any{"provider": "local", "image_ids": []string{image}, "revision": dataset["revision"], "instructions": "describe color"})
	if code != 200 || out["model"] != "qwen3-vl" || out["images"].([]any)[0].(map[string]any)["caption"] != "A blue cup." || last.body != "" {
		t.Fatalf("local proposal: %d %v", code, out)
	}
	_, saved := f.json("GET", path, nil)
	_, jobs := f.json("GET", "/api/jobs", nil)
	if saved["revision"] != dataset["revision"] || len(jobs["jobs"].([]any)) != 0 {
		t.Fatal("proposal saved or queued")
	}
}
