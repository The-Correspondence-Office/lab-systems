package api

import (
	"encoding/json"
	"labd/internal/kinds"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestAPIGuide(t *testing.T) {
	f, _ := newJobFixture(t)
	res, body := f.do("GET", "/api/docs", nil)
	if res.StatusCode != 200 || !strings.HasPrefix(res.Header.Get("Content-Type"), "text/markdown") {
		t.Fatalf("guide: %d %s", res.StatusCode, res.Header.Get("Content-Type"))
	}
	guide := string(body)
	// The curl examples use the address the agent reached the lab by.
	if !strings.Contains(guide, "curl -s "+f.srv.URL+"/api/kinds") || strings.Contains(guide, "{{base}}") {
		t.Fatalf("guide examples do not use %s:\n%s", f.srv.URL, guide)
	}
}

func openAPI(t *testing.T, f *fixture) map[string]any {
	t.Helper()
	res, body := f.do("GET", "/api/openapi.json", nil)
	var doc map[string]any
	if err := json.Unmarshal(body, &doc); err != nil || res.StatusCode != 200 {
		t.Fatalf("openapi: %d %v %s", res.StatusCode, err, body)
	}
	return doc
}

func TestOpenAPIJobRequestsComeFromTheKinds(t *testing.T) {
	f, _ := newJobFixture(t)
	doc := openAPI(t, f)
	if doc["openapi"] != "3.1.0" || doc["servers"].([]any)[0].(map[string]any)["url"] != f.srv.URL {
		t.Fatalf("header %v %v", doc["openapi"], doc["servers"])
	}
	variants := doc["components"].(map[string]any)["schemas"].(map[string]any)["JobRequest"].(map[string]any)["oneOf"].([]any)
	if len(variants) != 2 {
		t.Fatalf("one variant per kind: %d", len(variants))
	}
	image := variants[0].(map[string]any)["properties"].(map[string]any)
	if image["kind"].(map[string]any)["const"] != "mock.image" {
		t.Fatalf("first variant %v", image["kind"])
	}
	params := image["params"].(map[string]any)
	if params["required"].([]any)[0] != "prompt" || params["properties"].(map[string]any)["steps"] == nil {
		t.Fatalf("params are not the kind's schema: %v", params)
	}
	slot := image["inputs"].(map[string]any)["properties"].(map[string]any)["image"].(map[string]any)
	roles := slot["items"].(map[string]any)["allOf"].([]any)[1].(map[string]any)["properties"].(map[string]any)["role"].(map[string]any)["enum"]
	if slot["maxItems"] != 2.0 || len(roles.([]any)) != 2 {
		t.Fatalf("slot %v", slot)
	}
	video := variants[1].(map[string]any)["properties"].(map[string]any)["inputs"].(map[string]any)
	if video["required"].([]any)[0] != "start_image" {
		t.Fatalf("a slot with min 1 is required: %v", video)
	}
}

// Every route of the API must be in the OpenAPI file: this reads the routes from the source.
func TestOpenAPICoversEveryRoute(t *testing.T) {
	f, _ := newJobFixture(t)
	paths := openAPI(t, f)["paths"].(map[string]any)
	files, _ := filepath.Glob("*.go")
	route := regexp.MustCompile(`mux\.Handle(?:Func)?\("([A-Z]+) (/[^"]*)"`)
	found := 0
	for _, file := range files {
		if strings.HasSuffix(file, "_test.go") {
			continue
		}
		src, _ := os.ReadFile(file)
		for _, m := range route.FindAllStringSubmatch(string(src), -1) {
			found++
			ops, _ := paths[m[2]].(map[string]any)
			if ops[strings.ToLower(m[1])] == nil {
				t.Errorf("%s %s is not in openapi.json", m[1], m[2])
			}
		}
	}
	if found < 20 {
		t.Fatalf("found only %d routes: is the pattern still right?", found)
	}
}

func TestOpenAPITrainingPreviews(t *testing.T) {
	f, _ := newTrainingFixture(t)
	doc := openAPI(t, f)
	schemas := doc["components"].(map[string]any)["schemas"].(map[string]any)
	config := schemas["TrainingConfig"].(map[string]any)
	properties := config["properties"].(map[string]any)
	prompts, ok := properties["preview_prompts"].(map[string]any)
	if !ok || prompts["maxItems"] != float64(4) || prompts["items"].(map[string]any)["maxLength"] != float64(2000) {
		t.Fatalf("preview prompt contract missing: %v", properties["preview_prompts"])
	}
	steps := properties["preview_steps"].(map[string]any)
	if steps["minimum"] != float64(0) || steps["maximum"] != float64(100) {
		t.Fatal(steps)
	}
	for _, required := range config["required"].([]any) {
		if required == "preview_steps" || required == "preview_prompts" {
			t.Fatalf("optional field is required: %s", required)
		}
	}
	if schemas["TrainingPreview"] == nil || schemas["TrainingPreviewImage"] == nil {
		t.Fatal("missing preview response schemas")
	}
}

func TestOpenAPITrainingCheckpointsAndHistory(t *testing.T) {
	f, _ := newTrainingFixture(t)
	doc := openAPI(t, f)
	schemas := doc["components"].(map[string]any)["schemas"].(map[string]any)
	for _, name := range []string{"TrainingCheckpoint", "TrainingNicknameUpdate", "TrainingRunPage"} {
		if schemas[name] == nil {
			t.Fatalf("missing %s", name)
		}
	}
	lora := schemas["TrainingLoRA"].(map[string]any)
	props := lora["properties"].(map[string]any)
	if props["nickname"] == nil || props["step"] == nil {
		t.Fatal("missing optional metadata")
	}
	for _, name := range lora["required"].([]any) {
		if name == "nickname" || name == "step" {
			t.Fatal("legacy metadata must remain optional")
		}
	}
	request := schemas["TrainingNicknameUpdate"].(map[string]any)
	if request["additionalProperties"] != false || len(request["properties"].(map[string]any)) != 1 {
		t.Fatal("nickname request must be metadata-only")
	}
}

func TestTrainingGuide(t *testing.T) {
	f, _ := newJobFixture(t)
	res, body := f.do("GET", "/api/docs/training", nil)
	if res.StatusCode != 200 || !strings.HasPrefix(res.Header.Get("Content-Type"), "text/markdown") || !strings.Contains(string(body), "## Presets") {
		t.Fatalf("training guide: %d %s", res.StatusCode, res.Header.Get("Content-Type"))
	}
	// The API guide points agents to it from the training section.
	if _, guide := f.do("GET", "/api/docs", nil); !strings.Contains(string(guide), f.srv.URL+"/api/docs/training") {
		t.Fatal("the API guide does not link the training guide")
	}
}

func TestOpenAPIDescribesBoxesAndPoints(t *testing.T) {
	k := kinds.Kind{ID: "w.x", Params: json.RawMessage(`{}`),
		Inputs: []kinds.InputSpec{{Field: "image", Media: []string{"image"}, Min: 1, Max: 1, Prompts: true}}}
	slot := jobRequestSchema(k)["properties"].(map[string]any)["inputs"].(map[string]any)["properties"].(map[string]any)["image"].(map[string]any)
	if about := slot["description"].(string); !strings.Contains(about, "boxes") || !strings.Contains(about, "points") {
		t.Fatalf("slot description: %s", about)
	}
	f, _ := newJobFixture(t)
	input := openAPI(t, f)["components"].(map[string]any)["schemas"].(map[string]any)["Input"].(map[string]any)["properties"].(map[string]any)
	if input["boxes"] == nil || input["points"] == nil {
		t.Fatalf("Input properties: %v", input)
	}
}
