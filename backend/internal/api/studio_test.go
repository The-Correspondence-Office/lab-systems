package api

import (
	"labd/internal/kinds"
	"labd/internal/testmedia"
	"strings"
	"testing"
)

func TestStudioPrivacy(t *testing.T) {
	f, _ := newJobFixture(t)
	bob := f.as(f.addUser("bob", "password", false))
	pic := f.upload(testmedia.PNG(t, "8x8"))
	body := map[string]any{"name": "Pilot", "images": []any{map[string]any{"item": pic["id"]}}}
	if code, out := bob.json("POST", "/api/characters", body); code != 400 {
		t.Fatal(code, out)
	}
	code, c := f.json("POST", "/api/characters", body)
	if code != 201 {
		t.Fatal(code, c)
	}
	path := "/api/characters/1"
	notFound(t, bob, [][2]string{{"GET", path}, {"DELETE", path + "?revision=1"}}...)
	c["name"] = "Commander"
	if code, _ := f.json("PUT", path, c); code != 200 {
		t.Fatal(code)
	}
	if code, _ := f.json("PUT", path, c); code != 409 {
		t.Fatal(code)
	}
}
func TestDialogueTakes(t *testing.T) {
	reg, err := kinds.Load(map[string][]byte{"mock": []byte(`{"worker":"mock","kinds":[{"id":"qwen3tts.custom","title":"Voice","form":"mock","output":"audio","params":{"type":"object","properties":{"prompt":{"type":"string"},"language":{"type":"string"},"speaker":{"type":"string"},"instruction":{"type":"string"}}}}]}`)})
	if err != nil {
		t.Fatal(err)
	}
	f := newFixtureWith(t, func(o *Options) { o.Kinds = reg })
	_, c := f.json("POST", "/api/characters", map[string]any{"name": "Engineer", "instruction": "Dry."})
	code, scene := f.json("POST", "/api/dialogue", map[string]any{"name": "Opening", "lines": []any{map[string]any{"character": c["id"], "prompt": "Still here?", "instruction": "Softly."}}})
	if code != 201 {
		t.Fatal(code, scene)
	}
	body := map[string]any{"revision": 1, "index": 0, "count": 2}
	path := "/api/dialogue/2/takes"
	code, out := f.json("POST", path, body)
	if code != 201 {
		t.Fatal(code, out)
	}
	if len(out["lines"].([]any)[0].(map[string]any)["jobs"].([]any)) != 2 {
		t.Fatal(out)
	}
	if code, _ := f.json("POST", path, body); code != 409 {
		t.Fatal(code)
	}
	_, job := f.json("GET", "/api/jobs/1", nil)
	if job["params"].(map[string]any)["instruction"] != "Dry. Softly." {
		t.Fatal(job)
	}
}

func TestStudioHeadDoesNotWrite(t *testing.T) {
	f, _ := newJobFixture(t)
	f.json("HEAD", "/api/characters", map[string]any{"name": "Hidden"})
	_, out := f.json("GET", "/api/characters", nil)
	if len(out["characters"].([]any)) != 0 {
		t.Fatal(out)
	}
}

func TestSavedPortraitBlocksDeleteUntilDetached(t *testing.T) {
	f := newFixture(t)
	pic := f.upload(testmedia.PNG(t, "8x8"))
	code, c := f.json("POST", "/api/characters", map[string]any{"name": "Pilot", "images": []any{map[string]any{"item": pic["id"]}}})
	if code != 201 {
		t.Fatal(code, c)
	}
	if code, out := f.json("DELETE", "/api/items/1", nil); code != 409 || !strings.Contains(out["error"].(string), "character") {
		t.Fatal(code, out)
	}
	c["images"] = []any{}
	if code, out := f.json("PUT", "/api/characters/1", c); code != 200 {
		t.Fatal(code, out)
	}
	if code, out := f.json("DELETE", "/api/items/1", nil); code != 200 {
		t.Fatal(code, out)
	}
}
