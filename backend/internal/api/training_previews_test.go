package api

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"labd/internal/store"
	"labd/internal/training"
)

func previewJob(t *testing.T, f *fixture, changes ...func(*training.Config)) (int64, training.Config, []byte) {
	t.Helper()
	c := training.DefaultConfig("portrait")
	c.PreviewPrompts = []string{"a cat", "a TOKen"}
	c.PreviewSteps, c.Steps, c.SaveEvery, c.Resolution, c.Seed, c.Trigger = 17, 5, 2, 512, 2147483647, "tok"
	for _, change := range changes {
		change(&c)
	}
	raw, err := json.Marshal(training.Params{Config: c, Dataset: strings.Repeat("a", 32)})
	if err != nil {
		t.Fatal(err)
	}
	id, err := f.lib.Store.AddJob(context.Background(), store.Job{Kind: "moss.train", Worker: "moss-train", State: "queued", Params: raw}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewRGBA(image.Rect(0, 0, c.Resolution, c.Resolution))); err != nil {
		t.Fatal(err)
	}
	return id, c, b.Bytes()
}

func previewSet(t *testing.T, f *fixture, id int64, step int, c training.Config, data []byte) (string, map[string]any) {
	t.Helper()
	dir := filepath.Join(f.lib.Dir, "training", "runs", itoa(id), "previews", fmt.Sprintf("%09d", step))
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	images := []any{}
	for i, prompt := range []string{"tok, a cat", "a TOKen"} {
		file := fmt.Sprintf("%d.png", i)
		if err := os.WriteFile(filepath.Join(dir, file), data, 0600); err != nil {
			t.Fatal(err)
		}
		images = append(images, map[string]any{"prompt": prompt, "seed": (c.Seed + int64(i)) % 2147483648, "file": file, "sha256": hex.EncodeToString(sum[:])})
	}
	strength := 1
	if step == 0 {
		strength = 0
	}
	steps := c.PreviewSteps
	if steps == 0 {
		steps = 50
	}
	manifest := map[string]any{"step": step, "width": c.Resolution, "height": c.Resolution, "inference_steps": steps, "guidance_scale": 3, "lora_strength": strength, "images": images}
	writePreviewManifest(t, dir, manifest)
	return dir, manifest
}

func writePreviewManifest(t *testing.T, dir string, manifest map[string]any) {
	t.Helper()
	raw, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), raw, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestTrainingPreviewsListServeAndRetain(t *testing.T) {
	f, _ := newTrainingFixture(t)
	id, c, data := previewJob(t, f)
	base := "/api/training/runs/" + itoa(id) + "/previews"
	if code, out := f.json("GET", base, nil); code != 200 || len(out["previews"].([]any)) != 0 {
		t.Fatalf("no run directory yet: %d %v", code, out)
	}
	for _, step := range []int{5, 0, 2, 4} {
		previewSet(t, f, id, step, c, data)
	}
	root := filepath.Join(f.lib.Dir, "training", "runs", itoa(id))
	os.Mkdir(filepath.Join(root, "previews", ".tmp-000000003"), 0755)
	os.WriteFile(filepath.Join(root, "train.log"), []byte("private log"), 0600)
	code, out := f.json("GET", base, nil)
	if code != 200 {
		t.Fatalf("list: %d %v", code, out)
	}
	sets := out["previews"].([]any)
	if len(sets) != 4 {
		t.Fatalf("sets: %v", sets)
	}
	for i, step := range []int{0, 2, 4, 5} {
		set := sets[i].(map[string]any)
		strength := float64(1)
		if step == 0 {
			strength = 0
		}
		if len(set) != 7 || set["step"] != float64(step) || set["lora_strength"] != strength || set["width"] != float64(c.Resolution) || set["height"] != float64(c.Resolution) || set["inference_steps"] != float64(17) || set["guidance_scale"] != float64(3) {
			t.Fatalf("settings: %v", set)
		}
		for index, item := range set["images"].([]any) {
			im := item.(map[string]any)
			if _, exists := im["file"]; exists || len(im) != 4 || im["url"] != fmt.Sprintf("%s/%d/%d", base, step, index) {
				t.Fatalf("unsafe image view: %v", im)
			}
			res, body := f.do("GET", im["url"].(string), nil)
			if res.StatusCode != 200 || !bytes.Equal(body, data) || res.Header.Get("Content-Type") != "image/png" || res.Header.Get("X-Content-Type-Options") != "nosniff" {
				t.Fatalf("serve: %d %s", res.StatusCode, body)
			}
		}
	}
	for _, state := range []string{"failed", "cancelled"} {
		f.lib.Store.Transition(context.Background(), id, []string{"queued", "failed"}, state, store.JobUpdate{Finished: true})
		if code, out := f.json("GET", base, nil); code != 200 || len(out["previews"].([]any)) != 4 {
			t.Fatalf("previews lost on %s: %d %v", state, code, out)
		}
	}
}

func TestTrainingPreviewsRejectBadManifest(t *testing.T) {
	for name, change := range map[string]func(map[string]any){
		"wrong step":              func(m map[string]any) { m["step"] = 2 },
		"wrong width":             func(m map[string]any) { m["width"] = 768 },
		"wrong height":            func(m map[string]any) { m["height"] = 768 },
		"wrong steps":             func(m map[string]any) { m["inference_steps"] = 50 },
		"wrong cfg":               func(m map[string]any) { m["guidance_scale"] = 4 },
		"wrong baseline strength": func(m map[string]any) { m["lora_strength"] = 1 },
		"missing zero step":       func(m map[string]any) { delete(m, "step") },
		"missing zero strength":   func(m map[string]any) { delete(m, "lora_strength") },
		"null strength":           func(m map[string]any) { m["lora_strength"] = nil },
		"unknown field":           func(m map[string]any) { m["path"] = "train.log" },
		"missing image":           func(m map[string]any) { m["images"] = m["images"].([]any)[:1] },
		"wrong prompt":            func(m map[string]any) { m["images"].([]any)[0].(map[string]any)["prompt"] = "a rewritten cat" },
		"wrong seed":              func(m map[string]any) { m["images"].([]any)[1].(map[string]any)["seed"] = 2147483648 },
		"missing zero seed":       func(m map[string]any) { delete(m["images"].([]any)[1].(map[string]any), "seed") },
		"bad sha":                 func(m map[string]any) { m["images"].([]any)[0].(map[string]any)["sha256"] = "bad" },
		"traversal":               func(m map[string]any) { m["images"].([]any)[0].(map[string]any)["file"] = "../../train.log" },
		"absolute path":           func(m map[string]any) { m["images"].([]any)[0].(map[string]any)["file"] = "/tmp/0.png" },
		"wrong index":             func(m map[string]any) { m["images"].([]any)[0].(map[string]any)["file"] = "1.png" },
	} {
		t.Run(name, func(t *testing.T) {
			f, _ := newTrainingFixture(t)
			id, c, data := previewJob(t, f)
			dir, m := previewSet(t, f, id, 0, c, data)
			change(m)
			writePreviewManifest(t, dir, m)
			base := "/api/training/runs/" + itoa(id) + "/previews"
			for _, path := range []string{base, base + "/0/0"} {
				if res, body := f.do("GET", path, nil); res.StatusCode != 400 {
					t.Fatalf("bad manifest accepted: %d %s", res.StatusCode, body)
				}
			}
		})
	}
}

func TestTrainingPreviewsRejectUnsafeFiles(t *testing.T) {
	for _, target := range []string{"run", "previews", "set", "manifest", "image", "directory manifest", "file previews", "directory image", "oversized image", "not PNG", "wrong dimensions", "incomplete set"} {
		t.Run(target, func(t *testing.T) {
			f, _ := newTrainingFixture(t)
			id, c, data := previewJob(t, f)
			dir, _ := previewSet(t, f, id, 0, c, data)
			path := filepath.Join(dir, "0.png")
			switch target {
			case "run", "previews", "set", "manifest", "image":
				path = map[string]string{"run": filepath.Dir(filepath.Dir(dir)), "previews": filepath.Dir(dir), "set": dir, "manifest": filepath.Join(dir, "manifest.json"), "image": path}[target]
				dest := filepath.Join(t.TempDir(), "target")
				if err := os.Rename(path, dest); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(dest, path); err != nil {
					t.Fatal(err)
				}
			case "directory manifest":
				path = filepath.Join(dir, "manifest.json")
				os.Remove(path)
				os.Mkdir(path, 0755)
			case "file previews":
				path = filepath.Dir(dir)
				os.RemoveAll(path)
				os.WriteFile(path, []byte("not a directory"), 0600)
			case "directory image":
				os.Remove(path)
				os.Mkdir(path, 0755)
			case "oversized image":
				os.Truncate(path, (16<<20)+1)
			case "not PNG":
				os.WriteFile(path, []byte("not a PNG"), 0600)
			case "wrong dimensions":
				os.WriteFile(path, pngForAPI(t), 0600)
			case "incomplete set":
				os.Remove(filepath.Join(dir, "1.png"))
			}
			base := "/api/training/runs/" + itoa(id) + "/previews"
			for _, url := range []string{base, base + "/0/0"} {
				res, body := f.do("GET", url, nil)
				if res.StatusCode != 400 && res.StatusCode != 404 {
					t.Fatalf("unsafe file: %d %s", res.StatusCode, body)
				}
			}
		})
	}
}

func TestTrainingPreviewServingChecksHashAndPNGData(t *testing.T) {
	for _, corruption := range []string{"hash", "PNG data"} {
		t.Run(corruption, func(t *testing.T) {
			f, _ := newTrainingFixture(t)
			id, c, data := previewJob(t, f)
			dir, m := previewSet(t, f, id, 0, c, data)
			if corruption == "hash" {
				m["images"].([]any)[0].(map[string]any)["sha256"] = strings.Repeat("0", 64)
			} else {
				// Preserve the PNG header/dimensions but corrupt its IDAT payload.
				data[len(data)/2] ^= 0xff
				os.WriteFile(filepath.Join(dir, "0.png"), data, 0600)
				sum := sha256.Sum256(data)
				m["images"].([]any)[0].(map[string]any)["sha256"] = hex.EncodeToString(sum[:])
			}
			writePreviewManifest(t, dir, m)
			base := "/api/training/runs/" + itoa(id) + "/previews"
			if code, out := f.json("GET", base, nil); code != 200 {
				t.Fatalf("list should only validate headers/metadata, not hash/decode all data: %d %v", code, out)
			}
			if code, out := f.json("GET", base+"/0/0", nil); code != 400 {
				t.Fatalf("served corrupt image: %d %v", code, out)
			}
		})
	}
}

func TestTrainingPreviewsJobAndPathValidation(t *testing.T) {
	f, _ := newTrainingFixture(t)
	id, c, data := previewJob(t, f)
	previewSet(t, f, id, 0, c, data)
	base := "/api/training/runs/" + itoa(id) + "/previews"
	other, err := f.lib.Store.AddJob(context.Background(), store.Job{Kind: "mock.image", Worker: "mock", State: "queued", Params: json.RawMessage(`{}`)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{
		"/api/training/runs/999999/previews", "/api/training/runs/-1/previews", "/api/training/runs/x/previews",
		"/api/training/runs/" + itoa(other) + "/previews", base + "/train.log/0", base + "/0/train.log",
		base + "/-1/0", base + "/0/-1", base + "/0/2", base + "/1/0", base + "/6/0", base + "/.tmp-000000000/0",
	} {
		if res, body := f.do("GET", path, nil); res.StatusCode != 404 {
			t.Errorf("bad job/path %s: %d %s", path, res.StatusCode, body)
		}
	}
}

func TestTrainingPreviewDefaultsAndDisabledConfig(t *testing.T) {
	for _, disabled := range []bool{false, true} {
		t.Run(fmt.Sprintf("disabled=%v", disabled), func(t *testing.T) {
			f, _ := newTrainingFixture(t)
			id, c, data := previewJob(t, f, func(c *training.Config) {
				c.PreviewSteps = 0
				if disabled {
					c.PreviewPrompts = nil
				}
			})
			base := "/api/training/runs/" + itoa(id) + "/previews"
			if !disabled {
				previewSet(t, f, id, 0, c, data)
			}
			code, out := f.json("GET", base, nil)
			if code != 200 {
				t.Fatalf("list: %d %v", code, out)
			}
			sets := out["previews"].([]any)
			if disabled {
				if len(sets) != 0 {
					t.Fatal(sets)
				}
				if res, _ := f.do("GET", base+"/0/0", nil); res.StatusCode != 404 {
					t.Fatal(res.StatusCode)
				}
			} else if len(sets) != 1 || sets[0].(map[string]any)["inference_steps"] != float64(50) {
				t.Fatalf("default inference steps: %v", sets)
			}
		})
	}
}

func TestTrainingPreviewPromptProvenance(t *testing.T) {
	const multiline = "  tok, tok,\nİstanbul\t \r\n"
	for _, tc := range []struct {
		name, trigger, raw, published string
		want                          int
	}{
		{"raw", "tok", "a cat", "a cat", 200},
		{"prefixed", "tok", "a cat", "tok, a cat", 200},
		{"Unicode raw", "istanbul", "İstanbul", "İstanbul", 200},
		{"Unicode prefixed", "istanbul", "İstanbul", "istanbul, İstanbul", 200},
		{"multiline raw", "tok", multiline, multiline, 200},
		{"multiline prefixed", "tok", multiline, "tok, " + multiline, 200},
		{"empty trigger raw", "", multiline, multiline, 200},
		{"empty trigger prefix", "", multiline, ", " + multiline, 400},
		{"trimmed", "tok", multiline, strings.TrimSpace(multiline), 400},
		{"rewritten newline", "tok", multiline, strings.ReplaceAll(multiline, "\n", " "), 400},
		{"lowercased", "istanbul", "İstanbul", "istanbul", 400},
		{"normalized", "tok", "café", "cafe\u0301", 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, _ := newTrainingFixture(t)
			id, c, data := previewJob(t, f, func(c *training.Config) {
				c.Trigger = tc.trigger
				c.PreviewPrompts = []string{tc.raw, tc.raw} // Duplicate prompts remain distinct indexed images.
			})
			dir, m := previewSet(t, f, id, 0, c, data)
			for _, item := range m["images"].([]any) {
				item.(map[string]any)["prompt"] = tc.published
			}
			writePreviewManifest(t, dir, m)
			base := "/api/training/runs/" + itoa(id) + "/previews"
			code, out := f.json("GET", base, nil)
			if code != tc.want {
				t.Fatalf("list: %d %v, want %d", code, out, tc.want)
			}
			if code == 200 {
				images := out["previews"].([]any)[0].(map[string]any)["images"].([]any)
				if len(images) != 2 {
					t.Fatalf("duplicate prompts lost: %v", images)
				}
				for _, item := range images {
					if item.(map[string]any)["prompt"] != tc.published {
						t.Fatalf("prompt bytes changed: %v", item)
					}
				}
			}
			for i := range 2 {
				res, body := f.do("GET", fmt.Sprintf("%s/0/%d", base, i), nil)
				if res.StatusCode != tc.want || tc.want == 200 && !bytes.Equal(body, data) {
					t.Fatalf("serve: %d, want %d", res.StatusCode, tc.want)
				}
			}
		})
	}
}

// fidelitySet writes a set in the new format: per-image strengths, custom CFG and a non-square tile.
func fidelitySet(t *testing.T, f *fixture, id int64, step int, c training.Config, drop string) {
	t.Helper()
	w, h := training.PreviewSize(c)
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewRGBA(image.Rect(0, 0, w, h))); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(f.lib.Dir, "training", "runs", itoa(id), "previews", fmt.Sprintf("%09d", step))
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(b.Bytes())
	strengths := c.PreviewStrengths
	if step == 0 {
		strengths = []float64{0}
	}
	images := []any{}
	for i, prompt := range []string{"tok, a cat", "a TOKen"} {
		for _, strength := range strengths {
			file := fmt.Sprintf("%d.png", len(images))
			if err := os.WriteFile(filepath.Join(dir, file), b.Bytes(), 0600); err != nil {
				t.Fatal(err)
			}
			im := map[string]any{"prompt": prompt, "seed": (c.Seed + int64(i)) % 2147483648, "file": file, "sha256": hex.EncodeToString(sum[:]), "lora_strength": strength}
			delete(im, drop)
			images = append(images, im)
		}
	}
	writePreviewManifest(t, dir, map[string]any{"step": step, "width": w, "height": h, "inference_steps": 17,
		"guidance_scale": 2, "lora_strength": strengths[0], "images": images})
}

func TestTrainingPreviewFidelitySettings(t *testing.T) {
	fidelity := func(c *training.Config) {
		c.PreviewCFG, c.PreviewStrengths, c.PreviewAspect = 2, []float64{1, 1.4}, "3:4"
	}
	f, _ := newTrainingFixture(t)
	id, c, _ := previewJob(t, f, fidelity)
	fidelitySet(t, f, id, 0, c, "")
	fidelitySet(t, f, id, 2, c, "")
	base := "/api/training/runs/" + itoa(id) + "/previews"
	code, out := f.json("GET", base, nil)
	if code != 200 {
		t.Fatalf("list: %d %v", code, out)
	}
	sets := out["previews"].([]any)
	checkpoint := sets[1].(map[string]any)
	images := checkpoint["images"].([]any)
	if checkpoint["width"] != float64(448) || checkpoint["height"] != float64(592) || checkpoint["guidance_scale"] != float64(2) || len(images) != 4 {
		t.Fatalf("checkpoint set: %v", checkpoint)
	}
	if got := images[1].(map[string]any); got["lora_strength"] != 1.4 || got["prompt"] != "tok, a cat" {
		t.Fatalf("image view: %v", got)
	}
	if res, _ := f.do("GET", base+"/2/3", nil); res.StatusCode != 200 {
		t.Fatalf("serve fourth image: %d", res.StatusCode)
	}
	if baseline := sets[0].(map[string]any)["images"].([]any); len(baseline) != 2 || baseline[0].(map[string]any)["lora_strength"] != float64(0) {
		t.Fatalf("baseline: %v", baseline)
	}
	fidelitySet(t, f, id, 4, c, "lora_strength")
	if code, _ := f.json("GET", base, nil); code == 200 {
		t.Fatal("accepted a set without per-image strengths")
	}
}
