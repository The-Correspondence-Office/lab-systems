package training

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestConfigDefaultsAndValidation(t *testing.T) {
	c := DefaultConfig("portrait")
	if c.Base != "sft" || c.Steps != 1000 || c.Rank != 16 || c.Resolution != 768 || c.LearningRate != 1e-4 || c.SaveEvery != 250 || c.Seed != 42 {
		t.Fatalf("defaults: %+v", c)
	}
	if err := ValidateConfig(c); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*Config){
		"name": func(c *Config) { c.Name = " " }, "base": func(c *Config) { c.Base = "other" }, "trigger": func(c *Config) { c.Trigger = "a\nb" },
		"steps": func(c *Config) { c.Steps = 20001 }, "rank": func(c *Config) { c.Rank = 3 }, "rate": func(c *Config) { c.LearningRate = math.NaN() },
		"infinite": func(c *Config) { c.LearningRate = math.Inf(1) }, "resolution": func(c *Config) { c.Resolution = 256 }, "save": func(c *Config) { c.SaveEvery = 1001 }, "seed": func(c *Config) { c.Seed = -1 },
	} {
		t.Run(name, func(t *testing.T) {
			bad := c
			change(&bad)
			if ValidateConfig(bad) == nil {
				t.Fatal("accepted invalid config")
			}
		})
	}
	var decoded Config
	if err := json.Unmarshal([]byte(`{"name":"portrait"}`), &decoded); err != nil || !decoded.Equal(c) {
		t.Fatalf("decode defaults: %+v %v", decoded, err)
	}
	for _, raw := range []string{`{"name":"ok","path":"/tmp"}`, `{"name":"ok","steps":null}`, `null`, `{"name":"ok","steps":2,"steps":3}`, `{"name":"ok","learning_rate":1e999}`} {
		if json.Unmarshal([]byte(raw), &decoded) == nil {
			t.Errorf("accepted %s", raw)
		}
	}
}

func TestCaptionLimits(t *testing.T) {
	if err := ValidateCaption(strings.Repeat("猫", 2000), []string{strings.Repeat("猫", 64)}); err != nil {
		t.Fatal(err)
	}
	for _, edit := range []ImageEdit{{Caption: strings.Repeat("猫", 2001)}, {Tags: make([]string, 33)}, {Tags: []string{strings.Repeat("猫", 65)}}, {Caption: "bad\x00caption"}} {
		if ValidateCaption(edit.Caption, edit.Tags) == nil {
			t.Fatalf("accepted %+v", edit)
		}
	}
}

func TestWorkerParamsStrictAndRoundTrip(t *testing.T) {
	p := Params{Config: DefaultConfig("test"), Dataset: strings.Repeat("a", 32), ResumeFrom: 7}
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var got Params
	if err = json.Unmarshal(raw, &got); err != nil || !got.Config.Equal(p.Config) || got.Dataset != p.Dataset || got.ResumeFrom != p.ResumeFrom {
		t.Fatalf("params %+v %v JSON %s", got, err, raw)
	}
	for _, raw := range []string{`{"name":"x","dataset":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","seed":null}`, `{"name":"x","dataset":"../../escape"}`, `{"name":"x","dataset":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","resume_from":-1}`, `{"name":"x","dataset":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","path":"x"}`} {
		if json.Unmarshal([]byte(raw), &got) == nil {
			t.Errorf("accepted worker params %s", raw)
		}
	}
}

func TestPreviewConfigValidationAndLegacyShape(t *testing.T) {
	for _, extra := range []string{
		`"preview_prompts":[]`,
		`"preview_prompts":["a cat\nby a window"],"preview_steps":100`,
		`"preview_prompts":["` + strings.Repeat("猫", 2000) + `"],"preview_steps":1`,
		`"preview_prompts":["a"],"steps":101,"save_every":2`,
		`"preview_steps":0`,
	} {
		var c Config
		if err := json.Unmarshal([]byte(`{"name":"portrait",`+extra+`}`), &c); err != nil {
			t.Errorf("rejected valid preview config %s: %v", extra, err)
		}
	}
	for _, extra := range []string{
		`"preview_prompts":[" "]`, `"preview_prompts":["a","b","c","d","e"]`,
		`"preview_prompts":["bad\u0000text"]`, `"preview_prompts":["` + strings.Repeat("猫", 2001) + `"]`,
		`"preview_prompts":["a"],"steps":201,"save_every":2`,
		`"preview_prompts":null`, `"preview_prompts":[null]`, `"preview_steps":null`,
		`"preview_steps":-1`, `"preview_steps":101`,
	} {
		var c Config
		if json.Unmarshal([]byte(`{"name":"portrait",`+extra+`}`), &c) == nil {
			t.Errorf("accepted invalid preview config %s", extra)
		}
	}
	legacy := `{"name":"portrait","base":"sft","trigger":"","steps":1000,"rank":16,"learning_rate":0.0001,"resolution":768,"save_every":250,"seed":42}`
	for _, raw := range []string{`{"name":"portrait"}`, `{"name":"portrait","preview_prompts":[],"preview_steps":0}`} {
		var c Config
		if err := json.Unmarshal([]byte(raw), &c); err != nil {
			t.Fatal(err)
		}
		got, _ := json.Marshal(c)
		if string(got) != legacy {
			t.Fatalf("changed legacy fingerprint shape: %s", got)
		}
		p := Params{Config: c, Dataset: strings.Repeat("a", 32)}
		got, _ = json.Marshal(p)
		if want := strings.TrimSuffix(legacy, "}") + `,"dataset":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","resume_from":0}`; string(got) != want {
			t.Fatalf("changed legacy params shape: %s", got)
		}
	}
}

func TestConfigEqual(t *testing.T) {
	c := DefaultConfig("portrait")
	other := c
	other.PreviewPrompts = []string{}
	if !c.Equal(other) || !other.Equal(c) {
		t.Fatal("nil and empty preview lists must be equal")
	}
	other.PreviewPrompts = []string{"a cat", "a dog"}
	c.PreviewPrompts = []string{"a cat", "a dog"}
	if !c.Equal(other) {
		t.Fatal("equal prompt values compared by identity")
	}
	other.PreviewPrompts = []string{"a dog", "a cat"}
	if c.Equal(other) {
		t.Fatal("ignored prompt order")
	}
	other = c
	other.PreviewSteps = 10
	if c.Equal(other) {
		t.Fatal("ignored preview_steps")
	}
}

func TestAlphaIsOptionalAndBounded(t *testing.T) {
	c := DefaultConfig("a")
	raw, _ := json.Marshal(c)
	if strings.Contains(string(raw), "alpha") {
		t.Fatalf("omitted alpha must keep the legacy JSON shape: %s", raw)
	}
	for _, alpha := range []int{0, 1, 8, 128} {
		c.Alpha = alpha
		if err := ValidateConfig(c); err != nil {
			t.Errorf("alpha %d: %v", alpha, err)
		}
	}
	for _, alpha := range []int{-1, 129} {
		c.Alpha = alpha
		if ValidateConfig(c) == nil {
			t.Errorf("accepted alpha %d", alpha)
		}
	}
	other := DefaultConfig("a")
	other.Alpha = 8
	if DefaultConfig("a").Equal(other) {
		t.Fatal("Equal ignores alpha")
	}
}

func TestCaptionDropoutIsOptionalAndBounded(t *testing.T) {
	c := DefaultConfig("a")
	if raw, _ := json.Marshal(c); strings.Contains(string(raw), "caption_dropout") {
		t.Fatalf("omitted caption_dropout must keep the legacy JSON shape: %s", raw)
	}
	for _, rate := range []float64{0, 0.05, 0.3} {
		c.CaptionDropout = rate
		if err := ValidateConfig(c); err != nil {
			t.Errorf("rate %v: %v", rate, err)
		}
	}
	for _, rate := range []float64{-0.01, 0.31, math.NaN()} {
		c.CaptionDropout = rate
		if ValidateConfig(c) == nil {
			t.Errorf("accepted rate %v", rate)
		}
	}
	other := DefaultConfig("a")
	other.CaptionDropout = 0.05
	if DefaultConfig("a").Equal(other) {
		t.Fatal("Equal ignores caption_dropout")
	}
}

func TestPreviewFidelityConfig(t *testing.T) {
	base := `{"name":"p","preview_prompts":["a"],`
	for _, extra := range []string{
		`"preview_cfg":0`, `"preview_cfg":1`, `"preview_cfg":10`,
		`"preview_strengths":[1,1.4]`, `"preview_strengths":[0.5,1,2]`,
		`"preview_aspect":"3:4"`, `"preview_aspect":"16:9"`,
		`"preview_strengths":[1,1.4],"steps":100,"save_every":2`,
	} {
		var c Config
		if err := json.Unmarshal([]byte(base+extra+`}`), &c); err != nil {
			t.Errorf("rejected %s: %v", extra, err)
		}
	}
	for _, extra := range []string{
		`"preview_cfg":0.5`, `"preview_cfg":10.5`, `"preview_strengths":[0]`, `"preview_strengths":[2.5]`,
		`"preview_strengths":[1,1]`, `"preview_strengths":[0.5,1,1.5,2]`, `"preview_aspect":"1:1"`, `"preview_aspect":"5:4"`,
		`"preview_strengths":[1,1.4],"steps":101,"save_every":1`,
	} {
		var c Config
		if json.Unmarshal([]byte(base+extra+`}`), &c) == nil {
			t.Errorf("accepted %s", extra)
		}
	}
	for _, tc := range []struct {
		aspect     string
		resolution int
		w, h       int
	}{{"", 1024, 1024, 1024}, {"3:4", 1024, 880, 1184}, {"9:16", 1024, 768, 1360}, {"2:3", 1024, 832, 1248}, {"16:9", 512, 688, 384}} {
		c := DefaultConfig("p")
		c.PreviewAspect, c.Resolution = tc.aspect, tc.resolution
		if w, h := PreviewSize(c); w != tc.w || h != tc.h {
			t.Errorf("%s at %d: %dx%d, want %dx%d", tc.aspect, tc.resolution, w, h, tc.w, tc.h)
		}
	}
}

func TestTrainingBasesRouteAndValidate(t *testing.T) {
	for base, kind := range map[string]string{"sft": "moss.train", "base": "moss.train", "krea2": "krea.train", "qwen2": "qwen.train", "zimage": "zimage.train", "flux3": "flux3.train"} {
		c := DefaultConfig("x")
		c.Base = base
		if err := ValidateConfig(c); err != nil {
			t.Errorf("%s: %v", base, err)
		}
		if b, ok := Bases[base]; !ok || b.Kind != kind || b.Worker != strings.TrimSuffix(kind, ".train")+"-train" {
			t.Errorf("%s routes to %+v", base, b)
		}
	}
	c := DefaultConfig("x")
	c.Base = "sdxl"
	if ValidateConfig(c) == nil {
		t.Error("unknown base accepted")
	}
}
