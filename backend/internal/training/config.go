// Package training owns file-backed datasets, immutable snapshots and LoRAs.
// Jobs in the existing job store remain authoritative for run lifecycle.
package training

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

type Config struct {
	Name    string `json:"name"`
	Base    string `json:"base"`
	Trigger string `json:"trigger"`
	Steps   int    `json:"steps"`
	Rank    int    `json:"rank"`
	Alpha   int    `json:"alpha,omitempty"` // 0 = rank (legacy behavior)
	// Share of steps trained on the trigger alone (or an empty caption). Works with cached embeddings.
	CaptionDropout float64  `json:"caption_dropout,omitempty"`
	LearningRate   float64  `json:"learning_rate"`
	Resolution     int      `json:"resolution"`
	SaveEvery      int      `json:"save_every"`
	Seed           int64    `json:"seed"`
	PreviewPrompts []string `json:"preview_prompts,omitempty"`
	PreviewSteps   int      `json:"preview_steps,omitempty"`
	// Preview fidelity. Omitted values keep the legacy previews: model CFG, strength 1, square.
	PreviewCFG       float64   `json:"preview_cfg,omitempty"`
	PreviewStrengths []float64 `json:"preview_strengths,omitempty"`
	PreviewAspect    string    `json:"preview_aspect,omitempty"`
}

// PreviewAspects are width:height ratios; the empty default is square.
var PreviewAspects = map[string][2]float64{"2:3": {2, 3}, "3:2": {3, 2}, "3:4": {3, 4}, "4:3": {4, 3}, "9:16": {9, 16}, "16:9": {16, 9}}

// PreviewSize keeps about resolution² pixels, both sides multiples of 16.
// The worker and the frontend use the same formula.
func PreviewSize(c Config) (int, int) {
	ratio, ok := PreviewAspects[c.PreviewAspect]
	if !ok {
		return c.Resolution, c.Resolution
	}
	side := func(r float64) int { return 16 * int(math.Floor(float64(c.Resolution)*math.Sqrt(r)/16+0.5)) }
	return side(ratio[0] / ratio[1]), side(ratio[1] / ratio[0])
}

// PreviewStrengthList is the checkpoint LoRA strengths; legacy configs use 1.
func PreviewStrengthList(c Config) []float64 {
	if len(c.PreviewStrengths) == 0 {
		return []float64{1}
	}
	return c.PreviewStrengths
}

// Equal treats omitted and empty preview prompt lists as the same configuration.
func (c Config) Equal(other Config) bool {
	return c.Name == other.Name && c.Base == other.Base && c.Trigger == other.Trigger &&
		c.Steps == other.Steps && c.Rank == other.Rank && c.Alpha == other.Alpha && c.CaptionDropout == other.CaptionDropout && c.LearningRate == other.LearningRate &&
		c.Resolution == other.Resolution && c.SaveEvery == other.SaveEvery && c.Seed == other.Seed &&
		c.PreviewSteps == other.PreviewSteps && slices.Equal(c.PreviewPrompts, other.PreviewPrompts) &&
		c.PreviewCFG == other.PreviewCFG && slices.Equal(c.PreviewStrengths, other.PreviewStrengths) && c.PreviewAspect == other.PreviewAspect
}

// SameRun is Equal without steps: a run continued to more steps keeps its snapshot.
func (c Config) SameRun(other Config) bool {
	c.Steps = other.Steps
	return c.Equal(other)
}

// Base is one trainable model: the job kind and worker that train it, and the preview
// inference steps and toolkit CFG used when a config leaves them at 0. The worker's
// PREVIEW_DEFAULTS (workers/moss-train/previews.py) and the frontend use the same values.
type Base struct {
	Kind, Worker string
	PreviewSteps int
	PreviewCFG   float64
}

var Bases = map[string]Base{
	"sft":    {"moss.train", "moss-train", 50, 3},
	"base":   {"moss.train", "moss-train", 50, 3},
	"krea2":  {"krea.train", "krea-train", 52, 4.5},   // toolkit CFG 4.5 matches official RAW's native CFG 3.5
	"qwen2":  {"qwen.train", "qwen-train", 40, 1},     // the official 2.1 sampling: no guidance
	"zimage": {"zimage.train", "zimage-train", 8, 1},  // Turbo with the training adapter inverted; toolkit CFG 1 = no guidance
	"flux3":  {"flux3.train", "flux3-train", 50, 3.5}, // BFL model card for Klein base
}

// TrainingWorker is the worker for a training kind, or "" if kind trains nothing.
func TrainingWorker(kind string) string {
	for _, b := range Bases {
		if b.Kind == kind {
			return b.Worker
		}
	}
	return ""
}

func DefaultConfig(name string) Config {
	return Config{Name: name, Base: "sft", Steps: 1000, Rank: 16, LearningRate: 1e-4, Resolution: 768, SaveEvery: 250, Seed: 42}
}

func validText(s string, limit int, singleLine bool) bool {
	return utf8.ValidString(s) && utf8.RuneCountInString(s) <= limit && !strings.ContainsFunc(s, func(r rune) bool {
		return (singleLine && (r == '\u2028' || r == '\u2029')) || unicode.IsControl(r) && (singleLine || (r != '\n' && r != '\r' && r != '\t'))
	})
}

func ValidateConfig(c Config) error {
	switch {
	case strings.TrimSpace(c.Name) == "" || !validText(c.Name, 80, true):
		return fmt.Errorf("name must be 1–80 characters on one line")
	case Bases[c.Base].Kind == "":
		return fmt.Errorf("base must be one of sft, base, krea2, qwen2, zimage or flux3")
	case !validText(c.Trigger, 80, true):
		return fmt.Errorf("trigger must be at most 80 characters on one line")
	case c.Steps < 1 || c.Steps > 20000:
		return fmt.Errorf("steps must be 1–20000")
	case !slices.Contains([]int{4, 8, 16, 32, 64}, c.Rank):
		return fmt.Errorf("rank must be 4, 8, 16, 32 or 64")
	case c.Alpha < 0 || c.Alpha > 128:
		return fmt.Errorf("alpha must be 0 (same as rank) or 1–128")
	case !(c.CaptionDropout >= 0 && c.CaptionDropout <= 0.3):
		return fmt.Errorf("caption_dropout must be 0–0.3")
	case math.IsNaN(c.LearningRate) || math.IsInf(c.LearningRate, 0) || c.LearningRate < 1e-6 || c.LearningRate > 1e-3:
		return fmt.Errorf("learning_rate must be 1e-6–1e-3")
	case !slices.Contains([]int{512, 768, 1024}, c.Resolution):
		return fmt.Errorf("resolution must be 512, 768 or 1024")
	case c.SaveEvery < 1 || c.SaveEvery > 1000:
		return fmt.Errorf("save_every must be 1–1000")
	case c.Seed < 0 || c.Seed > 2147483647:
		return fmt.Errorf("seed must be 0–2147483647")
	case c.PreviewSteps < 0 || c.PreviewSteps > 100:
		return fmt.Errorf("preview_steps must be 0 (model default) or 1–100")
	case len(c.PreviewPrompts) > 4:
		return fmt.Errorf("at most 4 preview_prompts allowed")
	case len(c.PreviewPrompts) > 0 && (c.Steps+c.SaveEvery-1)/c.SaveEvery*len(PreviewStrengthList(c)) > 100:
		return fmt.Errorf("previews allow at most 100 saved checkpoints × strengths; increase save_every")
	case c.PreviewCFG != 0 && !(c.PreviewCFG >= 1 && c.PreviewCFG <= 10):
		return fmt.Errorf("preview_cfg must be 0 (model default) or 1–10")
	case len(c.PreviewStrengths) > 3:
		return fmt.Errorf("at most 3 preview_strengths allowed")
	case c.PreviewAspect != "" && PreviewAspects[c.PreviewAspect] == [2]float64{}:
		return fmt.Errorf("preview_aspect must be empty (square) or one of 2:3, 3:2, 3:4, 4:3, 9:16, 16:9")
	}
	for i, strength := range c.PreviewStrengths {
		if !(strength >= 0.1 && strength <= 2) || slices.Contains(c.PreviewStrengths[:i], strength) {
			return fmt.Errorf("preview_strengths must be distinct values of 0.1–2")
		}
	}
	for _, prompt := range c.PreviewPrompts {
		if strings.TrimSpace(prompt) == "" || !validText(prompt, 2000, false) {
			return fmt.Errorf("preview_prompts must be nonblank text of at most 2000 characters without invalid controls")
		}
	}
	return nil
}

type ImageEdit struct {
	DetailedCaption *string  `json:"detailed_caption,omitempty"`
	ID              string   `json:"id"`
	Caption         string   `json:"caption"`
	Tags            []string `json:"tags"`
}

func ValidateCaption(caption string, tags []string) error {
	if !validText(caption, 2000, false) {
		return fmt.Errorf("caption must be at most 2000 characters without control characters")
	}
	if len(tags) > 32 {
		return fmt.Errorf("at most 32 tags allowed")
	}
	for _, tag := range tags {
		if !validText(tag, 64, true) {
			return fmt.Errorf("tags must be at most 64 characters on one line")
		}
	}
	return nil
}

func (c *Config) UnmarshalJSON(raw []byte) error {
	type fields Config
	v := fields(DefaultConfig(""))
	var object map[string]json.RawMessage
	if err := json.Unmarshal(raw, &object); err != nil || object == nil {
		return fmt.Errorf("config must be an object")
	}
	if err := rejectNullJSON(raw); err != nil {
		return err
	}
	if err := decodeStrict(raw, &v); err != nil {
		return err
	}
	if err := ValidateConfig(Config(v)); err != nil {
		return err
	}
	*c = Config(v)
	return nil
}

// decodeStrict also rejects duplicate keys: ambiguous manifests must not have
// different meanings to Go, the trainer and a safetensors loader.
func decodeStrict(raw []byte, v any) error {
	d := json.NewDecoder(bytes.NewReader(raw))
	var walk func() error
	walk = func() error {
		tok, err := d.Token()
		if err != nil {
			return err
		}
		delim, ok := tok.(json.Delim)
		if !ok {
			return nil
		}
		switch delim {
		case '{':
			seen := map[string]bool{}
			for d.More() {
				key, err := d.Token()
				if err != nil {
					return err
				}
				s, ok := key.(string)
				if !ok || seen[s] {
					return fmt.Errorf("duplicate or invalid JSON key %v", key)
				}
				seen[s] = true
				if err := walk(); err != nil {
					return err
				}
			}
		case '[':
			for d.More() {
				if err := walk(); err != nil {
					return err
				}
			}
		default:
			return fmt.Errorf("unexpected JSON delimiter")
		}
		_, err = d.Token()
		return err
	}
	if err := walk(); err != nil {
		return err
	}
	if _, err := d.Token(); err != io.EOF {
		return fmt.Errorf("unexpected data after JSON value")
	}
	d = json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	return d.Decode(v)
}

func rejectNullJSON(raw []byte) error {
	d := json.NewDecoder(bytes.NewReader(raw))
	for {
		token, err := d.Token()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if token == nil {
			return fmt.Errorf("null JSON values are not allowed")
		}
	}
}
