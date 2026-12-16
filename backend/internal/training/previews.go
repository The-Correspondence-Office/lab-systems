package training

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
)

const MaxPreviewImageBytes int64 = 16 << 20

// Preview is one atomically published worker set, not a general artifact record.
type Preview struct {
	Step           int            `json:"step"`
	Width          int            `json:"width"`
	Height         int            `json:"height"`
	InferenceSteps int            `json:"inference_steps"`
	GuidanceScale  float64        `json:"guidance_scale"`
	LoRAStrength   float64        `json:"lora_strength"`
	Images         []PreviewImage `json:"images"`
}

type PreviewImage struct {
	Prompt string `json:"prompt"`
	Seed   int64  `json:"seed"`
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
	// Set only when the config has preview_strengths; legacy sets use the set strength.
	LoRAStrength *float64 `json:"lora_strength,omitempty"`
}

func exactPreviewFields(raw []byte, keys ...string) (map[string]json.RawMessage, error) {
	if err := rejectNullJSON(raw); err != nil {
		return nil, err
	}
	var fields map[string]json.RawMessage
	if err := decodeStrict(raw, &fields); err != nil {
		return nil, err
	}
	if len(fields) != len(keys) {
		return nil, fmt.Errorf("unexpected preview fields")
	}
	for _, key := range keys {
		if _, ok := fields[key]; !ok {
			return nil, fmt.Errorf("missing preview field %s", key)
		}
	}
	return fields, nil
}

func (p *Preview) UnmarshalJSON(raw []byte) error {
	fields, err := exactPreviewFields(raw, "step", "width", "height", "inference_steps", "guidance_scale", "lora_strength", "images")
	if err != nil {
		return err
	}
	var images []json.RawMessage
	if err := json.Unmarshal(fields["images"], &images); err != nil {
		return err
	}
	for _, raw := range images {
		if _, err := exactPreviewFields(raw, "prompt", "seed", "file", "sha256"); err != nil {
			if _, err := exactPreviewFields(raw, "prompt", "seed", "file", "sha256", "lora_strength"); err != nil {
				return err
			}
		}
	}
	type wire Preview
	return decodeStrict(raw, (*wire)(p))
}

func previewDir(jobID int64) string {
	return "runs/" + strconv.FormatInt(jobID, 10) + "/previews"
}

func previewStep(c Config, step int) bool {
	return len(c.PreviewPrompts) > 0 && step >= 0 && step <= c.Steps &&
		(step == 0 || step == c.Steps || step%c.SaveEvery == 0)
}

func (s *Store) preview(jobID int64, c Config, step int) (Preview, error) {
	if jobID <= 0 || !previewStep(c, step) {
		return Preview{}, ErrNotFound
	}
	dir := fmt.Sprintf("%s/%09d", previewDir(jobID), step)
	manifest := dir + "/manifest.json"
	if err := s.check(manifest); err != nil {
		return Preview{}, err
	}
	info, err := s.root.Stat(manifest)
	if err != nil {
		return Preview{}, err
	}
	if !info.Mode().IsRegular() {
		return Preview{}, invalid("preview manifest is not a regular file")
	}
	var p Preview
	if err := s.readJSON(manifest, &p); err != nil {
		return Preview{}, err
	}
	steps, guidance := c.PreviewSteps, c.PreviewCFG
	if guidance == 0 {
		guidance = Bases[c.Base].PreviewCFG
	}
	if steps == 0 {
		steps = Bases[c.Base].PreviewSteps
	}
	// The baseline renders each prompt once without the LoRA; a checkpoint once per strength.
	strengths := PreviewStrengthList(c)
	if step == 0 {
		strengths = []float64{0}
	}
	width, height := PreviewSize(c)
	if p.Step != step || p.Width != width || p.Height != height || p.InferenceSteps != steps || p.GuidanceScale != guidance || p.LoRAStrength != strengths[0] || len(p.Images) != len(c.PreviewPrompts)*len(strengths) {
		return Preview{}, invalid("preview settings do not match frozen config")
	}
	for k, im := range p.Images {
		i, strength := k/len(strengths), strengths[k%len(strengths)]
		if (im.LoRAStrength == nil) != (len(c.PreviewStrengths) == 0) || im.LoRAStrength != nil && *im.LoRAStrength != strength {
			return Preview{}, invalid("invalid preview image strength")
		}
		prompt := c.PreviewPrompts[i]
		// The worker owns exact trigger insertion (Go/Python Unicode lowercase differs).
		// Check only byte-exact provenance: frozen raw text or its trigger-prefixed form.
		validPrompt := im.Prompt == prompt || c.Trigger != "" && im.Prompt == c.Trigger+", "+prompt
		hash, err := hex.DecodeString(im.SHA256)
		if !validPrompt || im.Seed != (c.Seed+int64(i))%2147483648 || im.File != strconv.Itoa(k)+".png" || err != nil || len(hash) != sha256.Size || strings.ToLower(im.SHA256) != im.SHA256 {
			return Preview{}, invalid("invalid preview image metadata")
		}
		f, err := s.openPreviewImage(dir+"/"+im.File, width, height)
		if err != nil {
			return Preview{}, err
		}
		f.Close()
	}
	return p, nil
}

// openPreviewImage only checks bounded metadata/headers. Listing never hashes or
// decodes every PNG payload; serving validates the requested image in full.
func (s *Store) openPreviewImage(path string, width, height int) (*os.File, error) {
	if err := s.check(path); err != nil {
		return nil, err
	}
	f, err := s.root.Open(path)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err == nil && (!info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > MaxPreviewImageBytes) {
		err = invalid("invalid preview PNG size or file type")
	}
	if err == nil {
		cfg, decodeErr := png.DecodeConfig(io.LimitReader(f, 64<<10))
		if decodeErr != nil || cfg.Width != width || cfg.Height != height {
			err = invalid("invalid preview PNG dimensions or header")
		}
	}
	if err == nil {
		_, err = f.Seek(0, io.SeekStart)
	}
	if err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

func (s *Store) Previews(jobID int64, c Config) ([]Preview, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ValidateConfig(c); err != nil || jobID <= 0 {
		return nil, invalid("invalid preview run config")
	}
	out := []Preview{}
	if len(c.PreviewPrompts) == 0 {
		return out, nil
	}
	path := previewDir(jobID)
	if err := s.check(path); errors.Is(err, ErrNotFound) {
		return out, nil
	} else if err != nil {
		return nil, err
	}
	f, err := s.root.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, invalid("preview path is not a directory")
	}
	entries, err := f.ReadDir(-1)
	if err != nil {
		return nil, err
	}
	for _, entry := range entries {
		step, err := strconv.Atoi(entry.Name())
		if err != nil || entry.Name() != fmt.Sprintf("%09d", step) {
			continue // Ignore staging/unpublished directories and unrelated files.
		}
		p, err := s.preview(jobID, c, step)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	slices.SortFunc(out, func(a, b Preview) int { return a.Step - b.Step })
	return out, nil
}

// PreviewPNG returns verified bytes, never a path that the HTTP layer reopens.
func (s *Store) PreviewPNG(ctx context.Context, jobID int64, c Config, step, index int) ([]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ValidateConfig(c); err != nil {
		return nil, invalid("invalid preview run config")
	}
	p, err := s.preview(jobID, c, step)
	if err != nil {
		return nil, err
	}
	if index < 0 || index >= len(p.Images) {
		return nil, ErrNotFound
	}
	im := p.Images[index]
	f, err := s.openPreviewImage(fmt.Sprintf("%s/%09d/%s", previewDir(jobID), step, im.File), p.Width, p.Height)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, MaxPreviewImageBytes+1))
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(raw)
	if int64(len(raw)) > MaxPreviewImageBytes || hex.EncodeToString(sum[:]) != im.SHA256 {
		return nil, invalid("preview PNG checksum or size mismatch")
	}
	if !bytes.HasPrefix(raw, []byte("\x89PNG\r\n\x1a\n")) {
		return nil, invalid("invalid preview PNG")
	}
	// Reuse the existing single-frame image validator (PNG only here), with a
	// second dimension check against bytes to catch changes after header validation.
	width, height, mime, err := validateImage(ctx, "", raw)
	if err != nil {
		return nil, err
	}
	if mime != "image/png" || width != p.Width || height != p.Height {
		return nil, invalid("invalid preview PNG")
	}
	return raw, nil
}
