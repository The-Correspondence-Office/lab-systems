package enhancer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

const MaxTrainingImages = 8

// TrainingImage is one explicitly selected image and its current dataset metadata.
// DataURL is attached separately, never repeated in the textual context.
type TrainingImage struct {
	ID      string   `json:"id"`
	Caption string   `json:"caption"`
	Tags    []string `json:"tags"`
	Width   int      `json:"width"`
	Height  int      `json:"height"`
	DataURL string   `json:"-"`
}

type TrainingEdit struct {
	ID      string   `json:"id"`
	Caption string   `json:"caption"`
	Tags    []string `json:"tags"`
}

type TrainingCaptionResult struct {
	Images      []TrainingEdit `json:"images"`
	Model       string         `json:"model"`
	RulesSHA256 string         `json:"rules_sha256"`
}

type TrainingConfigResult struct {
	Config      json.RawMessage `json:"config"`
	Notes       []string        `json:"notes"`
	Model       string          `json:"model"`
	RulesSHA256 string          `json:"rules_sha256"`
}

// checkVision refuses known text-only or missing models before any image is sent.
func (c *Client) checkVision(ctx context.Context, settings Settings) error {
	models, err := c.models(ctx, settings)
	if err != nil {
		return err
	}
	i := slices.IndexFunc(models, func(m Model) bool { return m.ID == settings.Model })
	if i < 0 || (models[i].Vision != nil && !*models[i].Vision) {
		return errors.New("the selected model is missing or known to be text-only; no images were sent")
	}
	return nil
}

func trainingInstructions(instructions string) error {
	if !utf8.ValidString(instructions) || utf8.RuneCountInString(instructions) > 4000 {
		return errors.New("training instructions must be valid text of at most 4000 characters")
	}
	return nil
}

// trainingDraft validates the envelope without filtering literal markup inside JSON.
func trainingDraft(raw string, out any, fields ...string) (map[string]any, error) {
	object, err := strictJSONObject(raw)
	if err != nil {
		return nil, remote("invalid training proposal: %v", err)
	}
	if err := trainingFields(object, fields...); err != nil {
		return nil, err
	}
	decoder := json.NewDecoder(strings.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(out); err != nil {
		return nil, remote("invalid training proposal: %v", err)
	}
	return object, nil
}

// Go struct decoding is case-insensitive; inspect exact keys before trusting it.
func trainingFields(value any, fields ...string) error {
	object, ok := value.(map[string]any)
	if !ok || len(object) != len(fields) {
		return remote("training proposal fields must be exactly %v", fields)
	}
	for _, key := range fields {
		if _, exists := object[key]; !exists {
			return remote("training proposal is missing field %q", key)
		}
	}
	return nil
}

func (c *Client) trainingChat(ctx context.Context, settings Settings, ruleFile string, content []any, schema any) (string, string, error) {
	if !ValidModel(settings.Model) {
		return "", "", errors.New("choose a model in the settings first")
	}
	rules, err := rulesFS.ReadFile("rules/" + ruleFile)
	if err != nil {
		return "", "", err
	}
	payload := map[string]any{"model": settings.Model, "stream": false, "max_tokens": maxTokens, "messages": []any{
		map[string]any{"role": "system", "content": string(rules)}, map[string]any{"role": "user", "content": content},
	}}
	if schema != nil {
		payload["max_tokens"] = 768
		payload["temperature"] = 0.2
		payload["response_format"] = map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "captions", "schema": schema}}
	}
	var answer chatAnswer
	if err := c.call(ctx, settings, "POST", "/chat/completions", payload, &answer); err != nil {
		return "", "", err
	}
	raw, err := answer.rawText()
	if err != nil {
		return "", "", err
	}
	sum := sha256.Sum256(rules)
	return raw, hex.EncodeToString(sum[:]), nil
}

func validateCaptionRequest(settings Settings, instructions string, images []TrainingImage) error {
	if err := trainingInstructions(instructions); err != nil {
		return err
	}
	if !ValidModel(settings.Model) {
		return errors.New("choose a model in the settings first")
	}
	if len(images) < 1 || len(images) > MaxTrainingImages {
		return fmt.Errorf("choose 1 to %d dataset images per batch", MaxTrainingImages)
	}
	ids := map[string]bool{}
	for _, image := range images {
		if strings.TrimSpace(image.ID) == "" || ids[image.ID] || image.DataURL == "" {
			return errors.New("dataset image IDs must be unique and have image data")
		}
		ids[image.ID] = true
	}
	return nil
}

// CaptionTraining only proposes captions for this bounded batch; it never saves data.
func (c *Client) CaptionTraining(ctx context.Context, settings Settings, instructions string, images []TrainingImage) (TrainingCaptionResult, error) {
	ctx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	if err := validateCaptionRequest(settings, instructions, images); err != nil {
		return TrainingCaptionResult{}, err
	}
	if err := c.checkVision(ctx, settings); err != nil {
		return TrainingCaptionResult{}, err
	}
	return c.captionBatch(ctx, settings, instructions, images, nil)
}

func (c *Client) captionBatch(ctx context.Context, settings Settings, instructions string, images []TrainingImage, schema any) (TrainingCaptionResult, error) {
	task, _ := json.Marshal(map[string]any{"instructions": instructions, "images": images})
	content := []any{map[string]any{"type": "text", "text": string(task)}}
	for _, image := range images {
		label, _ := json.Marshal(map[string]string{"image_id": image.ID})
		content = append(content, map[string]any{"type": "text", "text": string(label)}, map[string]any{"type": "image_url", "image_url": map[string]string{"url": image.DataURL}})
	}
	raw, hash, err := c.trainingChat(ctx, settings, "training-captions.txt", content, schema)
	if err != nil {
		return TrainingCaptionResult{}, err
	}
	var draft struct {
		Images []TrainingEdit `json:"images"`
	}
	object, err := trainingDraft(raw, &draft, "images")
	if err != nil {
		return TrainingCaptionResult{}, err
	}
	values, ok := object["images"].([]any)
	if !ok {
		return TrainingCaptionResult{}, remote("training proposal images must be an array")
	}
	for _, value := range values {
		if err := trainingFields(value, "id", "caption", "tags"); err != nil {
			return TrainingCaptionResult{}, err
		}
		if _, ok := value.(map[string]any)["tags"].([]any); !ok {
			return TrainingCaptionResult{}, remote("training proposal tags must be an array")
		}
	}
	if len(draft.Images) != len(images) {
		return TrainingCaptionResult{}, remote("training proposal must caption every requested image exactly once")
	}
	edits := map[string]TrainingEdit{}
	for _, edit := range draft.Images {
		if !slices.ContainsFunc(images, func(i TrainingImage) bool { return i.ID == edit.ID }) {
			return TrainingCaptionResult{}, remote("training proposal includes an unrequested image")
		}
		if _, exists := edits[edit.ID]; exists {
			return TrainingCaptionResult{}, remote("training proposal repeats an image")
		}
		if strings.TrimSpace(edit.Caption) == "" || utf8.RuneCountInString(edit.Caption) > 2000 || len(edit.Tags) > 32 {
			return TrainingCaptionResult{}, remote("training proposal caption/tags exceed dataset limits")
		}
		for _, tag := range edit.Tags {
			if strings.TrimSpace(tag) == "" || utf8.RuneCountInString(tag) > 64 {
				return TrainingCaptionResult{}, remote("training proposal contains an invalid tag")
			}
		}
		if edit.Tags == nil {
			edit.Tags = []string{}
		}
		edits[edit.ID] = edit
	}
	ordered := make([]TrainingEdit, len(images))
	for i, image := range images {
		ordered[i] = edits[image.ID]
	}
	return TrainingCaptionResult{Images: ordered, Model: settings.Model, RulesSHA256: hash}, nil
}

// ConfigureTraining is text-only. The API validates the proposed config against
// training.Config and the fixed human-selected base/name/trigger before returning it.
func (c *Client) ConfigureTraining(ctx context.Context, settings Settings, instructions string, dataset json.RawMessage) (TrainingConfigResult, error) {
	ctx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	if err := trainingInstructions(instructions); err != nil {
		return TrainingConfigResult{}, err
	}
	if len(dataset) > 512<<10 {
		return TrainingConfigResult{}, errors.New("dataset summary is too large")
	}
	if _, err := strictJSONObject(string(dataset)); err != nil {
		return TrainingConfigResult{}, fmt.Errorf("dataset summary: %w", err)
	}
	task, _ := json.Marshal(map[string]any{"instructions": instructions, "dataset": dataset})
	raw, hash, err := c.trainingChat(ctx, settings, "training-config.txt", []any{map[string]any{"type": "text", "text": string(task)}}, nil)
	if err != nil {
		return TrainingConfigResult{}, err
	}
	var draft struct {
		Config json.RawMessage `json:"config"`
		Notes  []string        `json:"notes"`
	}
	object, err := trainingDraft(raw, &draft, "config", "notes")
	if err != nil {
		return TrainingConfigResult{}, err
	}
	notes, ok := object["notes"].([]any)
	if !ok {
		return TrainingConfigResult{}, remote("training proposal notes must be an array of strings")
	}
	for _, note := range notes {
		if _, ok := note.(string); !ok {
			return TrainingConfigResult{}, remote("training proposal notes must be strings")
		}
	}
	if _, err := strictJSONObject(string(draft.Config)); err != nil {
		return TrainingConfigResult{}, remote("training proposal config must be an object")
	}
	if len(draft.Notes) > 12 {
		return TrainingConfigResult{}, remote("training proposal has too many notes")
	}
	for _, note := range draft.Notes {
		if utf8.RuneCountInString(note) > 1000 {
			return TrainingConfigResult{}, remote("training proposal note is too long")
		}
	}
	if draft.Notes == nil {
		draft.Notes = []string{}
	}
	return TrainingConfigResult{Config: draft.Config, Notes: draft.Notes, Model: settings.Model, RulesSHA256: hash}, nil
}
