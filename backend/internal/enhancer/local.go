package enhancer

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

var ErrLocalBusy = errors.New("local Qwen VL is busy; try again later")

// LocalCaptions has its own transport. The remote enhancer must never inherit
// the loopback exception, and the local client never gets user settings or keys.
type LocalCaptions struct {
	client   *Client
	settings Settings
	busy     sync.Mutex
}

func NewLocalCaptions(port int) *LocalCaptions {
	return &LocalCaptions{
		client:   NewClient(&Guard{Hosts: []string{"127.0.0.1"}, LoopbackPorts: []int{port}}),
		settings: Settings{BaseURL: fmt.Sprintf("http://127.0.0.1:%d/v1", port), Model: "qwen3-vl"},
	}
}

func (l *LocalCaptions) Suggest(ctx context.Context, instructions string, images []TrainingImage) (TrainingCaptionResult, error) {
	if err := validateCaptionRequest(l.settings, instructions, images); err != nil {
		return TrainingCaptionResult{}, err
	}
	if !l.busy.TryLock() {
		return TrainingCaptionResult{}, ErrLocalBusy
	}
	defer l.busy.Unlock()
	ctx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	if err := l.client.checkVision(ctx, l.settings); err != nil {
		return TrainingCaptionResult{}, remote("local Qwen VL unavailable; check llama-server and the qwen3-vl alias")
	}
	// One image per context limits CPU memory and keeps captions independent.
	result := TrainingCaptionResult{Model: l.settings.Model}
	for _, image := range images {
		batch, err := l.client.captionBatch(ctx, l.settings, instructions, []TrainingImage{image}, captionSchema(image.ID))
		if err != nil {
			return TrainingCaptionResult{}, remote("local Qwen VL could not produce a valid caption; check the vision projector and context size")
		}
		result.RulesSHA256 = batch.RulesSHA256
		result.Images = append(result.Images, batch.Images...)
	}
	return result, nil
}

// Constrain decoding so a small model need not copy an opaque dataset ID.
func captionSchema(id string) any {
	edit := map[string]any{"type": "object", "additionalProperties": false, "required": []string{"id", "caption", "tags"}, "properties": map[string]any{
		"id": map[string]any{"const": id}, "caption": map[string]string{"type": "string"},
		"tags": map[string]any{"type": "array", "items": map[string]string{"type": "string"}},
	}}
	return map[string]any{"type": "object", "additionalProperties": false, "required": []string{"images"}, "properties": map[string]any{
		"images": map[string]any{"type": "array", "minItems": 1, "maxItems": 1, "items": edit},
	}}
}
