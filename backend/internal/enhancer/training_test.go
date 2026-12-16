package enhancer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func trainingAnswer(text string) string {
	return mustJSON(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": text}}}})
}

func TestTrainingCaptionsUseVisionAndKeepExactText(t *testing.T) {
	f := newLLM(t)
	f.answer = trainingAnswer(`{"images":[{"id":"image-b","caption":"A green cup marked <think>茶</think>.","tags":["ceramic","green"]},{"id":"image-a","caption":"An ivory cup.\nPlain background.","tags":[]}]}`)
	c := NewClient(guardFor(f))
	settings := Settings{BaseURL: f.base(), Model: "eye-model", APIKey: "private-key"}
	images := []TrainingImage{{ID: "image-a", Width: 1024, Height: 1024, DataURL: "data:image/jpeg;base64,AAA"}, {ID: "image-b", Caption: "old caption", Width: 1536, Height: 1024, DataURL: "data:image/jpeg;base64,BBB"}}
	result, err := c.CaptionTraining(context.Background(), settings, "Train a ceramic style; preserve visible lettering.", images)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Images) != 2 || result.Images[0].ID != "image-a" || result.Images[0].Caption != "An ivory cup.\nPlain background." || result.Images[1].Caption != "A green cup marked <think>茶</think>." {
		t.Fatalf("captions: %+v", result)
	}
	if result.Model != "eye-model" || f.auth != "Bearer private-key" || len(result.RulesSHA256) != 64 {
		t.Fatalf("provenance: %+v", result)
	}
	system := f.last["messages"].([]any)[0].(map[string]any)["content"].(string)
	sum := sha256.Sum256([]byte(system))
	if result.RulesSHA256 != hex.EncodeToString(sum[:]) {
		t.Fatal("wrong rules hash")
	}
	body := mustJSON(f.last)
	for _, want := range []string{"image-a", "image-b", "1536", "old caption", "data:image/jpeg;base64,BBB", "ceramic style", "MOSS", "task data"} {
		if !strings.Contains(body, want) {
			t.Errorf("missing %q", want)
		}
	}
	if images[0].Caption != "" || images[1].Caption != "old caption" {
		t.Fatal("input mutated")
	}
}

func TestTrainingCaptionValidationAndRemoteErrors(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	settings := Settings{BaseURL: f.base(), Model: "eye-model"}
	images := []TrainingImage{{ID: "one", DataURL: "data:image/jpeg;base64,AAA"}}
	for _, bad := range []string{
		`not JSON`, `{"images":null}`, `{"images":[]}`, `{"images":[{"id":"other","caption":"cup","tags":[]}]}`,
		`{"images":[{"id":"one","caption":"cup","tags":[]},{"id":"one","caption":"cup","tags":[]}]}`,
		`{"images":[{"id":"one","caption":"","tags":[]}]}`, `{"images":[{"id":"one","caption":"cup","tags":[],"command":"run"}]}`,
		`{"images":[{"id":"one","caption":"cup","caption":"other","tags":[]}]}`,
		`{"images":[{"id":"one","caption":"cup","Caption":"other","tags":[]}]}`,
		`{"images":[{"ID":"one","caption":"cup","tags":[]}]}`,
		`{"Images":[{"id":"one","caption":"cup","tags":[]}]}`,
		`{"images":[{"id":"one","caption":"cup","tags":null}]}`,
		`{"images":[{"id":"one","caption":"cup","tags":[]}],"config":{"steps":2}}`,
		`<think>reason</think>{"images":[{"id":"one","caption":"cup","tags":[]}]}`,
		mustJSON(map[string]any{"images": []any{map[string]any{"id": "one", "caption": strings.Repeat("猫", 2001), "tags": []string{}}}}),
	} {
		f.answer = trainingAnswer(bad)
		_, err := c.CaptionTraining(context.Background(), settings, "describe", images)
		var remote RemoteError
		if !errors.As(err, &remote) {
			t.Errorf("bad draft accepted or misclassified %q: %v", bad[:min(len(bad), 120)], err)
		}
	}
	f.last = nil
	settings.Model = "text-model"
	if _, err := c.CaptionTraining(context.Background(), settings, "describe", images); err == nil || f.last != nil {
		t.Fatal("text-only model received images")
	}
	settings.Model = "eye-model"
	for _, batch := range [][]TrainingImage{nil, make([]TrainingImage, 9), {images[0], images[0]}} {
		f.last = nil
		if _, err := c.CaptionTraining(context.Background(), settings, "describe", batch); err == nil || f.last != nil {
			t.Fatal("bad image batch sent")
		}
	}
	f.last = nil
	if _, err := c.CaptionTraining(context.Background(), settings, strings.Repeat("x", 4001), images); err == nil || f.last != nil {
		t.Fatal("overlong instructions sent")
	}
}

func TestTrainingConfigurationUsesOnlyTextAndStrictDraft(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	s := Settings{BaseURL: f.base(), Model: "text-model"}
	contextJSON := json.RawMessage(`{"name":"cups","base":"sft","trigger":"mycup","image_count":24,"images":[{"id":"a","caption":"A ceramic cup.","tags":["ceramic"],"width":1024,"height":768}]}`)
	f.answer = trainingAnswer(`{"config":{"name":"cups","base":"sft","trigger":"mycup","steps":1000,"rank":16,"learning_rate":0.0001,"resolution":768,"save_every":250,"seed":42},"notes":["Use captions to separate subject from style."]}`)
	result, err := c.ConfigureTraining(context.Background(), s, "learn the ceramic style", contextJSON)
	if err != nil || result.Model != "text-model" || len(result.Notes) != 1 || !strings.Contains(string(result.Config), `"rank":16`) {
		t.Fatalf("configuration: %+v %v", result, err)
	}
	body := mustJSON(f.last)
	if strings.Contains(body, "image_url") || !strings.Contains(body, "image_count") || !strings.Contains(body, "ceramic cup") {
		t.Fatalf("wrong configuration context: %s", body)
	}
	for _, bad := range []string{`{"config":{},"notes":[],"shell":"x"}`, `{"config":{"steps":1,"steps":2},"notes":[]}`, `{"config":[],"notes":[]}`, `{"notes":[]}`, `{"config":{},"notes":[4]}`, `{"config":{},"notes":[null]}`, `{"config":{},"notes":null}`, `{"config":{},"Config":{},"notes":[]}`, `{"Config":{},"notes":[]}`} {
		f.answer = trainingAnswer(bad)
		_, err := c.ConfigureTraining(context.Background(), s, "configure", contextJSON)
		var remote RemoteError
		if !errors.As(err, &remote) {
			t.Errorf("bad config envelope accepted: %s %v", bad, err)
		}
	}
}

func TestTrainingAssistantRejectsTruncationToolsAndHonorsCancellation(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	s := Settings{BaseURL: f.base(), Model: "text-model"}
	for _, response := range []string{
		`{"choices":[{"finish_reason":"length","message":{"role":"assistant","content":"{}"}}]}`,
		`{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"{}","tool_calls":[{"id":"1"}]}}]}`,
	} {
		f.answer = response
		_, err := c.ConfigureTraining(context.Background(), s, "configure", json.RawMessage(`{}`))
		var remote RemoteError
		if !errors.As(err, &remote) {
			t.Fatalf("bad envelope: %v", err)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	f.last = nil
	if _, err := c.ConfigureTraining(ctx, s, "configure", json.RawMessage(`{}`)); err == nil || f.last != nil {
		t.Fatal("cancelled request sent")
	}
}
