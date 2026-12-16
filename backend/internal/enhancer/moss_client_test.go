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

func mossAnswer(value any) string {
	return mustJSON(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": mustJSON(value)}}}})
}

func TestMossEnhanceCaptionAndRules(t *testing.T) {
	f := newLLM(t)
	caption := "An ivory cup marked \"茶\".\nKeep this exact second line."
	f.answer = mossAnswer(map[string]any{"caption": caption})
	c := NewClient(guardFor(f))
	r, err := c.Enhance(context.Background(), Request{Settings: Settings{BaseURL: f.base(), Model: "text-model"}, Rules: "moss", Prompt: "an ivory cup marked 茶"})
	if err != nil || r.Prompt != caption {
		t.Fatalf("caption: %+v %v", r, err)
	}
	rules, limit, err := RulesText("moss")
	if err != nil || limit != 16000 {
		t.Fatalf("MOSS rules: %d %v", limit, err)
	}
	for _, want := range []string{"Faithfulness is more important", "MOSS-Image", "bbox_coord_space", "xyxy", "caption", "no shell"} {
		if !strings.Contains(rules, want) {
			t.Errorf("missing guidance %q", want)
		}
	}
	sum := sha256.Sum256([]byte(rules))
	if r.RulesSHA256 != hex.EncodeToString(sum[:]) || r.Model != "text-model" {
		t.Fatalf("provenance: %+v", r)
	}
	user := mustJSON(f.last["messages"].([]any)[1])
	for _, want := range []string{`\"width\":1024`, `\"height\":1024`, "Character limit: 16000", "an ivory cup marked 茶"} {
		if !strings.Contains(user, want) {
			t.Errorf("missing user context %q: %s", want, user)
		}
	}
}

func TestMossEnhanceCompilesLayoutAndPreparesExistingLayout(t *testing.T) {
	f := newLLM(t)
	draft := map[string]any{"width": 1536, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
		"summary": map[string]any{"caption": "An ivory ceramic campaign.", "canvas": "single"},
		"items":   []any{map[string]any{"label": "text", "caption": "Dark-green lettering.", "text": "一杯温暖\n\"MOSS\" 🪴", "bbox": []int{928, 272, 1408, 448}}}}
	f.answer = mossAnswer(draft)
	c := NewClient(guardFor(f))
	req := Request{Settings: Settings{BaseURL: f.base(), Model: "text-model"}, Rules: "moss", Prompt: "a poster reading 一杯温暖",
		Context: json.RawMessage(`{"width":1536,"height":1024,"model":"moody-moss-v1","profile":"standard","steps":25,"cfg":3}`)}
	r, err := c.Enhance(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	if err := json.Unmarshal([]byte(r.Prompt), &out); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(r.Prompt, "\n") || out["bbox_coord_space"] != "abs_centralized" || out["bbox_format"] != "yxyx" || out["width"] != nil {
		t.Fatalf("not a compiled single-line layout: %s", r.Prompt)
	}
	item := out["items"].([]any)[0].(map[string]any)
	if mustJSON(item["bbox"]) != "[-240,160,-64,640]" || item["text"] != "一杯温暖\n\"MOSS\" 🪴" {
		t.Fatalf("compiled item: %v", item)
	}
	req.Prompt = r.Prompt
	if _, err := c.Enhance(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	user := mustJSON(f.last["messages"].([]any)[1])
	if !strings.Contains(user, "928,272,1408,448") || !strings.Contains(user, "moody-moss-v1") || !strings.Contains(user, `\"steps\":25`) {
		t.Fatalf("layout not deterministically restored for editing: %s", user)
	}
}

func TestMossEnhanceRejectsBadDraftsAndCanvasWithoutAffectingOtherTargets(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	req := Request{Settings: Settings{BaseURL: f.base(), Model: "text-model"}, Rules: "moss", Prompt: "fox"}
	for _, answer := range []string{"not JSON", `{"caption":"fox","extra":true}`, `{"caption":"one","caption":"two"}`, `{"caption":""}`} {
		f.answer = mustJSON(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": answer}}}})
		_, err := c.Enhance(context.Background(), req)
		var remote RemoteError
		if !errors.As(err, &remote) {
			t.Errorf("bad remote draft %q: %v", answer, err)
		}
	}
	f.last = nil
	req.Context = json.RawMessage(`{"width":1000,"height":1024}`)
	if _, err := c.Enhance(context.Background(), req); err == nil || f.last != nil {
		t.Fatalf("bad canvas reached LLM: %v", err)
	}
	f.answer = `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Plain text remains plain."}}]}`
	for _, target := range []string{"qwen", "krea", "h3", "h3-ref"} {
		req.Rules, req.Context = target, nil
		if r, err := c.Enhance(context.Background(), req); err != nil || r.Prompt != "Plain text remains plain." {
			t.Errorf("changed %s output: %+v %v", target, r, err)
		}
	}
}

func TestMossEnhancePreservesLiteralTagsInsideDraft(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	req := Request{Settings: Settings{BaseURL: f.base(), Model: "text-model"}, Rules: "moss", Prompt: "print literal markup"}
	for _, draft := range []string{
		`{"caption":"Print <think>hello</think>, <analysis>茶</analysis> and <reasoning>🪴</reasoning> exactly."}`,
		`{"width":1024,"height":1024,"bbox_coord_space":"abs","bbox_format":"xyxy","summary":{"caption":"Literal markup poster."},"items":[{"label":"text","caption":"Dark text.","text":"<think>hello</think> <analysis>茶</analysis> <reasoning>🪴</reasoning>","bbox":[64,64,960,256]}]}`,
	} {
		// Keep literal angle brackets in the inner JSON; marshaling it first masks the bug.
		f.answer = mustJSON(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": draft}}}})
		r, err := c.Enhance(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		for _, literal := range []string{"<think>hello</think>", "<analysis>茶</analysis>", "<reasoning>🪴</reasoning>"} {
			if !strings.Contains(r.Prompt, literal) {
				t.Errorf("literal %q lost: %s", literal, r.Prompt)
			}
		}
	}
}

func TestMossEnhanceLimitAppliesToCompiledPromptNotJSONEscaping(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	req := Request{Settings: Settings{BaseURL: f.base(), Model: "text-model"}, Rules: "moss", Prompt: strings.Repeat("狐", 16000)}
	caption := strings.Repeat("\"", 16000)
	f.answer = mossAnswer(map[string]any{"caption": caption})
	if r, err := c.Enhance(context.Background(), req); err != nil || r.Prompt != caption {
		t.Fatalf("valid escaped caption rejected: %v", err)
	}
	f.answer = mossAnswer(map[string]any{"caption": strings.Repeat("狐", 16001)})
	var remote RemoteError
	if _, err := c.Enhance(context.Background(), req); !errors.As(err, &remote) {
		t.Fatalf("overlong compiled prompt must be a remote failure: %v", err)
	}
}
