package enhancer

import (
	"context"
	"strings"
	"testing"
)

func TestH3ImageEnhanceTakesTheCaptionFromTheOfficialJSONAnswer(t *testing.T) {
	f := newLLM(t)
	c := NewClient(guardFor(f))
	req := Request{Settings: Settings{BaseURL: f.base(), Model: "text-model"}, Prompt: "a fox"}
	answer := func(content string) string {
		return mustJSON(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop",
			"message": map[string]any{"role": "assistant", "content": content}}}})
	}
	for _, tc := range []struct{ rules, content, want string }{
		{"h3image", `{"expanded_caption":"A red fox. The sign reads \"你好\".","aspect_ratio":"1:1"}`, `A red fox. The sign reads "你好".`},
		{"h3image-edit", "<think>plan</think>\n```json\n{\"expanded_caption\":\"The fox from <Picture 2> sits in <Picture 1>.\",\"target_aspect_ratio\":\"3:2\"}\n```", "The fox from <Picture 2> sits in <Picture 1>."},
		{"h3image", "A plain caption without JSON.", "A plain caption without JSON."},
		{"h3image", "Here is the result:\n{{\"expanded_caption\":\"A fox.\",\"aspect_ratio\":\"1:1\"}}", "A fox."},
	} {
		req.Rules, f.answer = tc.rules, answer(tc.content)
		if r, err := c.Enhance(context.Background(), req); err != nil || r.Prompt != tc.want {
			t.Errorf("%s %q: got %+v, %v", tc.rules, tc.content, r, err)
		}
	}
	for _, bad := range []string{`{"aspect_ratio":"1:1"}`, `{"expanded_caption":"  "}`, `{"expanded_caption":"cut off`,
		`{"expanded_caption":"` + strings.Repeat("x", 12001) + `"}`} {
		req.Rules, f.answer = "h3image", answer(bad)
		if r, err := c.Enhance(context.Background(), req); err == nil {
			t.Errorf("accepted %.40q as %.40q", bad, r.Prompt)
		}
	}
}

func TestH3ImageRuleSetsDescribeTheirTask(t *testing.T) {
	for name, marker := range map[string]string{"h3image": "Compose a new image", "h3image-edit": "Edit the first picture"} {
		rules, limit, err := RulesText(name)
		if err != nil || limit != 12000 || !strings.Contains(rules, marker) || !strings.Contains(rules, "integration notes") {
			t.Errorf("%s: limit %d, err %v, task or app notes missing: %t", name, limit, err, err == nil)
		}
	}
}
