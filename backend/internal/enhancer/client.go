package enhancer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	MaxImages      = 11
	maxResponse    = 1 << 20
	maxTokens      = 32768
	requestTimeout = 30 * time.Minute // reasoning models can be slow
)

//go:embed rules/*.txt rules/*.md
var rulesFS embed.FS

// ruleSets are the prompting guides per target; see rules/README.md for their sources.
var ruleSets = map[string]struct {
	files    []string
	maxChars int
}{
	"direction": {[]string{"direction.txt"}, 1000},
	"qwen":      {[]string{"shared.txt", "qwen.txt"}, 12000},
	"krea":      {[]string{"shared.txt", "krea-expansion.txt"}, 8000},
	"h3":        {[]string{"shared.txt", "h3-base.txt"}, 12000},
	"h3-ref":    {[]string{"shared.txt", "h3-base.txt", "h3-ref.txt"}, 12000},
	"moss":      {[]string{"shared.txt", "moss.txt"}, mossMaxPromptChars},
	// H3 Image uses JSON: see h3image.go.
	"h3image":      {[]string{"shared.txt", "h3image-t2i.txt", "h3image.txt"}, 12000},
	"h3image-edit": {[]string{"shared.txt", "h3image-edit.txt", "h3image.txt"}, 12000},
}

// RemoteError is a failure of the remote LLM (network, HTTP status or answer), not of the request.
type RemoteError struct{ Msg string }

func (e RemoteError) Error() string { return e.Msg }

func remote(format string, args ...any) error { return RemoteError{fmt.Sprintf(format, args...)} }

// CheckURL checks a base URL before it is saved (form and approved host; no network).
func (c *Client) CheckURL(raw string) error { return c.guard.CheckURL(raw) }

// RuleSetExists reports whether a manifest's "enhance" value names a known rule set.
func RuleSetExists(name string) bool { _, ok := ruleSets[name]; return ok }

// Image is one image for a multimodal model, as a data URL.
type Image struct {
	Label   string `json:"label"`
	Role    string `json:"role"`
	DataURL string `json:"-"`
}

type Request struct {
	Settings Settings
	Rules    string // rule set name
	Prompt   string
	Context  json.RawMessage // generation settings for the LLM to respect (mode, size, duration, ...)
	Images   []Image
}

type Result struct {
	Prompt      string `json:"prompt"`
	Model       string `json:"model"`
	RulesSHA256 string `json:"rules_sha256"`
}

type Model struct {
	ID     string   `json:"id"`
	Vision *bool    `json:"vision"` // nil: unknown
	Labels []string `json:"labels"`
}

type Client struct {
	guard *Guard
	http  *http.Client
}

func NewClient(g *Guard) *Client {
	// Time limits come from the request context: one deadline per Models or Enhance call.
	transport := &http.Transport{Proxy: nil, DialContext: g.dial}
	return &Client{guard: g, http: &http.Client{
		Transport:     transport,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}}
}

func (c *Client) call(ctx context.Context, s Settings, method, path string, body any, out any) error {
	if err := c.guard.CheckURL(s.BaseURL); err != nil {
		return err
	}
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(data)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimSuffix(s.BaseURL, "/")+path, reader)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	if s.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+s.APIKey)
	}
	res, err := c.http.Do(req)
	if err != nil {
		return remote("remote LLM: %v", err)
	}
	defer res.Body.Close()
	data, err := io.ReadAll(io.LimitReader(res.Body, maxResponse+1))
	switch {
	case err != nil:
		return remote("remote LLM: %v", err)
	case len(data) > maxResponse:
		return remote("remote LLM answer is too large")
	case res.StatusCode/100 != 2:
		return remote("remote LLM answered HTTP %d", res.StatusCode) // redirects end here too
	}
	if err := json.Unmarshal(data, out); err != nil {
		return remote("remote LLM answer is not JSON")
	}
	return nil
}

var nonChat = regexp.MustCompile(`(?:^|[/_.-])(?:embed(?:ding)?s?|rerank(?:er)?|whisper|dall-e|gpt-image|sora|flux|stable-diffusion|sdxl|tts)(?:$|[/_.-])`)

// Models lists the chat models of the remote server, with what is known about vision.
func (c *Client) Models(ctx context.Context, s Settings) ([]Model, error) {
	ctx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	return c.models(ctx, s)
}

func (c *Client) models(ctx context.Context, s Settings) ([]Model, error) {
	var raw struct {
		Data []struct {
			ID         string   `json:"id"`
			Labels     []string `json:"labels"`
			Downloaded *bool    `json:"downloaded"`
		} `json:"data"`
	}
	if err := c.call(ctx, s, http.MethodGet, "/models", nil, &raw); err != nil {
		return nil, err
	}
	skip := map[string]bool{"embedding": true, "embeddings": true, "reranking": true, "reranker": true, "image": true,
		"image-generation": true, "diffusion": true, "audio": true, "tts": true, "asr": true, "transcription": true}
	out := []Model{}
	for _, m := range raw.Data {
		if !ValidModel(m.ID) || (m.Downloaded != nil && !*m.Downloaded) || nonChat.MatchString(strings.ToLower(m.ID)) {
			continue
		}
		var vision *bool
		chat := true
		for _, l := range m.Labels {
			switch l = strings.ToLower(l); {
			case skip[l]:
				chat = false
			case l == "vision" || l == "multimodal" || l == "vlm":
				yes := true
				vision = &yes
			case vision == nil && (l == "llm" || l == "text" || l == "text-only" || l == "chat" || l == "reasoning"):
				no := false
				vision = &no
			}
		}
		if chat {
			out = append(out, Model{ID: m.ID, Vision: vision, Labels: m.Labels})
		}
	}
	return out, nil
}

func RulesText(name string) (string, int, error) {
	set, ok := ruleSets[name]
	if !ok {
		return "", 0, fmt.Errorf("unknown rule set %q", name)
	}
	parts := make([]string, len(set.files))
	for i, f := range set.files {
		data, err := rulesFS.ReadFile("rules/" + f)
		if err != nil {
			return "", 0, err
		}
		parts[i] = string(data)
	}
	return strings.Join(parts, "\n\n"), set.maxChars, nil
}

// Enhance asks the remote model for a better prompt.
func (c *Client) Enhance(ctx context.Context, r Request) (Result, error) {
	ctx, cancel := context.WithTimeout(ctx, requestTimeout) // one deadline for the model check and the chat
	defer cancel()
	rules, maxChars, err := RulesText(r.Rules)
	if err != nil {
		return Result{}, err
	}
	if strings.TrimSpace(r.Prompt) == "" || utf8.RuneCountInString(r.Prompt) > maxChars {
		return Result{}, fmt.Errorf("the prompt must have 1 to %d characters", maxChars)
	}
	if r.Rules == "moss" {
		r.Prompt, r.Context, err = prepareMoss(r.Prompt, r.Context)
		if err != nil {
			return Result{}, err
		}
	}
	if !ValidModel(r.Settings.Model) {
		return Result{}, errors.New("choose a model in the settings first")
	}
	if len(r.Images) > MaxImages {
		return Result{}, fmt.Errorf("at most %d images", MaxImages)
	}
	if len(r.Images) > 0 {
		if err := c.checkVision(ctx, r.Settings); err != nil {
			return Result{}, err
		}
	}
	settings := r.Context
	if len(settings) == 0 {
		settings = json.RawMessage(`{}`)
	}
	text := "Generation context (descriptive only; do not change settings):\n" + string(settings) +
		fmt.Sprintf("\nCharacter limit: %d\nOriginal prompt:\n%s", maxChars, r.Prompt)
	content := []any{map[string]any{"type": "text", "text": text}}
	for i, img := range r.Images {
		label, _ := json.Marshal(img)
		content = append(content,
			map[string]any{"type": "text", "text": fmt.Sprintf("Image %d: %s", i+1, label)},
			map[string]any{"type": "image_url", "image_url": map[string]string{"url": img.DataURL}})
	}
	payload := map[string]any{"model": r.Settings.Model, "stream": false, "max_tokens": maxTokens,
		"messages": []any{map[string]any{"role": "system", "content": rules}, map[string]any{"role": "user", "content": content}}}
	var answer chatAnswer
	if err := c.call(ctx, r.Settings, http.MethodPost, "/chat/completions", payload, &answer); err != nil {
		return Result{}, err
	}
	var prompt string
	if r.Rules == "moss" {
		// JSON strings may contain literal reasoning tags. Validate the draft without
		// prose cleanup; the transport bounds its size and the compiler bounds output.
		prompt, err = answer.rawText()
	} else if strings.HasPrefix(r.Rules, "h3image") {
		// The JSON wrapper can be longer than the prompt limit; the caption is checked after unwrapping.
		if prompt, err = answer.text(maxResponse); err == nil {
			prompt, err = h3ImageCaption(prompt, maxChars)
		}
	} else {
		prompt, err = answer.text(maxChars)
	}
	if err != nil {
		return Result{}, err
	}
	if r.Rules == "moss" {
		prompt, err = compileMoss(prompt, r.Context)
		if err != nil {
			return Result{}, remote("remote LLM returned an invalid MOSS draft: %v", err)
		}
	}
	sum := sha256.Sum256([]byte(rules))
	return Result{Prompt: prompt, Model: r.Settings.Model, RulesSHA256: hex.EncodeToString(sum[:])}, nil
}

type chatAnswer struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Role         string          `json:"role"`
			Content      json.RawMessage `json:"content"`
			Refusal      json.RawMessage `json:"refusal"`
			ToolCalls    json.RawMessage `json:"tool_calls"`
			FunctionCall json.RawMessage `json:"function_call"`
		} `json:"message"`
	} `json:"choices"`
}

var (
	hidden     = regexp.MustCompile(`(?is)<(think|analysis|reasoning)>.*?</(?:think|analysis|reasoning)>`)
	hiddenTags = regexp.MustCompile(`(?i)</?(think|analysis|reasoning)\b`)
)

// text returns the visible prose answer, removing reasoning before enforcing its limit.
func (a chatAnswer) text(maxChars int) (string, error) {
	content, err := a.rawText()
	if err != nil {
		return "", err
	}
	content = strings.TrimSpace(hidden.ReplaceAllString(content, ""))
	if content == "" || utf8.RuneCountInString(content) > maxChars || hiddenTags.MatchString(content) {
		return "", remote("the remote answer is malformed, refused, empty or over the prompt limit")
	}
	return content, nil
}

// rawText validates the chat envelope without modifying machine-readable content.
func (a chatAnswer) rawText() (string, error) {
	malformed := remote("the remote answer is malformed, refused, empty or over the prompt limit")
	if len(a.Choices) != 1 {
		return "", malformed
	}
	choice := a.Choices[0]
	if choice.FinishReason == "length" {
		return "", remote("the remote model reached its token limit before it finished; nothing was applied. Try a model with more output capacity")
	}
	m := choice.Message
	if choice.FinishReason != "stop" || m.Role != "assistant" || present(m.Refusal) || present(m.ToolCalls) || present(m.FunctionCall) {
		return "", malformed
	}
	var content string
	if err := json.Unmarshal(m.Content, &content); err != nil {
		var parts []struct{ Type, Text string }
		if json.Unmarshal(m.Content, &parts) != nil {
			return "", malformed
		}
		texts := make([]string, 0, len(parts))
		for _, p := range parts {
			if p.Type != "text" {
				return "", malformed
			}
			texts = append(texts, p.Text)
		}
		content = strings.Join(texts, "\n")
	}
	return content, nil
}

// present reports a JSON value other than null, false, "", [] or {} (servers send empty defaults).
func present(raw json.RawMessage) bool {
	switch strings.TrimSpace(string(raw)) {
	case "", "null", "false", `""`, "[]", "{}":
		return false
	}
	return true
}
