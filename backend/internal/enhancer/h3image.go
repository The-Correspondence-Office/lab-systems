package enhancer

import (
	"encoding/json"
	"strings"
	"unicode/utf8"
)

// h3ImageCaption takes the caption out of the JSON object that the official MiniMax-H3-Image-PE
// instructions ask for, also with text or a code fence around it. The ratio field is ignored: the
// canvas is the user's. An answer without that object is a plain caption and stays as it is.
func h3ImageCaption(content string, maxChars int) (string, error) {
	caption := strings.TrimSpace(content)
	if strings.Contains(caption, `"expanded_caption"`) || strings.HasPrefix(caption, "{") {
		start, end := strings.Index(caption, "{"), strings.LastIndex(caption, "}")
		if start < 0 || end < start {
			return "", remote("remote LLM returned an invalid H3 Image draft")
		}
		object := caption[start : end+1]
		if strings.HasPrefix(object, "{{") && strings.HasSuffix(object, "}}") {
			object = object[1 : len(object)-1] // the template's doubled braces, copied literally
		}
		var draft struct {
			Caption string `json:"expanded_caption"`
		}
		if err := json.Unmarshal([]byte(object), &draft); err != nil {
			return "", remote("remote LLM returned an invalid H3 Image draft: %v", err)
		}
		caption = strings.TrimSpace(draft.Caption)
	}
	if caption == "" || utf8.RuneCountInString(caption) > maxChars {
		return "", remote("the remote answer is empty or over the prompt limit")
	}
	return caption, nil
}
