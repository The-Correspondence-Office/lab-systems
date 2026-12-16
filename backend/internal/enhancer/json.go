// SPDX-License-Identifier: Apache-2.0
// Shared strict JSON decoder extracted from the modified OpenMOSS compiler port;
// see moss.go and rules/README.md for attribution.
package enhancer

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"
)

// Decode once with exact number tokens and duplicate-key detection at every
// depth. A small nesting bound prevents arbitrary JSON from exhausting stacks;
// the actual layout schema is flat. Unknown context keys remain lossless.
func strictJSONObject(raw string) (map[string]any, error) {
	if !utf8.ValidString(raw) {
		return nil, fmt.Errorf("draft JSON must be valid UTF-8")
	}
	decoder := json.NewDecoder(strings.NewReader(raw))
	decoder.UseNumber()
	value, err := strictJSONValue(decoder, 0)
	if err != nil {
		return nil, fmt.Errorf("draft JSON: %w", err)
	}
	if _, err := decoder.Token(); err != io.EOF {
		return nil, fmt.Errorf("draft JSON must contain exactly one object")
	}
	object, ok := value.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("draft JSON must be an object")
	}
	return object, nil
}

func strictJSONValue(decoder *json.Decoder, depth int) (any, error) {
	if depth > 64 {
		return nil, fmt.Errorf("JSON nesting exceeds 64 levels")
	}
	token, err := decoder.Token()
	if err != nil {
		return nil, err
	}
	switch token {
	case json.Delim('{'):
		object := map[string]any{}
		for decoder.More() {
			key, err := decoder.Token()
			if err != nil {
				return nil, err
			}
			name, ok := key.(string)
			if !ok {
				return nil, fmt.Errorf("JSON object key must be a string")
			}
			if _, exists := object[name]; exists {
				return nil, fmt.Errorf("duplicate JSON key %q", name)
			}
			value, err := strictJSONValue(decoder, depth+1)
			if err != nil {
				return nil, err
			}
			object[name] = value
		}
		_, err := decoder.Token() // Decoder verifies the closing delimiter.
		return object, err
	case json.Delim('['):
		array := []any{}
		for decoder.More() {
			value, err := strictJSONValue(decoder, depth+1)
			if err != nil {
				return nil, err
			}
			array = append(array, value)
		}
		_, err := decoder.Token()
		return array, err
	default:
		return token, nil
	}
}
