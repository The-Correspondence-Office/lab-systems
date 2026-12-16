// SPDX-License-Identifier: Apache-2.0
// Modified Go port of OpenMOSS/MOSS-Image's
// skills/moss-image-prompt-enhancer/scripts/compile_prompt.py,
// upstream revision 52b87fca23acedc399d062d593bec388aee9926a.
// Local changes add canvas-context validation, editable input normalization,
// bounded JSON nesting and Unicode output limits. See rules/README.md for
// upstream attribution and the accompanying Apache-2.0 license.
package enhancer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

const mossMaxPromptChars = 16000

// prepareMoss preserves plain prompts, unwraps JSON captions verbatim, and
// normalizes validated layouts to editable abs/xyxy pixel drafts. Compiled
// integer abs_centralized/yxyx boxes are inverted using the context canvas;
// existing absolute drafts must already match that canvas (never rescaled).
// The returned context is independent of the caller's bytes. Its missing
// dimensions default individually to 1024; all other generation keys survive.
func prepareMoss(prompt string, context json.RawMessage) (string, json.RawMessage, error) {
	settings, width, height, err := mossContext(context)
	if err != nil {
		return "", nil, err
	}
	if strings.HasPrefix(strings.TrimSpace(prompt), "{") {
		prompt, err = mossPrompt(prompt, width, height, true)
		if err != nil {
			return "", nil, err
		}
	}
	normalized, err := mossJSONText(settings)
	if err != nil {
		return "", nil, err
	}
	return prompt, json.RawMessage(normalized), nil
}

// compileMoss accepts ONLY a JSON caption or absolute-pixel layout draft from
// the remote model. The limit applies to the compiled Unicode prompt, not raw
// JSON/escaping overhead. Errors are ordinary errors; the caller classifies
// input failures versus remote failures. Transport/context byte limits belong
// to the outer API, not this pure compiler.
func compileMoss(answer string, context json.RawMessage) (string, error) {
	_, width, height, err := mossContext(context)
	if err != nil {
		return "", err
	}
	prompt, err := mossPrompt(answer, width, height, false)
	if err != nil {
		return "", err
	}
	if utf8.RuneCountInString(prompt) > mossMaxPromptChars {
		return "", fmt.Errorf("MOSS compiled prompt exceeds %d Unicode characters", mossMaxPromptChars)
	}
	return prompt, nil
}

func mossContext(raw json.RawMessage) (map[string]any, int, int, error) {
	settings := map[string]any{}
	if len(bytes.TrimSpace(raw)) != 0 {
		var err error
		settings, err = strictJSONObject(string(raw))
		if err != nil {
			return nil, 0, 0, fmt.Errorf("MOSS context: %w", err)
		}
	}
	dimensions := [2]int{}
	for i, name := range []string{"width", "height"} {
		value, present := settings[name]
		if !present {
			value = json.Number("1024")
		}
		n, err := mossDimension(value, "context."+name)
		if err != nil {
			return nil, 0, 0, err
		}
		settings[name], dimensions[i] = n, n
	}
	return settings, dimensions[0], dimensions[1], nil
}

func mossDimension(value any, location string) (int, error) {
	if number, ok := value.(json.Number); ok {
		if n, err := number.Int64(); err == nil && n >= 512 && n <= 2048 && n%16 == 0 {
			return int(n), nil
		}
	}
	return 0, fmt.Errorf("%s must be an integer multiple of 16 in 512..2048", location)
}

func mossFields(value any, allowed, required, location string) (map[string]any, error) {
	object, ok := value.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%s must be an object", location)
	}
	for key := range object {
		if !slices.Contains(strings.Fields(allowed), key) {
			return nil, fmt.Errorf("%s: unknown field %q", location, key)
		}
	}
	for _, key := range strings.Fields(required) {
		if _, ok := object[key]; !ok {
			return nil, fmt.Errorf("%s: missing field %q", location, key)
		}
	}
	return object, nil
}

func mossText(value any, location string) error {
	text, ok := value.(string)
	if !ok || strings.TrimSpace(text) == "" {
		return fmt.Errorf("%s must be nonempty text", location)
	}
	return nil
}

func mossStringArrays(object map[string]any, keys, location string) error {
	for _, key := range strings.Fields(keys) {
		if value, present := object[key]; present {
			array, ok := value.([]any)
			if !ok {
				return fmt.Errorf("%s.%s must be an array", location, key)
			}
			for i, value := range array {
				if err := mossText(value, fmt.Sprintf("%s.%s[%d]", location, key, i)); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func mossPrompt(raw string, width, height int, editing bool) (string, error) {
	root, err := strictJSONObject(raw)
	if err != nil {
		return "", err
	}
	if caption, present := root["caption"]; present {
		if _, err := mossFields(root, "caption", "caption", "Caption draft"); err != nil {
			return "", err
		}
		if err := mossText(caption, "caption"); err != nil {
			return "", err
		}
		return caption.(string), nil
	}

	centered := root["bbox_coord_space"] == "abs_centralized"
	if centered && !editing {
		return "", fmt.Errorf("MOSS layout answers must use abs/xyxy pixel drafts, not centered boxes")
	}
	fields := "summary items bbox_coord_space bbox_format"
	space, format := "abs_centralized", "yxyx"
	if !centered {
		fields += " width height"
		space, format = "abs", "xyxy"
	}
	if _, err := mossFields(root, fields, fields, "Layout"); err != nil {
		return "", err
	}
	if root["bbox_coord_space"] != space || root["bbox_format"] != format {
		return "", fmt.Errorf("MOSS layout must use %s/%s coordinates", space, format)
	}
	if !centered {
		w, err := mossDimension(root["width"], "width")
		if err != nil {
			return "", err
		}
		h, err := mossDimension(root["height"], "height")
		if err != nil {
			return "", err
		}
		if w != width || h != height {
			return "", fmt.Errorf("MOSS layout canvas %dx%d does not match context %dx%d; no rescaling", w, h, width, height)
		}
	}
	summary, err := mossFields(root["summary"], "caption meta canvas palette", "caption", "summary")
	if err != nil {
		return "", err
	}
	if err := mossText(summary["caption"], "summary.caption"); err != nil {
		return "", err
	}
	if canvas, present := summary["canvas"]; present {
		if canvas != "single" && canvas != "multi_panel" && canvas != "collage" {
			return "", fmt.Errorf("summary.canvas must be single, multi_panel or collage")
		}
	}
	if err := mossStringArrays(summary, "meta palette", "summary"); err != nil {
		return "", err
	}
	items, ok := root["items"].([]any)
	if !ok || len(items) == 0 {
		return "", fmt.Errorf("items must be a nonempty flat array")
	}
	for i, value := range items {
		location := fmt.Sprintf("items[%d]", i)
		item, err := mossFields(value, "label caption bbox text tags palette", "label caption bbox", location)
		if err != nil {
			return "", err
		}
		label := item["label"]
		if label != "object" && label != "character" && label != "text" {
			return "", fmt.Errorf("%s.label must be object, character or text", location)
		}
		if err := mossText(item["caption"], location+".caption"); err != nil {
			return "", err
		}
		if text, present := item["text"]; present || label == "text" {
			if err := mossText(text, location+".text"); err != nil {
				return "", err
			}
		}
		if err := mossStringArrays(item, "tags palette", location); err != nil {
			return "", err
		}
		absolute, compiled, err := mossBox(item["bbox"], width, height, centered)
		if err != nil {
			return "", fmt.Errorf("%s.bbox: %w", location, err)
		}
		if editing {
			item["bbox"] = absolute
		} else {
			item["bbox"] = compiled
		}
	}
	if editing {
		root["width"], root["height"] = width, height
		root["bbox_coord_space"], root["bbox_format"] = "abs", "xyxy"
	} else {
		delete(root, "width")
		delete(root, "height")
		root["bbox_coord_space"], root["bbox_format"] = "abs_centralized", "yxyx"
	}
	return mossJSONText(root)
}

func mossBox(value any, width, height int, centered bool) ([4]float64, [4]int, error) {
	var box [4]float64
	var compiled [4]int
	array, ok := value.([]any)
	if !ok || len(array) != 4 {
		return box, compiled, fmt.Errorf("must contain four finite numbers")
	}
	for i, value := range array {
		number, ok := value.(json.Number)
		if !ok {
			return box, compiled, fmt.Errorf("must contain four finite numbers")
		}
		n, err := number.Float64()
		if err != nil || math.IsNaN(n) || math.IsInf(n, 0) {
			return box, compiled, fmt.Errorf("must contain four finite numbers")
		}
		if centered && n != math.Trunc(n) {
			return box, compiled, fmt.Errorf("compiled centered boxes must contain integer pixel edges")
		}
		box[i] = n
	}
	if centered {
		box = [4]float64{box[1] + float64(width/2), box[0] + float64(height/2), box[3] + float64(width/2), box[2] + float64(height/2)}
	}
	if !(0 <= box[0] && box[0] < box[2] && box[2] <= float64(width) &&
		0 <= box[1] && box[1] < box[3] && box[3] <= float64(height)) {
		return box, compiled, fmt.Errorf("must have positive area within the %dx%d canvas", width, height)
	}
	// FormatFloat rounds the actual binary float to nine decimal places, as
	// Python round(value, 9) does. Multiplying by 1e9 and rounding introduces
	// double-rounding errors at binary ties (e.g. 1.0000000005).
	round9 := func(n float64) float64 {
		rounded, _ := strconv.ParseFloat(strconv.FormatFloat(n, 'f', 9, 64), 64)
		return rounded
	}
	compiled = [4]int{
		int(math.Floor(round9(box[1]))) - height/2,
		int(math.Floor(round9(box[0]))) - width/2,
		int(math.Ceil(round9(box[3]))) - height/2,
		int(math.Ceil(round9(box[2]))) - width/2,
	}
	if compiled[0] >= compiled[2] || compiled[1] >= compiled[3] {
		return box, compiled, fmt.Errorf("too small at export precision")
	}
	return box, compiled, nil
}

func mossJSONText(value any) (string, error) {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return "", err
	}
	return strings.TrimSuffix(buffer.String(), "\n"), nil
}
