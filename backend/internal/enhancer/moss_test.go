// Tests for the modified Go port of OpenMOSS/MOSS-Image's Apache-2.0 compiler,
// revision 52b87fca23acedc399d062d593bec388aee9926a. See rules/README.md.
package enhancer

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

// From the pinned upstream references/layout.md; literal text also exercises
// quotes, Unicode and intended line breaks without changing the example boxes.
const mossCupDraft = `{
  "width":1536,"height":1024,"bbox_coord_space":"abs","bbox_format":"xyxy",
  "summary":{
    "meta":["product campaign","studio photography"],"canvas":"single",
    "caption":"A warm studio campaign for a handmade ceramic cup, with an ivory backdrop, soft side lighting and restrained dark-green typography. Keep the ceramic texture tactile and the composition calm."
  },
  "items":[
    {"label":"object","caption":"An ivory ceramic cup with a rounded handle, fine speckled glaze and a soft contact shadow, photographed at a three-quarter angle.","bbox":[176,224,800,864]},
    {"label":"text","caption":"Large dark-green Chinese title in crisp, moderately heavy lettering, with generous spacing and no backing panel.","text":"把日常，过成诗。","bbox":[928,272,1408,448]},
    {"label":"text","caption":"Smaller dark-green Chinese supporting copy, comfortably legible on two lines.","text":"一杯温暖\n一刻从容 — \"陶瓷\" ☕","bbox":[928,512,1376,656],"tags":["lettering"],"palette":["dark green"]}
  ]
}`

var mossCupContext = json.RawMessage(`{"width":1536,"height":1024}`)

func mossTestObject(t *testing.T, raw string) map[string]any {
	t.Helper()
	var v map[string]any
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func mossTestJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func mossTestItem(v map[string]any, index int) map[string]any {
	return v["items"].([]any)[index].(map[string]any)
}

func TestMossCompileUpstreamCup(t *testing.T) {
	got, err := compileMoss(mossCupDraft, mossCupContext)
	if err != nil {
		t.Fatal(err)
	}
	if strings.ContainsAny(got, "\r\n") || !strings.Contains(got, "把日常，过成诗。") {
		t.Fatalf("not compact Unicode JSON: %q", got)
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, []byte(got)); err != nil || compact.String() != got {
		t.Fatalf("not compact JSON: %v", err)
	}
	want := mossTestObject(t, mossCupDraft)
	delete(want, "width")
	delete(want, "height")
	want["bbox_coord_space"], want["bbox_format"] = "abs_centralized", "yxyx"
	for i, box := range [][4]int{{-288, -592, 352, 32}, {-240, 160, -64, 640}, {0, 160, 144, 608}} {
		mossTestItem(want, i)["bbox"] = box
	}
	if !reflect.DeepEqual(mossTestObject(t, got), mossTestObject(t, mossTestJSON(t, want))) {
		t.Fatalf("compiled layout changed content or geometry:\n%s", got)
	}
	// Repeatability is about local arithmetic/serialization, not LLM creativity.
	if again, err := compileMoss(mossCupDraft, mossCupContext); err != nil || again != got {
		t.Fatalf("local compiler is not repeatable: %v", err)
	}
}

func TestMossCompileFractionalAndPrecision(t *testing.T) {
	for _, tc := range []struct {
		name, box, context string
		width, height      int
		want               [4]int
	}{
		{"portrait", `[10.2,20.8,100.01,1200.4]`, `{"width":512,"height":1536}`, 512, 1536, [4]int{-748, -246, 433, -155}},
		{"round before enclosure", `[1.0000000001,2.9999999999,3.0000000001,4.9999999999]`, `{}`, 1024, 1024, [4]int{-509, -511, -507, -509}},
		{"binary tie rounds up", `[0,0,1.0000000005,1.0000000005]`, `{}`, 1024, 1024, [4]int{-512, -512, -510, -510}},
		{"binary tie rounds down", `[0,0,0.9999999995,0.9999999995]`, `{}`, 1024, 1024, [4]int{-512, -512, -511, -511}},
		{"full canvas", `[0,0,2048,512]`, `{"width":2048,"height":512}`, 2048, 512, [4]int{-256, -1024, 256, 1024}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			draft := mossTestObject(t, mossCupDraft)
			draft["width"], draft["height"] = tc.width, tc.height
			item := mossTestItem(draft, 0)
			var box any
			if err := json.Unmarshal([]byte(tc.box), &box); err != nil {
				t.Fatal(err)
			}
			item["bbox"] = box
			draft["items"] = []any{item}
			got, err := compileMoss(mossTestJSON(t, draft), json.RawMessage(tc.context))
			if err != nil {
				t.Fatal(err)
			}
			want := mossTestObject(t, `{"bbox":`+mossTestJSON(t, tc.want)+`}`)["bbox"]
			if box := mossTestItem(mossTestObject(t, got), 0)["bbox"]; !reflect.DeepEqual(box, want) {
				t.Fatalf("bbox %v, want %v", box, want)
			}
		})
	}
}

func TestMossPrepareContext(t *testing.T) {
	for _, tc := range []struct {
		name, context, want string
	}{
		{"missing", "", `{"width":1024,"height":1024}`},
		{"empty object", `{}`, `{"width":1024,"height":1024}`},
		{"one dimension", `{"width":512}`, `{"width":512,"height":1024}`},
		{"other dimension", `{"height":2048}`, `{"width":1024,"height":2048}`},
		{"retain settings", `{"width":1536,"height":1024,"mode":"t2i","seed":9007199254740993,"extra":{"enabled":true,"list":[null,"x"]}}`, `{"width":1536,"height":1024,"mode":"t2i","seed":9007199254740993,"extra":{"enabled":true,"list":[null,"x"]}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := json.RawMessage(tc.context)
			before := bytes.Clone(input)
			const plain = "  A cup, \"蓝色\".\nDo not trim.  "
			prompt, context, err := prepareMoss(plain, input)
			if err != nil || prompt != plain {
				t.Fatalf("plain input changed: %q, %v", prompt, err)
			}
			var want, got bytes.Buffer
			json.Compact(&want, []byte(tc.want))
			json.Compact(&got, context)
			if !reflect.DeepEqual(mossTestObject(t, got.String()), mossTestObject(t, want.String())) || (strings.Contains(tc.want, "9007199254740993") && !strings.Contains(got.String(), "9007199254740993")) {
				t.Fatalf("context %s, want %s", context, tc.want)
			}
			if !bytes.Equal(input, before) {
				t.Fatal("mutated caller context")
			}
			if len(context) > 0 {
				context[0] = '!'
			}
			if !bytes.Equal(input, before) {
				t.Fatal("returned context aliases caller data")
			}
		})
	}
}

func TestMossInvalidContext(t *testing.T) {
	for _, context := range []string{
		`null`, `[]`, `"x"`, `1`, `{`, `{} {}`, `{"width":null}`, `{"width":"1024"}`,
		`{"width":true}`, `{"width":1024.0}`, `{"width":1.024e3}`, `{"width":511}`,
		`{"width":513}`, `{"width":2064}`, `{"height":0}`, `{"height":-512}`,
		`{"height":1000000000000000000000000}`, `{"width":1024,"width":1024}`,
		`{"extra":{"x":1,"x":2}}`, `{"height":NaN}`, `{"height":Infinity}`,
	} {
		t.Run(context, func(t *testing.T) {
			if _, _, err := prepareMoss("cup", json.RawMessage(context)); err == nil {
				t.Fatal("prepare accepted invalid context")
			}
			if _, err := compileMoss(`{"caption":"cup"}`, json.RawMessage(context)); err == nil {
				t.Fatal("compile accepted invalid context")
			}
		})
	}
}

func TestMossCaptionEditingAndCompilation(t *testing.T) {
	const caption = "  A cup marked \"陶瓷\" & <coffee>.\n☕  "
	draft := mossTestJSON(t, map[string]string{"caption": caption})
	got, _, err := prepareMoss(" \n"+draft, nil)
	if err != nil || got != caption {
		t.Fatalf("caption drafts must unwrap for editing: %q, %v", got, err)
	}
	got, err = compileMoss(draft, nil)
	if err != nil || got != caption {
		t.Fatalf("caption must compile verbatim: %q, %v", got, err)
	}
	for _, draft := range []string{
		`{`, `{not JSON}`, `{} trailing`, `{} {}`, `{"unknown":"schema"}`, `{"Caption":"cup"}`,
		`{"caption":""}`, `{"caption":" \n\t"}`, `{"caption":null}`, `{"caption":3}`,
		`{"caption":"cup","extra":true}`, `{"caption":"cup","caption":"cup"}`,
		`{"caption":"cup","\u0063aption":"other"}`, `{"caption":"cup","items":[]}`,
	} {
		t.Run(draft, func(t *testing.T) {
			if _, _, err := prepareMoss(" \n"+draft, nil); err == nil {
				t.Fatal("prepare accepted invalid structured input")
			}
			if _, err := compileMoss(draft, nil); err == nil {
				t.Fatal("compile accepted invalid draft")
			}
		})
	}
	for _, draft := range []string{"a plain remote answer", "```json\n{\"caption\":\"cup\"}\n```", `[]`, `null`, `"cup"`, ""} {
		if _, err := compileMoss(draft, nil); err == nil {
			t.Errorf("compile accepted non-object answer %q", draft)
		}
	}
}

func TestMossInvalidLayouts(t *testing.T) {
	for _, tc := range []struct {
		name string
		edit func(map[string]any)
	}{
		{"unknown root", func(v map[string]any) { v["elements"] = []any{} }},
		{"missing root", func(v map[string]any) { delete(v, "summary") }},
		{"wrong canvas", func(v map[string]any) { v["width"] = 1024 }},
		{"wrong height", func(v map[string]any) { v["height"] = 512 }},
		{"dimension string", func(v map[string]any) { v["width"] = "1536" }},
		{"wrong format", func(v map[string]any) { v["bbox_format"] = "yxyx" }},
		{"wrong space", func(v map[string]any) { v["bbox_coord_space"] = "relative" }},
		{"summary null", func(v map[string]any) { v["summary"] = nil }},
		{"summary unknown", func(v map[string]any) { v["summary"].(map[string]any)["notes"] = "no" }},
		{"summary caption missing", func(v map[string]any) { delete(v["summary"].(map[string]any), "caption") }},
		{"summary caption blank", func(v map[string]any) { v["summary"].(map[string]any)["caption"] = "\u2003" }},
		{"summary canvas invalid", func(v map[string]any) { v["summary"].(map[string]any)["canvas"] = "poster" }},
		{"summary meta null", func(v map[string]any) { v["summary"].(map[string]any)["meta"] = nil }},
		{"summary palette invalid", func(v map[string]any) { v["summary"].(map[string]any)["palette"] = []any{7} }},
		{"items empty", func(v map[string]any) { v["items"] = []any{} }},
		{"items null", func(v map[string]any) { v["items"] = nil }},
		{"items object", func(v map[string]any) { v["items"] = map[string]any{} }},
		{"nested item", func(v map[string]any) { v["items"] = []any{v["items"]} }},
		{"item null", func(v map[string]any) { v["items"] = []any{nil} }},
		{"item children", func(v map[string]any) { mossTestItem(v, 0)["children"] = []any{} }},
		{"item parent", func(v map[string]any) { mossTestItem(v, 0)["parent"] = "cup" }},
		{"item id", func(v map[string]any) { mossTestItem(v, 0)["id"] = "cup" }},
		{"item missing label", func(v map[string]any) { delete(mossTestItem(v, 0), "label") }},
		{"item wrong label", func(v map[string]any) { mossTestItem(v, 0)["label"] = "group" }},
		{"item nonstring label", func(v map[string]any) { mossTestItem(v, 0)["label"] = []any{"object"} }},
		{"item caption null", func(v map[string]any) { mossTestItem(v, 0)["caption"] = nil }},
		{"literal text missing", func(v map[string]any) { delete(mossTestItem(v, 1), "text") }},
		{"literal text blank", func(v map[string]any) { mossTestItem(v, 1)["text"] = "\n" }},
		{"optional text null", func(v map[string]any) { mossTestItem(v, 0)["text"] = nil }},
		{"tags string", func(v map[string]any) { mossTestItem(v, 0)["tags"] = "red" }},
		{"tags empty string", func(v map[string]any) { mossTestItem(v, 0)["tags"] = []any{""} }},
		{"palette nested", func(v map[string]any) { mossTestItem(v, 0)["palette"] = []any{[]any{"red"}} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := mossTestObject(t, mossCupDraft)
			tc.edit(v)
			draft := mossTestJSON(t, v)
			if _, err := compileMoss(draft, mossCupContext); err == nil {
				t.Fatal("compiled invalid layout")
			}
			if _, _, err := prepareMoss(draft, mossCupContext); err == nil {
				t.Fatal("sent invalid existing layout for LLM repair")
			}
		})
	}
	for _, box := range []string{
		`null`, `{}`, `[]`, `[1,2,3]`, `[1,2,3,4,5]`, `[true,0,2,2]`, `["0",0,2,2]`,
		`[null,0,2,2]`, `[-1,0,2,2]`, `[0,-1,2,2]`, `[0,0,1537,2]`, `[0,0,2,1025]`,
		`[2,0,1,2]`, `[0,2,2,1]`, `[0,0,0,2]`, `[0,0,2,0]`,
		`[1,1,1.0000000001,1.0000000001]`, `[0,0,1e400,1]`, `[0,0,NaN,1]`, `[0,0,Infinity,1]`,
	} {
		t.Run("box "+box, func(t *testing.T) {
			draft := strings.Replace(mossCupDraft, `[176,224,800,864]`, box, 1)
			if _, err := compileMoss(draft, mossCupContext); err == nil {
				t.Fatal("compiled invalid box")
			}
			if _, _, err := prepareMoss(draft, mossCupContext); err == nil {
				t.Fatal("accepted invalid existing box")
			}
		})
	}
	for _, draft := range []string{
		strings.Replace(mossCupDraft, `"width":1536`, `"width":1536,"width":1536`, 1),
		strings.Replace(mossCupDraft, `"canvas":"single"`, `"canvas":"single","canvas":"single"`, 1),
		strings.Replace(mossCupDraft, `"label":"object"`, `"label":"object","label":"character"`, 1),
		strings.Replace(mossCupDraft, `"label":"object"`, `"label":"object","extra":{"x":1,"x":2}`, 1),
		strings.Replace(mossCupDraft, `"width":1536`, `"width":1536.0`, 1),
	} {
		if _, err := compileMoss(draft, mossCupContext); err == nil {
			t.Errorf("compiled duplicated or noninteger draft: %s", draft)
		}
		if _, _, err := prepareMoss(draft, mossCupContext); err == nil {
			t.Errorf("prepared duplicated or noninteger draft: %s", draft)
		}
	}
}

func TestMossCompiledInputRoundTrip(t *testing.T) {
	compiled, err := compileMoss(mossCupDraft, mossCupContext)
	if err != nil {
		t.Fatal(err)
	}
	draft, context, err := prepareMoss(compiled, mossCupContext)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(mossTestObject(t, draft), mossTestObject(t, mossCupDraft)) {
		t.Fatalf("centered input did not recover absolute draft: %s", draft)
	}
	again, err := compileMoss(draft, context)
	if err != nil || again != compiled {
		t.Fatalf("roundtrip changed geometry: %s, %v", again, err)
	}
	if _, err := compileMoss(compiled, context); err == nil {
		t.Fatal("LLM centered output was accepted")
	}
	for _, box := range []string{`[-513,-592,352,32]`, `[-288,-769,352,32]`, `[-288,-592,513,32]`, `[-288,-592,352,769]`, `[352,-592,-288,32]`, `[-288,-592,-288,32]`, `[-288.1,-592,352,32]`, `[0,0,1e400,1]`} {
		bad := strings.Replace(compiled, `[-288,-592,352,32]`, box, 1)
		if _, _, err := prepareMoss(bad, context); err == nil {
			t.Errorf("accepted invalid compiled box %s", box)
		}
	}
	bad := mossTestObject(t, compiled)
	bad["width"] = 1536
	if _, _, err := prepareMoss(mossTestJSON(t, bad), context); err == nil {
		t.Fatal("accepted canvas metadata on compiled schema")
	}
	// Even a valid existing absolute draft must not silently change its canvas.
	if _, _, err := prepareMoss(mossCupDraft, nil); err == nil {
		t.Fatal("silently rescaled an existing absolute draft")
	}
	// Existing absolute fractions remain editable; only compilation quantizes them.
	fractional := strings.Replace(mossCupDraft, `[176,224,800,864]`, `[176.2,224.1,800.3,864.4]`, 1)
	prepared, _, err := prepareMoss(fractional, context)
	if err != nil || !reflect.DeepEqual(mossTestObject(t, prepared), mossTestObject(t, fractional)) {
		t.Fatalf("prepare changed fractional geometry: %s, %v", prepared, err)
	}
}

func TestMossOutputLimitsCountUnicodeNotRawDraft(t *testing.T) {
	for _, text := range []string{strings.Repeat("界", 16000), strings.Repeat("😀", 16000), strings.Repeat("x", 16000), strings.Repeat(`"`, 16000)} {
		draft := mossTestJSON(t, map[string]string{"caption": text})
		got, err := compileMoss(draft, nil)
		if err != nil || got != text || utf8.RuneCountInString(got) != 16000 {
			t.Fatalf("16000-character caption rejected: %v", err)
		}
		if _, err := compileMoss(mossTestJSON(t, map[string]string{"caption": text + "界"}), nil); err == nil {
			t.Fatal("accepted caption over Unicode limit")
		}
	}
	// Escapes/formatting make remote JSON much larger than the final caption.
	for _, draft := range []string{
		`{"caption":"` + strings.Repeat(`\u754c`, 16000) + `"}`,
		`{"caption":"` + strings.Repeat(`\"`, 12000) + `"}`,
		strings.Repeat(" ", 17000) + `{"caption":"small"}`,
	} {
		if len(draft) <= 16000 {
			t.Fatal("bad oversized-draft test")
		}
		if _, err := compileMoss(draft, nil); err != nil {
			t.Fatalf("raw draft overhead was counted as prompt text: %v", err)
		}
	}
	v := mossTestObject(t, mossCupDraft)
	v["summary"].(map[string]any)["caption"] = "short"
	base, err := compileMoss(mossTestJSON(t, v), mossCupContext)
	if err != nil {
		t.Fatal(err)
	}
	padding := 16000 - utf8.RuneCountInString(base)
	v["summary"].(map[string]any)["caption"] = "short" + strings.Repeat("界", padding)
	draft := mossTestJSON(t, v)
	got, err := compileMoss(draft, mossCupContext)
	if err != nil || utf8.RuneCountInString(got) != 16000 {
		t.Fatalf("layout exactly at limit rejected: %v", err)
	}
	v["summary"].(map[string]any)["caption"] = "short" + strings.Repeat("界", padding+1)
	if _, err := compileMoss(mossTestJSON(t, v), mossCupContext); err == nil {
		t.Fatal("accepted layout over output limit")
	}
}

func TestMossOptionalArraysAndOverlappingItems(t *testing.T) {
	v := mossTestObject(t, mossCupDraft)
	v["summary"].(map[string]any)["palette"] = []any{}
	mossTestItem(v, 0)["label"] = "character"
	mossTestItem(v, 0)["text"] = "Optional exact text & <☕>"
	mossTestItem(v, 0)["tags"] = []any{}
	mossTestItem(v, 1)["bbox"] = mossTestItem(v, 0)["bbox"]
	got, err := compileMoss(mossTestJSON(t, v), mossCupContext)
	if err != nil || !strings.Contains(got, "Optional exact text & <☕>") {
		t.Fatalf("valid optional fields/overlap or unescaped Unicode failed: %s, %v", got, err)
	}
}

func TestMossRejectInvalidUTF8AndExcessiveNesting(t *testing.T) {
	for _, draft := range []string{
		"{\"caption\":\"" + string([]byte{0xff}) + "\"}",
		`{"caption":` + strings.Repeat("[", 10000) + `"x"` + strings.Repeat("]", 10000) + `}`,
	} {
		if _, err := compileMoss(draft, nil); err == nil {
			t.Fatal("invalid UTF-8/deep draft accepted")
		}
	}
}
