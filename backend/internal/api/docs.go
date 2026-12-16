package api

import (
	_ "embed"
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"labd/internal/kinds"
)

// The API guide for people and agents, and the OpenAPI file. "{{base}}" in the guide becomes the
// address the client reached labd by, so its curl examples work as they are.
var (
	//go:embed docs/api.md
	guide string
	//go:embed docs/openapi.json
	openAPIBase []byte
	//go:embed docs/training.md
	trainingGuide string
)

func (s *Server) docRoutes() {
	s.mux.HandleFunc("GET /api/docs", s.apiGuide)
	s.mux.HandleFunc("GET /api/docs/training", s.trainingGuide)
	s.mux.HandleFunc("GET /api/openapi.json", s.openAPI)
}

func baseURL(r *http.Request) string {
	if secure(r) {
		return "https://" + r.Host
	}
	return "http://" + r.Host
}

// secure reports whether the browser used HTTPS, directly or through the reverse proxy (NPM on the NAS).
// A forged header on plain HTTP only makes the cookie Secure, which then fails safe.
func secure(r *http.Request) bool { return r.TLS != nil || r.Header.Get("X-Forwarded-Proto") == "https" }

func (s *Server) apiGuide(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
	io.WriteString(w, strings.ReplaceAll(guide, "{{base}}", baseURL(r)))
}

// trainingGuide is the researched LoRA training advice: presets, captions, triggers, checkpoints.
func (s *Server) trainingGuide(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
	io.WriteString(w, trainingGuide)
}

// openAPI sends the OpenAPI file with a JobRequest schema made from the kinds the workers have now.
func (s *Server) openAPI(w http.ResponseWriter, r *http.Request) {
	var doc map[string]any
	if err := json.Unmarshal(openAPIBase, &doc); err != nil {
		fail(w, err)
		return
	}
	doc["servers"] = []any{map[string]any{"url": baseURL(r)}}
	variants := []any{}
	for _, k := range s.kinds.All() {
		variants = append(variants, jobRequestSchema(k))
	}
	doc["components"].(map[string]any)["schemas"].(map[string]any)["JobRequest"] = map[string]any{
		"description": "One variant per job kind: params is the kind's schema, inputs its slots.",
		"oneOf":       variants,
	}
	writeJSON(w, http.StatusOK, doc)
}

func jobRequestSchema(k kinds.Kind) map[string]any {
	slots, required := map[string]any{}, []string{}
	for _, in := range k.Inputs {
		var item any = map[string]any{"$ref": "#/components/schemas/Input"}
		if len(in.Roles) > 0 {
			item = map[string]any{"allOf": []any{item, map[string]any{
				"required": []string{"role"}, "properties": map[string]any{"role": map[string]any{"enum": in.Roles}}}}}
		}
		about := "Media: " + strings.Join(in.Media, ", ") + "."
		if in.Crop != "" {
			about += " An entry may carry a crop {x, y, w, h} in pixels, in the aspect of the param " + in.Crop + "."
		}
		if in.Prompts {
			about += " An entry may carry boxes [{x, y, w, h}] and points [{x, y, positive}] in pixels of the image or the first video frame."
		}
		slots[in.Field] = map[string]any{"type": "array", "minItems": in.Min, "maxItems": in.Max, "items": item, "description": about}
		if in.Min > 0 {
			required = append(required, in.Field)
		}
	}
	inputs := map[string]any{"type": "object", "additionalProperties": false, "properties": slots}
	needed := []string{"kind"}
	if len(required) > 0 {
		inputs["required"] = required
		needed = append(needed, "inputs")
	}
	var params struct {
		Required []string `json:"required"`
	}
	if json.Unmarshal(k.Params, &params) == nil && len(params.Required) > 0 {
		needed = append(needed, "params")
	}
	return map[string]any{
		"title": k.Title, "type": "object", "additionalProperties": false, "required": needed,
		"properties": map[string]any{
			"kind":   map[string]any{"const": k.ID},
			"params": k.Params,
			"inputs": inputs,
			"count":  map[string]any{"type": "integer", "minimum": 1, "maximum": kinds.MaxCount, "default": 1},
		},
	}
}
