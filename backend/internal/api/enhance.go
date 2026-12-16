package api

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"

	"labd/internal/enhancer"
)

// enhancerEdge is the longest edge of images sent to a multimodal LLM.
const enhancerEdge = 1024

func (s *Server) enhanceRoutes() {
	s.mux.HandleFunc("GET /api/settings", s.getSettings)
	s.mux.HandleFunc("PUT /api/settings", s.putSettings)
	s.mux.HandleFunc("POST /api/enhance/models", s.enhanceModels) // POST: it can use the stored key, so it needs the origin check
	s.mux.HandleFunc("POST /api/enhance", s.enhance)
	s.trainingAssistantRoutes()
}

func (s *Server) writeSettings(w http.ResponseWriter, current enhancer.Settings) {
	public := current.Public()
	public.LocalCaptions = s.localCaptions != nil
	writeJSON(w, http.StatusOK, map[string]any{"enhancer": public})
}

func (s *Server) getSettings(w http.ResponseWriter, r *http.Request) {
	current, err := s.settings.Load()
	if err != nil {
		fail(w, err)
		return
	}
	s.writeSettings(w, current)
}

func (s *Server) putSettings(w http.ResponseWriter, r *http.Request) {
	if !requireAdmin(w, r) {
		return
	}
	var body struct {
		Enhancer struct {
			BaseURL string  `json:"base_url"`
			Model   string  `json:"model"`
			APIKey  *string `json:"api_key"` // absent: keep the stored key; "": remove it
		} `json:"enhancer"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	in := body.Enhancer
	if err := s.enhancer.CheckURL(in.BaseURL); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if !enhancer.ValidModel(in.Model) {
		writeError(w, http.StatusBadRequest, "the model id is not valid")
		return
	}
	if in.APIKey != nil && !enhancer.ValidAPIKey(*in.APIKey) {
		writeError(w, http.StatusBadRequest, "the API key must be one line of printable ASCII")
		return
	}
	current, err := s.settings.Load()
	if err != nil {
		fail(w, err)
		return
	}
	next := current.ForURL(in.BaseURL) // the old key stays only for the same origin
	next.Model = in.Model
	if in.APIKey != nil {
		next.APIKey = *in.APIKey
	}
	if err := s.settings.Save(next); err != nil {
		fail(w, err)
		return
	}
	s.publish("settings")
	s.writeSettings(w, next)
}

// enhancerFailed maps enhancer errors: remote problems are 502, a disabled enhancer 503, the rest 400.
func enhancerFailed(w http.ResponseWriter, err error) {
	var remote enhancer.RemoteError
	switch {
	case errors.As(err, &remote):
		writeError(w, http.StatusBadGateway, err.Error())
	case errors.Is(err, enhancer.ErrDisabled):
		writeError(w, http.StatusServiceUnavailable, err.Error())
	default:
		writeError(w, http.StatusBadRequest, err.Error())
	}
}

func (s *Server) enhanceModels(w http.ResponseWriter, r *http.Request) {
	if !requireAdmin(w, r) { // it calls the URL it gets: part of the admin's enhancer settings
		return
	}
	var body struct {
		BaseURL string `json:"base_url"` // the settings dialog lists models before saving; empty: the saved URL
	}
	if !readJSON(w, r, &body) {
		return
	}
	current, err := s.settings.Load()
	if err != nil {
		fail(w, err)
		return
	}
	if body.BaseURL != "" {
		current = current.ForURL(body.BaseURL)
	}
	models, err := s.enhancer.Models(r.Context(), current)
	if err != nil {
		enhancerFailed(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": models})
}

func (s *Server) enhance(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Kind    string          `json:"kind"`
		Prompt  string          `json:"prompt"`
		Context json.RawMessage `json:"context"`
		Images  []struct {
			Item  int64  `json:"item"`
			Label string `json:"label"`
			Role  string `json:"role"`
		} `json:"images"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	k, ok := s.kinds.Kind(body.Kind)
	if !ok || k.Enhance == "" || !enhancer.RuleSetExists(k.Enhance) {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("kind %q has no prompt enhancer", body.Kind))
		return
	}
	if len(body.Context) > 8<<10 || len(body.Images) > enhancer.MaxImages {
		writeError(w, http.StatusBadRequest, "the context or the image list is too large")
		return
	}
	current, err := s.settings.Load()
	if err != nil {
		fail(w, err)
		return
	}
	if current.BaseURL == "" || current.Model == "" {
		writeError(w, http.StatusConflict, "choose the enhancer URL and model in Settings first")
		return
	}
	req := enhancer.Request{Settings: current, Rules: k.Enhance, Prompt: body.Prompt, Context: body.Context}
	for _, in := range body.Images {
		item, err := s.lib.Store.Item(r.Context(), in.Item)
		if err = owned(r.Context(), err, item.Owner); err != nil {
			writeError(w, http.StatusBadRequest, fmt.Sprintf("image item %d: %v", in.Item, err))
			return
		}
		path, err := s.lib.Scaled(r.Context(), item, enhancerEdge)
		if err != nil {
			writeError(w, http.StatusBadRequest, fmt.Sprintf("image item %d: %v", in.Item, err))
			return
		}
		data, err := os.ReadFile(path)
		if err != nil {
			fail(w, err)
			return
		}
		req.Images = append(req.Images, enhancer.Image{Label: in.Label, Role: in.Role,
			DataURL: "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(data)})
	}
	result, err := s.enhancer.Enhance(r.Context(), req)
	if err != nil {
		enhancerFailed(w, err)
		return
	}
	writeJSON(w, http.StatusOK, result)
}
