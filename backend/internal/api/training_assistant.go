package api

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"unicode/utf8"

	"labd/internal/enhancer"
	"labd/internal/media"
	"labd/internal/training"
)

func (s *Server) trainingAssistantRoutes() {
	s.mux.HandleFunc("POST /api/training/datasets/{id}/suggest", s.ownDataset(s.suggestTrainingCaptions))
	s.mux.HandleFunc("POST /api/training/datasets/{id}/configure", s.ownDataset(s.suggestTrainingConfig))
}

func (s *Server) assistantDataset(w http.ResponseWriter, r *http.Request, revision int64) (training.Dataset, bool) {
	dataset, err := s.lib.Training.Get(r.PathValue("id"))
	if errors.Is(err, training.ErrNotFound) {
		writeError(w, 404, "dataset not found")
		return training.Dataset{}, false
	}
	if err != nil {
		fail(w, err)
		return training.Dataset{}, false
	}
	if dataset.Revision != revision {
		writeError(w, 409, "the dataset changed; reload before requesting suggestions")
		return training.Dataset{}, false
	}
	return dataset, true
}

func (s *Server) assistantUnchanged(w http.ResponseWriter, id string, revision int64) bool {
	current, err := s.lib.Training.Get(id)
	if err != nil || current.Revision != revision {
		writeError(w, 409, "the dataset changed during analysis; no suggestions were applied")
		return false
	}
	return true
}

func (s *Server) assistantSettings(w http.ResponseWriter, instructions, provider string) (enhancer.Settings, bool) {
	if !utf8.ValidString(instructions) || utf8.RuneCountInString(instructions) > 4000 {
		writeError(w, 400, "instructions must be at most 4000 Unicode characters")
		return enhancer.Settings{}, false
	}
	switch provider {
	case "local":
		if s.localCaptions == nil {
			writeError(w, 503, "local Qwen VL captions are disabled")
			return enhancer.Settings{}, false
		}
		return enhancer.Settings{}, true
	case "", "remote":
	default:
		writeError(w, 400, "unknown caption provider")
		return enhancer.Settings{}, false
	}
	settings, err := s.settings.Load()
	if err != nil {
		fail(w, err)
		return enhancer.Settings{}, false
	}
	if settings.BaseURL == "" || settings.Model == "" {
		writeError(w, 409, "choose the remote LLM URL and model in Settings first")
		return enhancer.Settings{}, false
	}
	return settings, true
}

func (s *Server) suggestTrainingCaptions(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Revision     int64    `json:"revision"`
		Instructions string   `json:"instructions"`
		Provider     string   `json:"provider"`
		ImageIDs     []string `json:"image_ids"`
	}
	if !readTrainingJSON(w, r, &req) {
		return
	}
	dataset, ok := s.assistantDataset(w, r, req.Revision)
	if !ok {
		return
	}
	settings, ok := s.assistantSettings(w, req.Instructions, req.Provider)
	if !ok {
		return
	}
	if len(req.ImageIDs) < 1 || len(req.ImageIDs) > enhancer.MaxTrainingImages {
		writeError(w, 400, "choose 1 to 8 images per analysis batch")
		return
	}
	byID := map[string]training.Image{}
	for _, image := range dataset.Images {
		byID[image.ID] = image
	}
	selected := make([]training.Image, 0, len(req.ImageIDs))
	seen := map[string]bool{}
	for _, id := range req.ImageIDs {
		image, exists := byID[id]
		if !exists || seen[id] {
			writeError(w, 400, "image IDs must be unique and belong to this dataset")
			return
		}
		seen[id] = true
		selected = append(selected, image)
	}
	images := make([]enhancer.TrainingImage, 0, len(selected))
	for _, image := range selected {
		src, err := s.lib.Training.ImagePath(dataset.ID, image.ID)
		if err != nil {
			fail(w, err)
			return
		}
		data, err := media.ScaledJPEG(r.Context(), src, enhancerEdge)
		if err != nil {
			fail(w, err)
			return
		}
		images = append(images, enhancer.TrainingImage{ID: image.ID, Caption: image.Caption, Tags: image.Tags, Width: image.Width, Height: image.Height, DataURL: "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(data)})
	}
	var result enhancer.TrainingCaptionResult
	var err error
	if req.Provider == "local" {
		result, err = s.localCaptions.Suggest(r.Context(), req.Instructions, images)
		if errors.Is(err, enhancer.ErrLocalBusy) {
			writeError(w, 429, err.Error())
			return
		}
	} else {
		result, err = s.enhancer.CaptionTraining(r.Context(), settings, req.Instructions, images)
	}
	if err != nil {
		enhancerFailed(w, err)
		return
	}
	if !s.assistantUnchanged(w, dataset.ID, dataset.Revision) {
		return
	}
	writeJSON(w, 200, struct {
		Revision int64 `json:"revision"`
		enhancer.TrainingCaptionResult
	}{dataset.Revision, result})
}

func (s *Server) suggestTrainingConfig(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Revision     int64                `json:"revision"`
		Instructions string               `json:"instructions"`
		Images       []training.ImageEdit `json:"images"`
	}
	if !readTrainingJSON(w, r, &req) {
		return
	}
	dataset, ok := s.assistantDataset(w, r, req.Revision)
	if !ok {
		return
	}
	settings, ok := s.assistantSettings(w, req.Instructions, "remote")
	if !ok {
		return
	}
	if len(req.Images) != len(dataset.Images) || len(req.Images) == 0 {
		writeError(w, 400, "caption every dataset image before configuring training")
		return
	}
	edits := map[string]training.ImageEdit{}
	for _, edit := range req.Images {
		if _, exists := edits[edit.ID]; exists {
			writeError(w, 400, "duplicate image ID")
			return
		}
		if err := training.ValidateCaption(edit.Caption, edit.Tags); err != nil || strings.TrimSpace(edit.Caption) == "" {
			writeError(w, 400, "each image needs a valid nonempty caption and tags")
			return
		}
		edits[edit.ID] = edit
	}
	summary := make([]map[string]any, 0, len(dataset.Images))
	for _, image := range dataset.Images {
		edit, exists := edits[image.ID]
		if !exists {
			writeError(w, 400, "caption IDs must exactly match the dataset")
			return
		}
		summary = append(summary, map[string]any{"id": image.ID, "caption": edit.Caption, "tags": edit.Tags, "width": image.Width, "height": image.Height})
	}
	// Alpha and evaluation prompts are human-owned, not part of the LLM protocol.
	publicConfig := withHumanFields(dataset.Config, training.Config{})
	contextJSON, _ := json.Marshal(map[string]any{"config": publicConfig, "name": dataset.Config.Name, "base": dataset.Config.Base, "trigger": dataset.Config.Trigger, "image_count": len(summary), "images": summary})
	result, err := s.enhancer.ConfigureTraining(r.Context(), settings, req.Instructions, contextJSON)
	if err != nil {
		enhancerFailed(w, err)
		return
	}
	config, err := decodeTrainingProposal(result.Config, dataset.Config)
	if err != nil {
		enhancerFailed(w, enhancer.RemoteError{Msg: "invalid proposed training configuration: " + err.Error()})
		return
	}
	if !s.assistantUnchanged(w, dataset.ID, dataset.Revision) {
		return
	}
	writeJSON(w, 200, struct {
		Revision    int64           `json:"revision"`
		Config      training.Config `json:"config"`
		Notes       []string        `json:"notes"`
		Model       string          `json:"model"`
		RulesSHA256 string          `json:"rules_sha256"`
	}{dataset.Revision, config, result.Notes, result.Model, result.RulesSHA256})
}

func decodeTrainingProposal(raw json.RawMessage, current training.Config) (training.Config, error) {
	var config training.Config
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return config, err
	}
	keys := []string{"name", "base", "trigger", "steps", "rank", "learning_rate", "resolution", "save_every", "seed"}
	if len(fields) != len(keys) {
		return config, errors.New("configuration must contain exactly the supported fields")
	}
	for _, key := range keys {
		value, exists := fields[key]
		if !exists {
			return config, fmt.Errorf("missing %s", key)
		}
		if strings.TrimSpace(string(value)) == "null" {
			return config, fmt.Errorf("%s must not be null", key)
		}
	}
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&config); err != nil {
		return config, err
	}
	// Not part of the LLM protocol: keep the human-chosen values.
	config = withHumanFields(config, current)
	if err := training.ValidateConfig(config); err != nil {
		return config, err
	}
	if config.Base != current.Base || config.Name != current.Name || (current.Trigger != "" && config.Trigger != current.Trigger) {
		return config, errors.New("the selected base, name and explicit trigger must not change")
	}
	return config, nil
}

// withHumanFields copies the settings that are not part of the LLM protocol from src:
// alpha, caption dropout and every evaluation setting. A zero src removes them.
func withHumanFields(dst, src training.Config) training.Config {
	dst.Alpha, dst.CaptionDropout = src.Alpha, src.CaptionDropout
	dst.PreviewPrompts, dst.PreviewSteps, dst.PreviewCFG = src.PreviewPrompts, src.PreviewSteps, src.PreviewCFG
	dst.PreviewStrengths, dst.PreviewAspect = src.PreviewStrengths, src.PreviewAspect
	return dst
}
