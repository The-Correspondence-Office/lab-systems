package api

import (
	"bytes"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"labd/internal/training"
)

func (s *Server) previewRun(w http.ResponseWriter, r *http.Request) (int64, training.Config, bool) {
	job, p, ok := s.trainingJob(w, r)
	return job.ID, p.Config, ok
}

type previewImageView struct {
	Prompt string `json:"prompt"`
	Seed   int64  `json:"seed"`
	SHA256 string `json:"sha256"`
	URL    string `json:"url"`
	// Only on sets from configs with preview_strengths.
	LoRAStrength *float64 `json:"lora_strength,omitempty"`
}

type previewView struct {
	training.Preview
	Images []previewImageView `json:"images"`
}

func (s *Server) listTrainingPreviews(w http.ResponseWriter, r *http.Request) {
	id, c, ok := s.previewRun(w, r)
	if !ok {
		return
	}
	previews, err := s.lib.Training.Previews(id, c)
	if trainingError(w, err) {
		return
	}
	out := []previewView{}
	for _, p := range previews {
		view := previewView{Preview: p, Images: []previewImageView{}}
		for i, im := range p.Images {
			view.Images = append(view.Images, previewImageView{Prompt: im.Prompt, Seed: im.Seed, SHA256: im.SHA256, LoRAStrength: im.LoRAStrength, URL: fmt.Sprintf("/api/training/runs/%d/previews/%d/%d", id, p.Step, i)})
		}
		out = append(out, view)
	}
	writeJSON(w, 200, map[string]any{"previews": out})
}

func (s *Server) serveTrainingPreview(w http.ResponseWriter, r *http.Request) {
	id, c, ok := s.previewRun(w, r)
	if !ok {
		return
	}
	step, stepErr := strconv.Atoi(r.PathValue("step"))
	index, indexErr := strconv.Atoi(r.PathValue("index"))
	if stepErr != nil || indexErr != nil || step < 0 || index < 0 || strconv.Itoa(step) != r.PathValue("step") || strconv.Itoa(index) != r.PathValue("index") {
		writeError(w, 404, "preview not found")
		return
	}
	raw, err := s.lib.Training.PreviewPNG(r.Context(), id, c, step, index)
	if trainingError(w, err) {
		return
	}
	w.Header().Set("Content-Type", "image/png")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(raw))
}
