package api

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime"
	"net/http"
	"strconv"

	"labd/internal/store"
	"labd/internal/training"
)

const maxTrainingJSONBytes = 4 << 20

func (s *Server) trainingRoutes() {
	s.mux.HandleFunc("GET /api/training/datasets", s.listTrainingDatasets)
	s.mux.HandleFunc("POST /api/training/datasets", s.createTrainingDataset)
	dataset := func(pattern string, h http.HandlerFunc) { s.mux.HandleFunc(pattern, s.ownDataset(h)) }
	dataset("GET /api/training/datasets/{id}", s.getTrainingDataset)
	dataset("PUT /api/training/datasets/{id}", s.putTrainingDataset)
	dataset("DELETE /api/training/datasets/{id}", s.deleteTrainingDataset)
	dataset("POST /api/training/datasets/{id}/images", s.uploadTrainingImage)
	dataset("GET /api/training/datasets/{id}/images/{image}", s.serveTrainingImage)
	dataset("GET /api/training/datasets/{id}/images/{image}/thumb", s.serveTrainingThumb)
	dataset("DELETE /api/training/datasets/{id}/images/{image}", s.deleteTrainingImage)
	dataset("GET /api/training/datasets/{id}/images/{image}/mask", s.trainingMask)
	dataset("PUT /api/training/datasets/{id}/images/{image}/mask", s.trainingMask)
	dataset("DELETE /api/training/datasets/{id}/images/{image}/mask", s.trainingMask)
	dataset("POST /api/training/datasets/{id}/train", s.queueTraining)
	run := func(pattern string, h http.HandlerFunc) { s.mux.HandleFunc(pattern, s.ownRun(h)) }
	run("POST /api/training/runs/{job}/resume", s.resumeTraining)
	s.mux.HandleFunc("GET /api/training/runs", s.listTrainingRuns)
	run("GET /api/training/runs/{job}/checkpoints", s.listTrainingCheckpoints)
	run("PUT /api/training/runs/{job}/checkpoints/{step}", s.putTrainingCheckpoint)
	run("GET /api/training/runs/{job}/previews", s.listTrainingPreviews)
	run("GET /api/training/runs/{job}/previews/{step}/{index}", s.serveTrainingPreview)
	s.mux.HandleFunc("GET /api/training/loras", s.listTrainingLoRAs)
	s.mux.HandleFunc("GET /api/training/loras/{id}/download", s.downloadTrainingLoRA)
}

// Keep the generic JSON limit unchanged. All training JSON (including assistant
// routes) shares this explicit 4-MiB bound and rejects trailing values.
func readTrainingJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	if media, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); media != "application/json" {
		writeError(w, 415, "Content-Type must be application/json")
		return false
	}
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxTrainingJSONBytes))
	if err != nil {
		var large *http.MaxBytesError
		if errors.As(err, &large) {
			writeError(w, 413, "training JSON is too large")
		} else {
			writeError(w, 400, "could not read training JSON")
		}
		return false
	}
	if bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		writeError(w, 400, "body must be a JSON object")
		return false
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	if err = d.Decode(v); err != nil {
		writeError(w, 400, "invalid JSON body: "+err.Error())
		return false
	}
	if err = d.Decode(new(any)); err != io.EOF {
		writeError(w, 400, "unexpected data after JSON object")
		return false
	}
	return true
}
func trainingError(w http.ResponseWriter, err error) bool {
	if err == nil {
		return false
	}
	switch {
	case errors.Is(err, training.ErrNotFound):
		writeError(w, 404, "training record not found")
	case errors.Is(err, training.ErrConflict):
		writeError(w, 409, "dataset revision conflict")
	case errors.Is(err, training.ErrLimit):
		writeError(w, 413, "training storage limit exceeded")
	case errors.Is(err, training.ErrInvalid):
		writeError(w, 400, err.Error())
	default:
		fail(w, err)
	}
	return true
}

type trainingImageView struct {
	training.Image
	URL   string `json:"url"`
	Thumb string `json:"thumb"`
}
type trainingDatasetView struct {
	training.Dataset
	Images []trainingImageView `json:"images"`
}

func datasetView(d training.Dataset) trainingDatasetView {
	out := trainingDatasetView{Dataset: d, Images: []trainingImageView{}}
	for _, im := range d.Images {
		url := "/api/training/datasets/" + d.ID + "/images/" + im.ID
		out.Images = append(out.Images, trainingImageView{Image: im, URL: url, Thumb: url + "/thumb"})
	}
	return out
}
func (s *Server) listTrainingDatasets(w http.ResponseWriter, r *http.Request) {
	all, err := s.lib.Training.List()
	if trainingError(w, err) {
		return
	}
	out := []trainingDatasetView{}
	for _, d := range all {
		if s.datasetOwner(r.Context(), d) == currentUser(r).ID {
			out = append(out, datasetView(d))
		}
	}
	writeJSON(w, 200, map[string]any{"datasets": out})
}
func (s *Server) createTrainingDataset(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name string `json:"name"`
	}
	if !readTrainingJSON(w, r, &req) {
		return
	}
	d, err := s.lib.Training.Create(req.Name, currentUser(r).ID)
	if !trainingError(w, err) {
		writeJSON(w, 201, datasetView(d))
	}
}
func (s *Server) getTrainingDataset(w http.ResponseWriter, r *http.Request) {
	d, err := s.lib.Training.Get(r.PathValue("id"))
	if !trainingError(w, err) {
		writeJSON(w, 200, datasetView(d))
	}
}
func (s *Server) putTrainingDataset(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Revision     *int64                `json:"revision"`
		Name         string                `json:"name"`
		Instructions string                `json:"instructions"`
		Config       *training.Config      `json:"config"`
		CaptionMode  *string               `json:"caption_mode"`
		Images       *[]training.ImageEdit `json:"images"`
	}
	if !readTrainingJSON(w, r, &req) {
		return
	}
	if req.Revision == nil || *req.Revision < 1 || req.Config == nil || req.Images == nil {
		writeError(w, 400, "revision, config and complete images are required")
		return
	}
	d, err := s.lib.Training.UpdateWithCaptionMode(r.PathValue("id"), *req.Revision, req.Name, req.Instructions, *req.Config, *req.Images, req.CaptionMode)
	if !trainingError(w, err) {
		writeJSON(w, 200, datasetView(d))
	}
}
func (s *Server) deleteTrainingDataset(w http.ResponseWriter, r *http.Request) {
	if !trainingError(w, s.lib.Training.Delete(r.PathValue("id"))) {
		writeJSON(w, 200, map[string]bool{"deleted": true})
	}
}
func (s *Server) uploadTrainingImage(w http.ResponseWriter, r *http.Request) {
	if r.ContentLength > training.MaxImageBytes {
		writeError(w, 413, "image is too large")
		return
	}
	d, err := s.lib.Training.AddImage(r.Context(), r.PathValue("id"), r.URL.Query().Get("name"), http.MaxBytesReader(w, r.Body, training.MaxImageBytes))
	var large *http.MaxBytesError
	if errors.As(err, &large) {
		writeError(w, 413, "image is too large")
		return
	}
	if !trainingError(w, err) {
		writeJSON(w, 201, datasetView(d))
	}
}
func (s *Server) trainingMask(w http.ResponseWriter, r *http.Request) {
	id, image := r.PathValue("id"), r.PathValue("image")
	if r.Method == http.MethodGet || r.Method == http.MethodHead {
		raw, err := s.lib.Training.MaskPNG(id, image)
		if !trainingError(w, err) {
			w.Header().Set("Cache-Control", "private, no-store")
			w.Header().Set("Content-Type", "image/png")
			w.Write(raw)
		}
		return
	}
	revision, err := strconv.ParseInt(r.URL.Query().Get("revision"), 10, 64)
	if err != nil || revision < 1 {
		writeError(w, 400, "dataset revision required")
		return
	}
	var raw []byte
	if r.Method == http.MethodPut {
		raw, err = io.ReadAll(http.MaxBytesReader(w, r.Body, training.MaxImageBytes))
		var large *http.MaxBytesError
		if errors.As(err, &large) {
			writeError(w, 413, "mask is too large")
			return
		}
		if err != nil || len(raw) == 0 {
			writeError(w, 400, "cannot read mask PNG")
			return
		}
	}
	d, err := s.lib.Training.SetMask(id, image, revision, raw)
	if !trainingError(w, err) {
		writeJSON(w, 200, datasetView(d))
	}
}
func (s *Server) deleteTrainingImage(w http.ResponseWriter, r *http.Request) {
	var revision int64
	if q := r.URL.Query(); q.Has("revision") {
		var err error
		revision, err = strconv.ParseInt(q.Get("revision"), 10, 64)
		if err != nil || revision < 1 {
			writeError(w, 400, "invalid dataset revision")
			return
		}
	}
	d, err := s.lib.Training.DeleteImage(r.PathValue("id"), r.PathValue("image"), revision)
	if !trainingError(w, err) {
		writeJSON(w, 200, datasetView(d))
	}
}
func (s *Server) serveTrainingImage(w http.ResponseWriter, r *http.Request) {
	d, err := s.lib.Training.Get(r.PathValue("id"))
	if trainingError(w, err) {
		return
	}
	path, err := s.lib.Training.ImagePath(d.ID, r.PathValue("image"))
	if trainingError(w, err) {
		return
	}
	for _, im := range d.Images {
		if im.ID == r.PathValue("image") {
			serveFile(w, r, path, im.MIME)
			return
		}
	}
	writeError(w, 404, "image not found")
}
func (s *Server) serveTrainingThumb(w http.ResponseWriter, r *http.Request) {
	path, err := s.lib.Training.Thumbnail(r.Context(), r.PathValue("id"), r.PathValue("image"))
	if !trainingError(w, err) {
		serveFile(w, r, path, "image/jpeg")
	}
}

func isTrainingKind(kind string) bool { return training.TrainingWorker(kind) != "" }

func trainingTarget(base string) (kind, worker string) {
	b := training.Bases[base]
	return b.Kind, b.Worker
}

func trainingContract(job store.Job, p training.Params) bool {
	kind, worker := trainingTarget(p.Base)
	return job.Kind == kind && job.Worker == worker && len(job.Inputs) == 0
}

func (s *Server) prepareTrainingJob(p training.Params) (store.Job, error) {
	if err := training.ValidateParams(p); err != nil {
		return store.Job{}, badRequest(err.Error())
	}
	kind, worker := trainingTarget(p.Base)
	k, ok := s.kinds.Kind(kind)
	if !ok || k.Output != "lora" || k.Worker != worker || len(k.Inputs) != 0 {
		return store.Job{}, badRequest(kind + " worker is not registered with the training contract")
	}
	raw, err := json.Marshal(p)
	if err != nil {
		return store.Job{}, err
	}
	if err = s.kinds.ValidateParams(k.ID, raw); err != nil {
		return store.Job{}, badRequest(err.Error())
	}
	return store.Job{Kind: k.ID, Worker: k.Worker, Params: raw, State: "queued"}, nil
}
func (s *Server) addTrainingJob(r *http.Request, p training.Params) (int64, error) {
	job, err := s.prepareTrainingJob(p)
	if err != nil {
		return 0, err
	}
	job.Owner = currentUser(r).ID
	return s.lib.Store.AddJob(r.Context(), job, nil)
}
func (s *Server) trainingQueued(w http.ResponseWriter, id int64) {
	if s.queue != nil {
		s.queue.Wake()
	}
	s.publish("job", id)
	writeJSON(w, 201, map[string]int64{"id": id})
}
func (s *Server) queueTraining(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Revision *int64 `json:"revision"`
	}
	if !readTrainingJSON(w, r, &req) {
		return
	}
	if req.Revision == nil || *req.Revision < 1 {
		writeError(w, 400, "revision is required")
		return
	}
	d, err := s.lib.Training.Get(r.PathValue("id"))
	if trainingError(w, err) {
		return
	}
	if d.Revision != *req.Revision {
		trainingError(w, training.ErrConflict)
		return
	}
	// All reviewed config fields can be schema-checked before copying images.
	// The dataset ID is an opaque-ID placeholder; validate the real snapshot ID
	// again on enqueue, in case the worker schema changes in the meantime.
	if _, err := s.prepareTrainingJob(training.Params{Config: d.Config, Dataset: d.ID}); err != nil {
		fail(w, err)
		return
	}
	snap, err := s.lib.Training.Snapshot(r.PathValue("id"), *req.Revision)
	if trainingError(w, err) {
		return
	}
	id, err := s.addTrainingJob(r, training.Params{Config: snap.Config, Dataset: snap.ID})
	if err != nil {
		if cleanupErr := s.lib.Training.DiscardSnapshot(snap.ID); cleanupErr != nil {
			log.Printf("discard unqueued training snapshot %s: %v", snap.ID, cleanupErr)
		}
		fail(w, err)
		return
	}
	s.trainingQueued(w, id)
}
func (s *Server) resumeTraining(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(r, "job")
	if !ok {
		writeError(w, 404, "job not found")
		return
	}
	// Only the step count can change; paths and other settings stay with the run.
	var req struct {
		Steps int `json:"steps"`
	}
	if r.ContentLength != 0 && !readTrainingJSON(w, r, &req) {
		return
	}
	job, err := s.lib.Store.Job(r.Context(), id)
	if jobError(w, err) {
		return
	}
	if !isTrainingKind(job.Kind) || len(job.Inputs) != 0 || job.Finished == nil || (job.State != "failed" && job.State != "cancelled" && job.State != "done") {
		writeError(w, 409, "only finished training jobs can resume")
		return
	}
	var p training.Params
	if err = json.Unmarshal(job.Params, &p); err != nil || !trainingContract(job, p) {
		writeError(w, 409, "invalid prior training config")
		return
	}
	steps := req.Steps
	if steps == 0 && job.State != "done" {
		steps = p.Steps
	}
	if job.State == "done" && steps <= p.Steps {
		writeError(w, 400, fmt.Sprintf("continuing a done run needs steps above its %d", p.Steps))
		return
	}
	if steps < p.Steps {
		writeError(w, 400, fmt.Sprintf("steps cannot be fewer than the run's %d", p.Steps))
		return
	}
	if err = s.lib.Training.ValidateResume(id, p); err != nil {
		writeError(w, 409, "prior training state cannot resume: "+err.Error())
		return
	}
	p.Steps = steps
	p.ResumeFrom = id
	next, err := s.addTrainingJob(r, p)
	if err != nil {
		fail(w, err)
		return
	}
	s.trainingQueued(w, next)
}

// Generic Run again copies settings and the immutable dataset, not optimizer
// state. Explicit /training/runs/{job}/resume is the only cross-job resume path.
func (s *Server) retryTrainingJob(r *http.Request, job store.Job) (int64, error) {
	if job.State != "done" && job.State != "failed" && job.State != "cancelled" {
		return 0, store.ErrState
	}
	var p training.Params
	if err := json.Unmarshal(job.Params, &p); err != nil || !trainingContract(job, p) {
		return 0, badRequest("invalid training params")
	}
	if err := s.lib.Training.ValidateSnapshot(p); err != nil {
		return 0, badRequest(err.Error())
	}
	p.ResumeFrom = 0
	return s.addTrainingJob(r, p)
}

type trainingLoRAView struct {
	training.LoRA
	URL string `json:"url"`
}

func (s *Server) listTrainingLoRAs(w http.ResponseWriter, r *http.Request) {
	all, err := s.lib.Training.LoRAs()
	if trainingError(w, err) {
		return
	}
	out := []trainingLoRAView{}
	owners := map[int64]int64{} // job → owner: checkpoints of one run share it
	for _, l := range all {
		if _, ok := owners[l.JobID]; !ok {
			owners[l.JobID] = s.jobOwner(r.Context(), l.JobID)
		}
		if owners[l.JobID] == currentUser(r).ID {
			out = append(out, loraView(l))
		}
	}
	writeJSON(w, 200, map[string]any{"loras": out})
}
func (s *Server) downloadTrainingLoRA(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if !s.ownLoRA(r.Context(), id) {
		writeError(w, 404, "training record not found")
		return
	}
	path, err := s.lib.Training.LoRAPath(id)
	if trainingError(w, err) {
		return
	}
	w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": id + ".safetensors"}))
	serveFile(w, r, path, "application/octet-stream")
}
