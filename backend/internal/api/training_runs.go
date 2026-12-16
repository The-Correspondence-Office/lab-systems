package api

import (
	"encoding/json"
	"net/http"
	"strconv"

	"labd/internal/store"
	"labd/internal/training"
)

// trainingJob is the common run boundary. Adding another training kind must
// explicitly register its worker here rather than accepting arbitrary jobs.
func (s *Server) trainingJob(w http.ResponseWriter, r *http.Request) (store.Job, training.Params, bool) {
	id, ok := pathID(r, "job")
	if !ok {
		writeError(w, 404, "job not found")
		return store.Job{}, training.Params{}, false
	}
	job, err := s.lib.Store.Job(r.Context(), id)
	if jobError(w, err) {
		return store.Job{}, training.Params{}, false
	}
	if !isTrainingKind(job.Kind) || job.Worker != training.TrainingWorker(job.Kind) || len(job.Inputs) != 0 {
		writeError(w, 404, "training job not found")
		return store.Job{}, training.Params{}, false
	}
	var p training.Params
	if err = json.Unmarshal(job.Params, &p); err != nil || !trainingContract(job, p) {
		writeError(w, 409, "invalid training config")
		return store.Job{}, training.Params{}, false
	}
	return job, p, true
}

func (s *Server) listTrainingRuns(w http.ResponseWriter, r *http.Request) {
	limit := 30
	var before int64
	for key, values := range r.URL.Query() {
		if len(values) != 1 {
			writeError(w, 400, "invalid history query")
			return
		}
		value := values[0]
		switch key {
		case "limit":
			n, err := strconv.Atoi(value)
			if err != nil || n < 1 || n > 100 {
				writeError(w, 400, "limit must be 1–100")
				return
			}
			limit = n
		case "before":
			n, err := strconv.ParseInt(value, 10, 64)
			if err != nil || n < 1 {
				writeError(w, 400, "before must be a positive job id")
				return
			}
			before = n
		default:
			writeError(w, 400, "unknown history query")
			return
		}
	}
	runs, err := s.lib.Store.TrainingJobs(r.Context(), currentUser(r).ID, before, limit)
	if err != nil {
		fail(w, err)
		return
	}
	var next int64
	if len(runs) > limit {
		runs = runs[:limit]
		next = runs[len(runs)-1].ID
	}
	writeJSON(w, 200, struct {
		Runs       []store.Job `json:"runs"`
		NextBefore int64       `json:"next_before,omitempty"`
	}{runs, next})
}

type checkpointView struct {
	Step   int               `json:"step"`
	SHA256 string            `json:"sha256"`
	Size   int64             `json:"size"`
	LoRA   *trainingLoRAView `json:"lora"`
}

func loraView(l training.LoRA) trainingLoRAView {
	return trainingLoRAView{LoRA: l, URL: "/api/training/loras/" + l.ID + "/download"}
}
func (s *Server) listTrainingCheckpoints(w http.ResponseWriter, r *http.Request) {
	job, p, ok := s.trainingJob(w, r)
	if !ok {
		return
	}
	all, err := s.lib.Training.Checkpoints(job.ID, p)
	if trainingError(w, err) {
		return
	}
	out := []checkpointView{}
	for _, ck := range all {
		view := checkpointView{Step: ck.Step, SHA256: ck.SHA256, Size: ck.Size}
		if ck.LoRA != nil {
			l := loraView(*ck.LoRA)
			view.LoRA = &l
		}
		out = append(out, view)
	}
	writeJSON(w, 200, map[string]any{"checkpoints": out})
}
func (s *Server) putTrainingCheckpoint(w http.ResponseWriter, r *http.Request) {
	job, p, ok := s.trainingJob(w, r)
	if !ok {
		return
	}
	step, err := strconv.Atoi(r.PathValue("step"))
	if err != nil || step < 1 || step > p.Steps || strconv.Itoa(step) != r.PathValue("step") {
		writeError(w, 404, "checkpoint not found")
		return
	}
	var req training.NicknameUpdate
	if !readTrainingJSON(w, r, &req) {
		return
	}
	l, err := s.lib.Training.PromoteCheckpoint(job.ID, p, step, req.Nickname)
	if trainingError(w, err) {
		return
	}
	// No queue/GPU work. Clients refresh checkpoint/catalog metadata after PUT.
	writeJSON(w, 200, loraView(l))
}
