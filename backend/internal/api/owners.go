package api

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"net/http"

	"labd/internal/store"
	"labd/internal/training"
)

// owned turns a loaded record of another user into ErrNotFound: other users' data does not exist.
func owned(ctx context.Context, err error, owner int64) error {
	if err == nil && owner != userIn(ctx).ID {
		return store.ErrNotFound
	}
	return err
}

// Datasets and LoRAs live in files, not in the database; these give their owners.
// Data from before accounts existed belongs to the first user.
func (s *Server) firstUser(ctx context.Context) int64 {
	first, err := s.lib.Store.FirstUser(ctx)
	if err != nil && !errors.Is(err, store.ErrNotFound) {
		log.Printf("first user: %v", err)
	}
	return first
}

func (s *Server) datasetOwner(ctx context.Context, d training.Dataset) int64 {
	if d.Owner != 0 {
		return d.Owner
	}
	return s.firstUser(ctx)
}

// jobOwner is the owner of a job; a LoRA whose job is gone belongs to the first user.
func (s *Server) jobOwner(ctx context.Context, id int64) int64 {
	job, err := s.lib.Store.Job(ctx, id)
	if errors.Is(err, store.ErrNotFound) {
		return s.firstUser(ctx)
	} else if err != nil {
		log.Printf("job %d: %v", id, err)
		return 0
	}
	return job.Owner
}

func (s *Server) ownLoRA(ctx context.Context, id string) bool {
	l, err := s.lib.Training.GetLoRA(id)
	return err == nil && s.jobOwner(ctx, l.JobID) == userIn(ctx).ID
}

// ownDataset lets only the dataset's owner reach h; for others the dataset is not found.
func (s *Server) ownDataset(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		d, err := s.lib.Training.Get(r.PathValue("id"))
		if err == nil && s.datasetOwner(r.Context(), d) != currentUser(r).ID {
			err = training.ErrNotFound
		}
		if !trainingError(w, err) {
			h(w, r)
		}
	}
}

// ownRun lets only the owner of the training job reach h.
func (s *Server) ownRun(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id, ok := pathID(r, "job")
		if !ok || s.jobOwner(r.Context(), id) != currentUser(r).ID {
			writeError(w, http.StatusNotFound, "job not found")
			return
		}
		h(w, r)
	}
}

// checkLoRAs rejects trained_loras in job params that are not the user's.
func (s *Server) checkLoRAs(ctx context.Context, params json.RawMessage) error {
	var p struct {
		TrainedLoRAs []struct {
			ID string `json:"id"`
		} `json:"trained_loras"`
	}
	if err := json.Unmarshal(params, &p); err != nil { // a kind with another shape must not slip past
		return badRequest("trained_loras: " + err.Error())
	}
	for _, l := range p.TrainedLoRAs {
		if !s.ownLoRA(ctx, l.ID) {
			return badRequest("unknown trained LoRA " + l.ID)
		}
	}
	return nil
}
