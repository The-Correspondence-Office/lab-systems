package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"slices"
	"strings"
)

// Job is a queued or finished generation job.
type Job struct {
	ID       int64           `json:"id"`
	Kind     string          `json:"kind"`
	Worker   string          `json:"worker"`
	Params   json.RawMessage `json:"params"`
	State    string          `json:"state"`
	Created  int64           `json:"created"`
	Started  *int64          `json:"started"`
	Finished *int64          `json:"finished"`
	Progress json.RawMessage `json:"progress,omitempty"`
	Meta     json.RawMessage `json:"meta,omitempty"`
	Error    string          `json:"error,omitempty"`
	Inputs   []Input         `json:"inputs"`
	Owner    int64           `json:"-"` // the user who queued it
}

// Input is one entry of a job input field: an item, or an output of another job.
type Input struct {
	Field        string          `json:"field"`
	Position     int             `json:"position"`
	ItemID       *int64          `json:"item_id,omitempty"`
	SourceJob    *int64          `json:"source_job,omitempty"`
	SourceOutput int             `json:"source_output"`
	Data         json.RawMessage `json:"data,omitempty"` // per-input data, for example a crop or a role
}

// JobUpdate lists what a state transition also records.
type JobUpdate struct {
	Started  bool // set the start time to now
	Finished bool // set the finish time to now
	Error    string
	Meta     json.RawMessage
}

var jobColumns = `id, kind, worker, params, state, created, started, finished, progress, meta, COALESCE(error, ''), ` + ownerOf("owner")

func scanJob(row scanner) (Job, error) {
	var job Job
	var params string
	var progress, meta sql.NullString
	err := row.Scan(&job.ID, &job.Kind, &job.Worker, &params, &job.State, &job.Created,
		&job.Started, &job.Finished, &progress, &meta, &job.Error, &job.Owner)
	job.Params = json.RawMessage(params)
	if progress.Valid {
		job.Progress = json.RawMessage(progress.String)
	}
	if meta.Valid {
		job.Meta = json.RawMessage(meta.String)
	}
	return job, err
}

func nullJSON(raw json.RawMessage) any {
	if raw == nil {
		return nil
	}
	return string(raw)
}

// AddJob stores a job with its inputs at the end of the queue and returns its id.
func (s *Store) AddJob(ctx context.Context, job Job, inputs []Input) (int64, error) {
	ids, err := s.AddJobs(ctx, []Job{job}, inputs)
	if err != nil {
		return 0, err
	}
	return ids[0], nil
}

// AddJobs stores several jobs with the same inputs in one transaction: all or none.
func (s *Store) AddJobs(ctx context.Context, jobs []Job, inputs []Input) ([]int64, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	ids := make([]int64, 0, len(jobs))
	now := s.now().UnixMilli() // one creation time per batch: the frontend groups a batch by it
	for _, job := range jobs {
		id, err := insertJob(ctx, tx, job, inputs, now)
		if err != nil {
			return nil, err
		}
		ids = append(ids, id)
	}
	return ids, tx.Commit()
}

func insertJob(ctx context.Context, tx *sql.Tx, job Job, inputs []Input, now int64) (int64, error) {
	res, err := tx.ExecContext(ctx, `INSERT INTO jobs (kind, worker, params, state, created, owner, position)
		VALUES (?, ?, ?, ?, ?, NULLIF(?, 0), (SELECT COALESCE(MAX(position), 0) + 1 FROM jobs))`,
		job.Kind, job.Worker, string(job.Params), job.State, now, job.Owner)
	if err != nil {
		return 0, err
	}
	id, err := res.LastInsertId()
	if err != nil {
		return 0, err
	}
	for _, in := range inputs {
		if _, err := tx.ExecContext(ctx, `INSERT INTO job_inputs
			(job_id, field, position, item_id, source_job, source_output, data) VALUES (?, ?, ?, ?, ?, ?, ?)`,
			id, in.Field, in.Position, in.ItemID, in.SourceJob, in.SourceOutput, nullJSON(in.Data)); err != nil {
			return 0, err
		}
	}
	return id, nil
}

// Job returns one job with its inputs.
func (s *Store) Job(ctx context.Context, id int64) (Job, error) {
	jobs, err := s.queryJobs(ctx, `WHERE id = ?`, id)
	if err != nil {
		return Job{}, err
	}
	if len(jobs) == 0 {
		return Job{}, ErrNotFound
	}
	return jobs[0], nil
}

// Queued returns the queued jobs with their inputs, in queue order.
func (s *Store) Queued(ctx context.Context) ([]Job, error) {
	return s.queryJobs(ctx, `WHERE state = 'queued' ORDER BY position, id`)
}

// JobsInState returns the jobs in any of the given states, oldest first.
func (s *Store) JobsInState(ctx context.Context, states ...string) ([]Job, error) {
	return s.queryJobs(ctx, `WHERE state IN (`+placeholders(len(states))+`) ORDER BY id`, anys(states)...)
}

// Jobs returns every active job (running ones first, then in queue order) and the
// owner's (0: anyone's) most recent finished jobs, newest first.
func (s *Store) Jobs(ctx context.Context, owner int64, recent int) ([]Job, error) {
	return s.queryJobs(ctx, `WHERE state IN `+activeList+`
		OR id IN (SELECT id FROM jobs WHERE (?1 = 0 OR `+ownerOf("owner")+` = ?1) AND state NOT IN `+activeList+` ORDER BY id DESC LIMIT ?2)
		ORDER BY CASE state WHEN 'running' THEN 0 WHEN 'starting' THEN 1 WHEN 'queued' THEN 2 ELSE 3 END,
		CASE WHEN state = 'queued' THEN position ELSE -id END, id`, owner, recent)
}

// TrainingJobs returns newest training jobs at the SQL source, with one extra
// row for cursor pagination. It never competes with the generic recent-job cap.
// before == 0 selects the first page; limit is the requested page size.
func (s *Store) TrainingJobs(ctx context.Context, owner, before int64, limit int) ([]Job, error) {
	if before < 0 || limit < 1 || limit > 100 {
		return nil, errors.New("invalid training history pagination")
	}
	return s.queryJobs(ctx, `WHERE kind LIKE '%.train' AND (?1 = 0 OR `+ownerOf("owner")+` = ?1)
 AND (?2 = 0 OR id < ?2) ORDER BY id DESC LIMIT ?3`, owner, before, limit+1)
}

func (s *Store) queryJobs(ctx context.Context, where string, args ...any) ([]Job, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT `+jobColumns+` FROM jobs `+where, args...)
	if err != nil {
		return nil, err
	}
	jobs := []Job{}
	byID := map[int64]int{}
	for rows.Next() {
		job, err := scanJob(rows)
		if err != nil {
			rows.Close()
			return nil, err
		}
		job.Inputs = []Input{}
		byID[job.ID] = len(jobs)
		jobs = append(jobs, job)
	}
	rows.Close()
	if err := rows.Err(); err != nil || len(jobs) == 0 {
		return jobs, err
	}
	ids := make([]any, 0, len(jobs))
	for _, job := range jobs {
		ids = append(ids, job.ID)
	}
	rows, err = s.db.QueryContext(ctx, `SELECT job_id, field, position, item_id, source_job, source_output, data
		FROM job_inputs WHERE job_id IN (`+placeholders(len(ids))+`) ORDER BY job_id, rowid`, ids...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var jobID int64
		var in Input
		var data sql.NullString
		if err := rows.Scan(&jobID, &in.Field, &in.Position, &in.ItemID, &in.SourceJob, &in.SourceOutput, &data); err != nil {
			return nil, err
		}
		if data.Valid {
			in.Data = json.RawMessage(data.String)
		}
		job := &jobs[byID[jobID]]
		job.Inputs = append(job.Inputs, in)
	}
	return jobs, rows.Err()
}

// Transition moves a job from one of the given states to a new state, in one
// conditional update, so concurrent changes (for example a cancel) cannot be overwritten.
func (s *Store) Transition(ctx context.Context, id int64, from []string, to string, u JobUpdate) error {
	now := s.now().UnixMilli()
	sets, args := []string{"state = ?"}, []any{to}
	if u.Started {
		sets, args = append(sets, "started = ?"), append(args, now)
	}
	if u.Finished {
		sets, args = append(sets, "finished = ?"), append(args, now)
	}
	if u.Error != "" {
		sets, args = append(sets, "error = ?"), append(args, u.Error)
	}
	if u.Meta != nil {
		sets, args = append(sets, "meta = ?"), append(args, string(u.Meta))
	}
	args = append(append(args, id), anys(from)...)
	err := expectOne(s.db.ExecContext(ctx, `UPDATE jobs SET `+strings.Join(sets, ", ")+
		` WHERE id = ? AND state IN (`+placeholders(len(from))+`)`, args...))
	if errors.Is(err, ErrNotFound) {
		if _, missing := s.Job(ctx, id); missing != nil {
			return missing
		}
		return ErrState
	}
	return err
}

// SetProgress stores the latest progress of a job.
func (s *Store) SetProgress(ctx context.Context, id int64, progress json.RawMessage) error {
	return expectOne(s.db.ExecContext(ctx, `UPDATE jobs SET progress = ? WHERE id = ?`, nullJSON(progress), id))
}

// Move puts a queued job before another queued job, or at the end when before is nil.
func (s *Store) Move(ctx context.Context, id int64, before *int64) error {
	if before != nil && *before == id {
		return nil
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	position := func(job int64) (float64, error) {
		var pos float64
		var state string
		err := tx.QueryRowContext(ctx, `SELECT position, state FROM jobs WHERE id = ?`, job).Scan(&pos, &state)
		if errors.Is(err, sql.ErrNoRows) {
			return 0, ErrNotFound
		} else if err == nil && state != "queued" {
			return 0, ErrState
		}
		return pos, err
	}
	if _, err := position(id); err != nil {
		return err
	}
	var target float64
	if before == nil {
		err = tx.QueryRowContext(ctx, `SELECT COALESCE(MAX(position), 0) + 1 FROM jobs`).Scan(&target)
	} else {
		var next float64
		if next, err = position(*before); err == nil {
			// Halfway between the target and the queued job before it.
			err = tx.QueryRowContext(ctx, `SELECT (COALESCE(MAX(position), ? - 1) + ?) / 2 FROM jobs
				WHERE state = 'queued' AND position < ? AND id != ?`, next, next, next, id).Scan(&target)
		}
	}
	if err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `UPDATE jobs SET position = ? WHERE id = ?`, target, id); err != nil {
		return err
	}
	return tx.Commit()
}

// Retry queues a copy of a finished job, with the same params and inputs.
func (s *Store) Retry(ctx context.Context, id int64) (int64, error) {
	ids, err := s.RetryAll(ctx, []int64{id})
	if err != nil {
		return 0, err
	}
	return ids[0], nil
}

// RetryAll queues copies of finished jobs as one batch (one creation time): all or none.
func (s *Store) RetryAll(ctx context.Context, ids []int64) ([]int64, error) {
	jobs := make([]Job, 0, len(ids))
	for _, id := range ids {
		job, err := s.Job(ctx, id)
		if err != nil {
			return nil, err
		}
		if slices.Contains(ActiveStates, job.State) {
			return nil, ErrState
		}
		for _, in := range job.Inputs {
			if in.ItemID == nil && in.SourceJob == nil {
				return nil, ErrGone
			}
		}
		job.State = "queued"
		jobs = append(jobs, job)
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	copies := make([]int64, 0, len(jobs))
	now := s.now().UnixMilli()
	for _, job := range jobs {
		id, err := insertJob(ctx, tx, job, job.Inputs, now)
		if err != nil {
			return nil, err
		}
		copies = append(copies, id)
	}
	return copies, tx.Commit()
}

// Output returns the item that a job produced as output number n.
func (s *Store) Output(ctx context.Context, jobID int64, n int) (Item, error) {
	item, err := scanItem(s.db.QueryRowContext(ctx, `SELECT `+itemColumns+itemFrom+
		` WHERE items.job_id = ? AND items.output = ?`, jobID, n))
	if errors.Is(err, sql.ErrNoRows) {
		return Item{}, ErrNotFound
	}
	return item, err
}

// placeholders returns "?, ?, ..." for n SQL parameters.
func placeholders(n int) string { return strings.TrimSuffix(strings.Repeat("?, ", n), ", ") }

func anys[T any](values []T) []any {
	out := make([]any, len(values))
	for i, v := range values {
		out[i] = v
	}
	return out
}
