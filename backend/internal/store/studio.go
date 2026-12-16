package store

import (
	"context"
	"encoding/json"
	"errors"
)

var ErrRevision = errors.New("this record changed; reload before editing")

type Record struct {
	ID       int64 `json:"id"`
	Revision int64 `json:"revision"`
}

func (s *Store) Records(ctx context.Context, owner int64, kind string, id int64) ([]json.RawMessage, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT body FROM studio WHERE owner=? AND kind=? AND (?=0 OR id=?) ORDER BY id DESC`, owner, kind, id, id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []json.RawMessage{}
	for rows.Next() {
		var body string
		if err := rows.Scan(&body); err != nil {
			return nil, err
		}
		out = append(out, json.RawMessage(body))
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if id != 0 && len(out) == 0 {
		return nil, ErrNotFound
	}
	return out, nil
}

// WriteRecord stores a scene and its new jobs together. A stale edit never queues a take.
func (s *Store) WriteRecord(ctx context.Context, owner int64, kind string, key Record, jobs []Job, inputs []Input, encode func(Record, []int64) ([]byte, error)) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if key.ID == 0 {
		res, err := tx.ExecContext(ctx, `INSERT INTO studio(owner,kind,revision,body) VALUES(?,?,0,'')`, owner, kind)
		if err != nil {
			return err
		}
		key.ID, err = res.LastInsertId()
		if err != nil {
			return err
		}
	}
	query := `UPDATE studio SET revision=revision+1 WHERE owner=? AND kind=? AND id=? AND revision=?`
	if encode == nil {
		query = `DELETE FROM studio WHERE owner=? AND kind=? AND id=? AND revision=?`
	}
	res, err := tx.ExecContext(ctx, query, owner, kind, key.ID, key.Revision)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n != 1 {
		return ErrRevision
	}
	if encode == nil {
		return tx.Commit()
	}
	key.Revision++
	ids := make([]int64, len(jobs))
	now := s.now().UnixMilli()
	for i, j := range jobs {
		ids[i], err = insertJob(ctx, tx, j, inputs, now)
		if err != nil {
			return err
		}
	}
	body, err := encode(key, ids)
	if err != nil {
		return err
	}
	if _, err = tx.ExecContext(ctx, `UPDATE studio SET body=? WHERE id=?`, string(body), key.ID); err != nil {
		return err
	}
	return tx.Commit()
}
