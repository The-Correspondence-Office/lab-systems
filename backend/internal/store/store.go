// Package store keeps jobs and items in SQLite.
package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"sort"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

var (
	ErrNotFound = errors.New("not found")
	ErrInUse    = errors.New("an active job, saved character or dialogue scene uses this item")
	ErrState    = errors.New("the job is not in a state that allows this")
	ErrGone     = errors.New("an input item or source job no longer exists")
	ErrExists   = errors.New("already exists")
)

const (
	OriginJob    = "job"
	OriginUpload = "upload"
)

// ActiveStates are the job states that still need their inputs.
var ActiveStates = []string{"queued", "starting", "running"}

// Item is one stored media file: a job result or an upload.
type Item struct {
	ID       int64   `json:"id"`
	JobID    *int64  `json:"job_id"`
	Kind     string  `json:"kind,omitempty"` // the job kind, for results
	Origin   string  `json:"origin"`
	Media    string  `json:"media"`
	MIME     string  `json:"mime"`
	File     string  `json:"-"` // name inside the media folder
	Size     int64   `json:"size"`
	Width    int     `json:"width,omitempty"`
	Height   int     `json:"height,omitempty"`
	Duration float64 `json:"duration,omitempty"`
	Favorite bool    `json:"favorite"`
	Created  int64   `json:"created"` // Unix milliseconds
	Output   int     `json:"output"`  // index among the job's outputs
	Owner    int64   `json:"-"`       // the user; a job result belongs to the job's owner
}

// Filter selects gallery items. Zero values mean "any".
type Filter struct {
	Media     string
	Kind      string
	Origin    string
	Favorites bool
	Query     string // only results whose prompt contains this text (ASCII case is ignored)
	JobID     int64  // only the outputs of this job
	Before    int64  // cursor: only items with a smaller id
	Limit     int
	Owner     int64 // only this user's items
}

type Store struct {
	db  *sql.DB
	now func() time.Time
}

var migrations = []string{`
CREATE TABLE jobs (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	kind TEXT NOT NULL,
	worker TEXT NOT NULL,
	params TEXT NOT NULL,
	state TEXT NOT NULL,
	position REAL NOT NULL DEFAULT 0,
	created INTEGER NOT NULL,
	started INTEGER,
	finished INTEGER,
	progress TEXT,
	meta TEXT,
	error TEXT
);
CREATE INDEX jobs_state ON jobs(state);
CREATE TABLE items (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	job_id INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
	origin TEXT NOT NULL CHECK (origin IN ('job', 'upload')),
	media TEXT NOT NULL CHECK (media IN ('image', 'video', 'audio')),
	mime TEXT NOT NULL,
	file TEXT NOT NULL,
	size INTEGER NOT NULL DEFAULT 0,
	width INTEGER NOT NULL DEFAULT 0,
	height INTEGER NOT NULL DEFAULT 0,
	duration REAL NOT NULL DEFAULT 0,
	favorite INTEGER NOT NULL DEFAULT 0,
	created INTEGER NOT NULL,
	output INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX items_job_output ON items(job_id, output);
CREATE TABLE job_inputs (
	job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
	field TEXT NOT NULL,
	position INTEGER NOT NULL,
	item_id INTEGER REFERENCES items(id) ON DELETE SET NULL,
	source_job INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
	source_output INTEGER NOT NULL DEFAULT 0,
	data TEXT,
	PRIMARY KEY (job_id, field, position)
);
CREATE INDEX job_inputs_item ON job_inputs(item_id);
`, `
CREATE TABLE users (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	name TEXT NOT NULL UNIQUE COLLATE NOCASE,
	password TEXT NOT NULL,
	admin INTEGER NOT NULL DEFAULT 0,
	disabled INTEGER NOT NULL DEFAULT 0,
	created INTEGER NOT NULL
);
CREATE TABLE sessions (
	token TEXT PRIMARY KEY,
	user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
	expires INTEGER NOT NULL
);
CREATE INDEX sessions_user ON sessions(user_id);
CREATE TABLE api_keys (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
	name TEXT NOT NULL,
	prefix TEXT NOT NULL,
	hash TEXT NOT NULL UNIQUE,
	created INTEGER NOT NULL,
	last_used INTEGER
);
`, `
ALTER TABLE jobs ADD COLUMN owner INTEGER REFERENCES users(id);
ALTER TABLE items ADD COLUMN owner INTEGER REFERENCES users(id);
CREATE INDEX jobs_owner ON jobs(owner, id);
CREATE INDEX items_owner ON items(owner, id);
`, `
-- Replace the column in place: dropping items would clear job_inputs.item_id
-- and lose the high-water mark for immutable media URLs.
ALTER TABLE items ADD COLUMN new_media TEXT NOT NULL DEFAULT 'image'
    CHECK (new_media IN ('image', 'video', 'audio', 'mesh'));
UPDATE items SET new_media = media;
ALTER TABLE items DROP COLUMN media;
ALTER TABLE items RENAME COLUMN new_media TO media;
`, `
ALTER TABLE items ADD COLUMN new_media TEXT NOT NULL DEFAULT 'image'
    CHECK (new_media IN ('image', 'video', 'audio', 'mesh') OR (new_media = 'scene' AND origin = 'job'));
UPDATE items SET new_media = media;
ALTER TABLE items DROP COLUMN media;
ALTER TABLE items RENAME COLUMN new_media TO media;
`, `
CREATE TABLE studio (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 owner INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
 kind TEXT NOT NULL,
 revision INTEGER NOT NULL,
 body TEXT NOT NULL
);
CREATE INDEX studio_owner ON studio(owner,kind,id);
`}

// Open opens or creates the database and applies missing migrations.
func Open(path string) (*Store, error) {
	// Immediate transactions take the write lock at BEGIN, so a read-then-write
	// transaction never fails at the upgrade with SQLITE_BUSY.
	dsn := (&url.URL{Scheme: "file", OmitHost: true, Path: path,
		RawQuery: "_pragma=foreign_keys(1)&_pragma=journal_mode(WAL)&_pragma=busy_timeout(5000)&_txlock=immediate"}).String()
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, err
	}
	s := &Store{db: db, now: time.Now}
	if err := s.migrate(); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

func (s *Store) Close() error { return s.db.Close() }

func (s *Store) migrate() error {
	var version int
	if err := s.db.QueryRow("PRAGMA user_version").Scan(&version); err != nil {
		return err
	}
	for i := version; i < len(migrations); i++ {
		tx, err := s.db.Begin()
		if err != nil {
			return err
		}
		if _, err := tx.Exec(migrations[i]); err != nil {
			tx.Rollback()
			return fmt.Errorf("migration %d: %w", i+1, err)
		}
		if _, err := tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", i+1)); err != nil {
			tx.Rollback()
			return err
		}
		if err := tx.Commit(); err != nil {
			return err
		}
	}
	return nil
}

var itemColumns = `items.id, items.job_id, COALESCE(jobs.kind, ''), items.origin, items.media, items.mime,
	items.file, items.size, items.width, items.height, items.duration, items.favorite, items.created, items.output,
	` + itemOwner

const itemFrom = ` FROM items LEFT JOIN jobs ON jobs.id = items.job_id`

// Rows from before accounts existed have no owner: they belong to the first user.
func ownerOf(column string) string { return `COALESCE(` + column + `, (SELECT MIN(id) FROM users), 0)` }

var itemOwner = ownerOf("items.owner")

type scanner interface{ Scan(...any) error }

func scanItem(row scanner) (Item, error) {
	var item Item
	err := row.Scan(&item.ID, &item.JobID, &item.Kind, &item.Origin, &item.Media, &item.MIME,
		&item.File, &item.Size, &item.Width, &item.Height, &item.Duration, &item.Favorite, &item.Created, &item.Output, &item.Owner)
	return item, err
}

// AddItem stores a new item and returns it with its id, kind and creation time.
func (s *Store) AddItem(ctx context.Context, item Item) (Item, error) {
	created := s.now().UnixMilli()
	res, err := s.db.ExecContext(ctx, `INSERT INTO items
		(job_id, origin, media, mime, file, size, width, height, duration, favorite, created, output, owner)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(NULLIF(?, 0), (SELECT owner FROM jobs WHERE id = ?)))`,
		item.JobID, item.Origin, item.Media, item.MIME, item.File, item.Size,
		item.Width, item.Height, item.Duration, item.Favorite, created, item.Output, item.Owner, item.JobID)
	if err != nil {
		return Item{}, err
	}
	id, err := res.LastInsertId()
	if err != nil {
		return Item{}, err
	}
	return s.Item(ctx, id)
}

func (s *Store) Item(ctx context.Context, id int64) (Item, error) {
	item, err := scanItem(s.db.QueryRowContext(ctx, `SELECT `+itemColumns+itemFrom+` WHERE items.id = ?`, id))
	if errors.Is(err, sql.ErrNoRows) {
		return Item{}, ErrNotFound
	}
	return item, err
}

var likeEscaper = strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`)

// Items returns one page of items, newest first, and the cursor for the next page (0 at the end).
func (s *Store) Items(ctx context.Context, f Filter) ([]Item, int64, error) {
	where, args := []string{"1 = 1"}, []any{}
	add := func(cond string, arg any) { where = append(where, cond); args = append(args, arg) }
	if f.Media != "" {
		add("items.media = ?", f.Media)
	}
	if f.Kind != "" {
		add("jobs.kind = ?", f.Kind)
	}
	if f.Origin != "" {
		add("items.origin = ?", f.Origin)
	}
	if f.Favorites {
		add("items.favorite = ?", true)
	}
	if f.Query != "" {
		add(`json_extract(jobs.params, '$.prompt') LIKE ? ESCAPE '\'`, "%"+likeEscaper.Replace(f.Query)+"%")
	}
	if f.JobID > 0 {
		add("items.job_id = ?", f.JobID)
	}
	if f.Before > 0 {
		add("items.id < ?", f.Before)
	}
	if f.Owner > 0 {
		add(itemOwner+" = ?", f.Owner)
	}
	limit := min(f.Limit, 500)
	if limit <= 0 {
		limit = 100
	}
	args = append(args, limit+1)
	rows, err := s.db.QueryContext(ctx, `SELECT `+itemColumns+itemFrom+` WHERE `+
		strings.Join(where, " AND ")+` ORDER BY items.id DESC LIMIT ?`, args...)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()
	items := []Item{}
	for rows.Next() {
		item, err := scanItem(rows)
		if err != nil {
			return nil, 0, err
		}
		items = append(items, item)
	}
	if err := rows.Err(); err != nil {
		return nil, 0, err
	}
	var next int64
	if len(items) > limit {
		items = items[:limit]
		next = items[limit-1].ID
	}
	return items, next, nil
}

func (s *Store) SetFavorite(ctx context.Context, id int64, favorite bool) error {
	return expectOne(s.db.ExecContext(ctx, `UPDATE items SET favorite = ? WHERE id = ?`, favorite, id))
}

var activeList = `('` + strings.Join(ActiveStates, "', '") + `')`

// activeInputs selects item ids that an active job still needs: direct inputs,
// and outputs of other jobs that a linked input points to.
var activeInputs = `SELECT job_inputs.item_id FROM job_inputs JOIN jobs ON jobs.id = job_inputs.job_id
	WHERE job_inputs.item_id IS NOT NULL AND jobs.state IN ` + activeList + `
	UNION SELECT linked.id FROM job_inputs JOIN jobs ON jobs.id = job_inputs.job_id
	JOIN items AS linked ON linked.job_id = job_inputs.source_job AND linked.output = job_inputs.source_output
	WHERE jobs.state IN ` + activeList

// Character references are item IDs. Dialogue lines keep job IDs, including
// unselected takes whose outputs can arrive after the scene was saved.
const studioMedia = `WITH studio_media(id) AS (
 SELECT json_extract(image.value, '$.item') FROM studio, json_each(body, '$.images') AS image
	WHERE kind = 'characters'
	UNION SELECT json_extract(body, '$.mesh') FROM studio WHERE kind = 'characters'
	UNION SELECT json_extract(body, '$.reference') FROM studio WHERE kind = 'characters'
	UNION SELECT items.id FROM studio, json_each(body, '$.lines') AS line,
		json_each(line.value, '$.jobs') AS take JOIN items ON items.job_id = take.value
	WHERE kind = 'dialogue'
) `

// deletedColumns are the item columns after DELETE ... RETURNING (no job join, so no kind).
var deletedColumns = `id, job_id, '', origin, media, mime, file, size, width, height, duration, favorite, created, output, ` + ownerOf("owner")

// deleteItems deletes the items matched by cond in one statement, so no concurrent change slips in between.
func (s *Store) deleteItems(ctx context.Context, cond string, args ...any) ([]Item, error) {
	rows, err := s.db.QueryContext(ctx, studioMedia+`DELETE FROM items
		WHERE id NOT IN (SELECT id FROM studio_media WHERE id IS NOT NULL)
		AND `+cond+` RETURNING `+deletedColumns, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	deleted := []Item{}
	for rows.Next() {
		item, err := scanItem(rows)
		if err != nil {
			return nil, err
		}
		deleted = append(deleted, item)
	}
	sort.Slice(deleted, func(i, j int) bool { return deleted[i].ID < deleted[j].ID })
	return deleted, rows.Err()
}

// DeleteItem removes an item and returns it, so the caller can delete its files.
func (s *Store) DeleteItem(ctx context.Context, id int64) (Item, error) {
	deleted, err := s.deleteItems(ctx, `id = ?1 AND id NOT IN (`+activeInputs+`)`, id)
	if err != nil {
		return Item{}, err
	}
	if len(deleted) == 1 {
		return deleted[0], nil
	}
	if _, err := s.Item(ctx, id); err != nil {
		return Item{}, err
	}
	return Item{}, ErrInUse
}

// Prune deletes the owner's (0: anyone's) job results with id <= through that are not favorites, and returns them (oldest
// first). It keeps uploads, saved studio media, and the inputs of active jobs and of jobs that still have a kept result.
func (s *Store) Prune(ctx context.Context, owner, through int64) ([]Item, error) {
	return s.deleteItems(ctx, `id <= ?1 AND (?2 = 0 OR `+ownerOf("owner")+` = ?2) AND favorite = 0 AND origin = 'job'
		AND id NOT IN (`+activeInputs+`)
		AND id NOT IN (
			SELECT job_inputs.item_id FROM job_inputs JOIN items AS result ON result.job_id = job_inputs.job_id
			WHERE job_inputs.item_id IS NOT NULL AND (result.favorite = 1 OR result.id > ?1 OR result.id IN (SELECT id FROM studio_media)))`, through, owner)
}

func expectOne(res sql.Result, err error) error {
	if err != nil {
		return err
	}
	n, err := res.RowsAffected()
	if err != nil {
		return err
	}
	if n == 0 {
		return ErrNotFound
	}
	return nil
}
