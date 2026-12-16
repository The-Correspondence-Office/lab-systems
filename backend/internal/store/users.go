package store

import (
	"context"
	"database/sql"
	"errors"
	"log"
	"strings"
	"time"
)

type User struct {
	ID       int64  `json:"id"`
	Name     string `json:"name"`
	Admin    bool   `json:"admin"`
	Disabled bool   `json:"disabled"`
	Created  int64  `json:"created"`
}

// UserUpdate changes only the fields that are set.
type UserUpdate struct {
	Password    *string // the hash; ends every session except KeepSession
	Admin       *bool
	Disabled    *bool  // true ends every session
	KeepSession string // the session hash of a user who changes their own password
	RevokeKeys  bool   // with Password: a reset also revokes the API keys
}

type APIKey struct {
	ID       int64  `json:"id"`
	Name     string `json:"name"`
	Prefix   string `json:"prefix"`
	Created  int64  `json:"created"`
	LastUsed int64  `json:"last_used,omitempty"`
}

const userColumns = `users.id, users.name, users.admin, users.disabled, users.created`

func scanUser(row scanner, extra ...any) (User, error) {
	var u User
	err := row.Scan(append([]any{&u.ID, &u.Name, &u.Admin, &u.Disabled, &u.Created}, extra...)...)
	if errors.Is(err, sql.ErrNoRows) {
		return User{}, ErrNotFound
	}
	return u, err
}

func (s *Store) CreateUser(ctx context.Context, name, hash string, admin bool) (User, error) {
	res, err := s.db.ExecContext(ctx, `INSERT INTO users (name, password, admin, created) VALUES (?, ?, ?, ?)`,
		name, hash, admin, s.now().UnixMilli())
	if err != nil {
		if strings.Contains(err.Error(), "UNIQUE") {
			return User{}, ErrExists
		}
		return User{}, err
	}
	id, _ := res.LastInsertId()
	return s.User(ctx, id)
}

// FirstUser owns the data from before accounts existed (ErrNotFound: no users yet).
func (s *Store) FirstUser(ctx context.Context) (int64, error) {
	var id int64
	err := s.db.QueryRowContext(ctx, `SELECT id FROM users ORDER BY id LIMIT 1`).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, ErrNotFound
	}
	return id, err
}

func (s *Store) User(ctx context.Context, id int64) (User, error) {
	return scanUser(s.db.QueryRowContext(ctx, `SELECT `+userColumns+` FROM users WHERE id = ?`, id))
}

// UserByName also returns the password hash. Names compare without case.
func (s *Store) UserByName(ctx context.Context, name string) (User, string, error) {
	var hash string
	u, err := scanUser(s.db.QueryRowContext(ctx, `SELECT `+userColumns+`, password FROM users WHERE name = ?`, name), &hash)
	return u, hash, err
}

func (s *Store) Users(ctx context.Context) ([]User, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT `+userColumns+` FROM users ORDER BY id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	users := []User{}
	for rows.Next() {
		u, err := scanUser(rows)
		if err != nil {
			return nil, err
		}
		users = append(users, u)
	}
	return users, rows.Err()
}

// UpdateUser changes a user in one transaction, with the session and key ends that go with it.
func (s *Store) UpdateUser(ctx context.Context, id int64, u UserUpdate) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	res, err := tx.ExecContext(ctx, `UPDATE users SET password = COALESCE(?, password), admin = COALESCE(?, admin),
		disabled = COALESCE(?, disabled) WHERE id = ?`, u.Password, u.Admin, u.Disabled, id)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return ErrNotFound
	}
	if (u.Disabled != nil && *u.Disabled) || u.Password != nil {
		if _, err := tx.ExecContext(ctx, `DELETE FROM sessions WHERE user_id = ? AND token != ?`, id, u.KeepSession); err != nil {
			return err
		}
	}
	if u.Password != nil && u.RevokeKeys {
		if _, err := tx.ExecContext(ctx, `DELETE FROM api_keys WHERE user_id = ?`, id); err != nil {
			return err
		}
	}
	return tx.Commit()
}

// CreateSession stores the hash of a session token.
func (s *Store) CreateSession(ctx context.Context, userID int64, hash string, life time.Duration) error {
	now := s.now()
	_, err := s.db.ExecContext(ctx, `DELETE FROM sessions WHERE expires <= ?`, now.UnixMilli())
	if err == nil {
		_, err = s.db.ExecContext(ctx, `INSERT INTO sessions (token, user_id, expires) VALUES (?, ?, ?)`,
			hash, userID, now.Add(life).UnixMilli())
	}
	return err
}

// SessionUser is the enabled user of an unexpired session.
func (s *Store) SessionUser(ctx context.Context, hash string) (User, error) {
	return scanUser(s.db.QueryRowContext(ctx, `SELECT `+userColumns+` FROM sessions JOIN users ON users.id = sessions.user_id
		WHERE sessions.token = ? AND sessions.expires > ? AND NOT users.disabled`, hash, s.now().UnixMilli()))
}

func (s *Store) DeleteSession(ctx context.Context, hash string) error {
	_, err := s.db.ExecContext(ctx, `DELETE FROM sessions WHERE token = ?`, hash)
	return err
}

func (s *Store) CreateKey(ctx context.Context, userID int64, name, prefix, hash string) (APIKey, error) {
	created := s.now().UnixMilli()
	res, err := s.db.ExecContext(ctx, `INSERT INTO api_keys (user_id, name, prefix, hash, created) VALUES (?, ?, ?, ?, ?)`,
		userID, name, prefix, hash, created)
	if err != nil {
		return APIKey{}, err
	}
	id, _ := res.LastInsertId()
	return APIKey{ID: id, Name: name, Prefix: prefix, Created: created}, nil
}

func (s *Store) Keys(ctx context.Context, userID int64) ([]APIKey, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT id, name, prefix, created, COALESCE(last_used, 0) FROM api_keys
		WHERE user_id = ? ORDER BY id`, userID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	keys := []APIKey{}
	for rows.Next() {
		var k APIKey
		if err := rows.Scan(&k.ID, &k.Name, &k.Prefix, &k.Created, &k.LastUsed); err != nil {
			return nil, err
		}
		keys = append(keys, k)
	}
	return keys, rows.Err()
}

func (s *Store) DeleteKey(ctx context.Context, userID, id int64) error {
	res, err := s.db.ExecContext(ctx, `DELETE FROM api_keys WHERE id = ? AND user_id = ?`, id, userID)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return ErrNotFound
	}
	return nil
}

// KeyUser is the enabled user of an API key. It records the use at most once a minute.
func (s *Store) KeyUser(ctx context.Context, hash string) (User, error) {
	var keyID int64
	u, err := scanUser(s.db.QueryRowContext(ctx, `SELECT `+userColumns+`, api_keys.id FROM api_keys
		JOIN users ON users.id = api_keys.user_id WHERE api_keys.hash = ? AND NOT users.disabled`, hash), &keyID)
	if err != nil {
		return User{}, err
	}
	now := s.now().UnixMilli()
	if _, err := s.db.ExecContext(ctx, `UPDATE api_keys SET last_used = ? WHERE id = ? AND (last_used IS NULL OR last_used < ?)`,
		now, keyID, now-60_000); err != nil {
		log.Printf("record API key use: %v", err) // only a statistic: the request goes on
	}
	return u, nil
}
