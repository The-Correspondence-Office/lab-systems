package api

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"time"

	"labd/internal/auth"
	"labd/internal/store"
)

const (
	sessionCookie = "lab_session"
	sessionLife   = 30 * 24 * time.Hour
)

type userKey struct{}

// currentUser is the user the request was authenticated as.
func currentUser(r *http.Request) store.User { return userIn(r.Context()) }

func userIn(ctx context.Context) store.User {
	u, _ := ctx.Value(userKey{}).(store.User)
	return u
}

// public paths need no user: the login, the docs and the frontend (it shows the login form).
func public(path string) bool {
	switch {
	case path == "/api/auth/login", path == "/api/auth/logout", path == "/api/openapi.json", path == "/api/docs", strings.HasPrefix(path, "/api/docs/"):
		return true
	}
	return !strings.HasPrefix(path, "/api/") && !strings.HasPrefix(path, "/media/") && !strings.HasPrefix(path, "/thumbs/")
}

// authenticate finds the user of an API key (Authorization: Bearer) or else of the session cookie.
func (s *Server) authenticate(r *http.Request) (store.User, error) {
	ctx := r.Context()
	if header := r.Header.Get("Authorization"); header != "" {
		scheme, key, _ := strings.Cut(header, " ")
		if !strings.EqualFold(scheme, "Bearer") {
			return store.User{}, store.ErrNotFound
		}
		return s.lib.Store.KeyUser(ctx, auth.HashToken(key))
	}
	cookie, err := r.Cookie(sessionCookie)
	if err != nil {
		return store.User{}, store.ErrNotFound
	}
	return s.lib.Store.SessionUser(ctx, auth.HashToken(cookie.Value))
}

func (s *Server) withUser(w http.ResponseWriter, r *http.Request) (*http.Request, bool) {
	if public(r.URL.Path) {
		return r, true
	}
	u, err := s.authenticate(r)
	if errors.Is(err, store.ErrNotFound) {
		w.Header().Set("WWW-Authenticate", `Bearer realm="lab"`)
		writeError(w, http.StatusUnauthorized, "log in or send an API key")
		return nil, false
	} else if err != nil {
		fail(w, err)
		return nil, false
	}
	return r.WithContext(context.WithValue(r.Context(), userKey{}, u)), true
}

// requireAdmin answers 403 for users who are not admins.
func requireAdmin(w http.ResponseWriter, r *http.Request) bool {
	if !currentUser(r).Admin {
		writeError(w, http.StatusForbidden, "only admins can do this")
		return false
	}
	return true
}

func validPassword(p string) error {
	if len(p) < 8 || len(p) > 256 {
		return badRequest("passwords need 8 to 256 bytes")
	}
	return nil
}

func (s *Server) authRoutes() {
	s.mux.HandleFunc("POST /api/auth/login", s.login)
	s.mux.HandleFunc("POST /api/auth/logout", s.logout)
	s.mux.HandleFunc("GET /api/auth/me", func(w http.ResponseWriter, r *http.Request) { writeJSON(w, http.StatusOK, currentUser(r)) })
	s.mux.HandleFunc("PUT /api/auth/password", s.changePassword)
	s.mux.HandleFunc("GET /api/auth/keys", s.listKeys)
	s.mux.HandleFunc("POST /api/auth/keys", s.createKey)
	s.mux.HandleFunc("DELETE /api/auth/keys/{id}", s.deleteKey)
	s.mux.HandleFunc("GET /api/users", s.listUsers)
	s.mux.HandleFunc("POST /api/users", s.createUser)
	s.mux.HandleFunc("PUT /api/users/{id}", s.updateUser)
}

func (s *Server) login(w http.ResponseWriter, r *http.Request) {
	var body struct{ Name, Password string }
	if !readJSON(w, r, &body) {
		return
	}
	u, hash, err := s.lib.Store.UserByName(r.Context(), body.Name)
	if errors.Is(err, store.ErrNotFound) {
		auth.Waste(body.Password)
	} else if err != nil {
		fail(w, err)
		return
	}
	if err != nil || u.Disabled || !auth.CheckPassword(hash, body.Password) {
		writeError(w, http.StatusUnauthorized, "wrong name or password")
		return
	}
	token, tokenHash := auth.NewToken("")
	if err := s.lib.Store.CreateSession(r.Context(), u.ID, tokenHash, sessionLife); err != nil {
		fail(w, err)
		return
	}
	setSession(w, r, token, int(sessionLife.Seconds()))
	writeJSON(w, http.StatusOK, u)
}

// setSession sets the session cookie; maxAge -1 deletes it.
func setSession(w http.ResponseWriter, r *http.Request, token string, maxAge int) {
	http.SetCookie(w, &http.Cookie{Name: sessionCookie, Value: token, Path: "/", MaxAge: maxAge,
		HttpOnly: true, SameSite: http.SameSiteStrictMode, Secure: secure(r)})
}

func (s *Server) logout(w http.ResponseWriter, r *http.Request) {
	if cookie, err := r.Cookie(sessionCookie); err == nil {
		if err := s.lib.Store.DeleteSession(r.Context(), auth.HashToken(cookie.Value)); err != nil {
			fail(w, err)
			return
		}
	}
	setSession(w, r, "", -1)
	w.WriteHeader(http.StatusNoContent)
}

// changePassword needs the current password and ends every other session.
func (s *Server) changePassword(w http.ResponseWriter, r *http.Request) {
	var body struct{ Current, New string }
	if !readJSON(w, r, &body) {
		return
	}
	u := currentUser(r)
	_, hash, err := s.lib.Store.UserByName(r.Context(), u.Name)
	if err != nil {
		fail(w, err)
		return
	}
	if !auth.CheckPassword(hash, body.Current) {
		writeError(w, http.StatusForbidden, "the current password is wrong")
		return
	}
	if err := validPassword(body.New); err != nil {
		fail(w, err)
		return
	}
	update := store.UserUpdate{Password: new(auth.HashPassword(body.New))}
	if cookie, err := r.Cookie(sessionCookie); err == nil {
		update.KeepSession = auth.HashToken(cookie.Value)
	}
	if err := s.lib.Store.UpdateUser(r.Context(), u.ID, update); err != nil {
		fail(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) listKeys(w http.ResponseWriter, r *http.Request) {
	keys, err := s.lib.Store.Keys(r.Context(), currentUser(r).ID)
	if err != nil {
		fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"keys": keys})
}

// createKey returns the key once; only its hash is stored.
func (s *Server) createKey(w http.ResponseWriter, r *http.Request) {
	var body struct{ Name string }
	if !readJSON(w, r, &body) {
		return
	}
	body.Name = strings.TrimSpace(body.Name)
	if body.Name == "" || len(body.Name) > 80 {
		writeError(w, http.StatusBadRequest, "key names need 1 to 80 bytes")
		return
	}
	key, hash := auth.NewToken(auth.KeyPrefix)
	k, err := s.lib.Store.CreateKey(r.Context(), currentUser(r).ID, body.Name, auth.KeyHint(key), hash)
	if err != nil {
		fail(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, struct {
		store.APIKey
		Key string `json:"key"`
	}{k, key})
}

func (s *Server) deleteKey(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(r, "id")
	if !ok {
		writeError(w, http.StatusNotFound, "not found")
		return
	}
	switch err := s.lib.Store.DeleteKey(r.Context(), currentUser(r).ID, id); {
	case errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, "not found")
	case err != nil:
		fail(w, err)
	default:
		w.WriteHeader(http.StatusNoContent)
	}
}

func (s *Server) listUsers(w http.ResponseWriter, r *http.Request) {
	if !requireAdmin(w, r) {
		return
	}
	users, err := s.lib.Store.Users(r.Context())
	if err != nil {
		fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"users": users})
}

func (s *Server) createUser(w http.ResponseWriter, r *http.Request) {
	if !requireAdmin(w, r) {
		return
	}
	var body struct {
		Name, Password string
		Admin          bool
	}
	if !readJSON(w, r, &body) {
		return
	}
	if !auth.ValidName(body.Name) {
		writeError(w, http.StatusBadRequest, "names need 1 to 40 letters, digits, dots, dashes or underscores")
		return
	}
	if err := validPassword(body.Password); err != nil {
		fail(w, err)
		return
	}
	u, err := s.lib.Store.CreateUser(r.Context(), body.Name, auth.HashPassword(body.Password), body.Admin)
	switch {
	case errors.Is(err, store.ErrExists):
		writeError(w, http.StatusConflict, "this name is taken")
	case err != nil:
		fail(w, err)
	default:
		writeJSON(w, http.StatusCreated, u)
	}
}

// updateUser sets a new password (a reset: it ends the sessions and revokes the API keys), the admin flag
// or the disabled flag. Admins cannot lock themselves out.
func (s *Server) updateUser(w http.ResponseWriter, r *http.Request) {
	if !requireAdmin(w, r) {
		return
	}
	id, ok := pathID(r, "id")
	if !ok {
		writeError(w, http.StatusNotFound, "not found")
		return
	}
	var body struct {
		Password        *string
		Admin, Disabled *bool
	}
	if !readJSON(w, r, &body) {
		return
	}
	if id == currentUser(r).ID && ((body.Admin != nil && !*body.Admin) || (body.Disabled != nil && *body.Disabled)) {
		writeError(w, http.StatusBadRequest, "you cannot remove your own admin rights or disable yourself")
		return
	}
	update := store.UserUpdate{Admin: body.Admin, Disabled: body.Disabled, RevokeKeys: true}
	if body.Password != nil {
		if err := validPassword(*body.Password); err != nil {
			fail(w, err)
			return
		}
		update.Password = new(auth.HashPassword(*body.Password))
	}
	switch err := s.lib.Store.UpdateUser(r.Context(), id, update); {
	case errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, "not found")
	case err != nil:
		fail(w, err)
	default:
		w.WriteHeader(http.StatusNoContent)
	}
}
