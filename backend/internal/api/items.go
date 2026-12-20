package api

import (
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"path"
	"strings"

	"labd/internal/library"
	"labd/internal/media"
	"labd/internal/store"
)

var maxUploadBytes int64 = 2 << 30 // a variable so tests can lower it

func (s *Server) itemRoutes() {
	s.mux.HandleFunc("POST /api/uploads", s.upload)
	s.mux.HandleFunc("GET /api/items", s.listItems)
	s.mux.HandleFunc("GET /api/items/{id}", s.getItem)
	s.mux.HandleFunc("GET /api/items/{id}/material.zip", s.materialZip)
	s.mux.HandleFunc("PUT /api/items/{id}/favorite", s.setFavorite)
	s.mux.HandleFunc("DELETE /api/items/{id}", s.deleteItem)
	s.mux.HandleFunc("POST /api/items/prune", s.prune)
	s.mux.HandleFunc("GET /media/{id}", s.serveMedia)
	s.mux.HandleFunc("GET /media/{id}/{filename}", s.serveMedia)
	s.mux.HandleFunc("GET /thumbs/{id}", s.serveThumb)
}

// itemView is an item as the frontend sees it.
type itemView struct {
	store.Item
	URL   string  `json:"url"`
	Thumb *string `json:"thumb"` // null for audio and meshes
}

func view(item store.Item) itemView {
	v := itemView{Item: item, URL: fmt.Sprintf("/media/%d", item.ID)}
	if media.Kind(item.Media).HasThumbnail() {
		thumb := fmt.Sprintf("/thumbs/%d", item.ID)
		v.Thumb = &thumb
	}
	return v
}

func views(items []store.Item) []itemView {
	out := make([]itemView, len(items))
	for i, item := range items {
		out[i] = view(item)
	}
	return out
}

func (s *Server) upload(w http.ResponseWriter, r *http.Request) {
	tmp, err := s.lib.TempFile()
	if err != nil {
		fail(w, err)
		return
	}
	defer os.Remove(tmp.Name()) // a no-op after a successful import
	_, err = io.Copy(tmp, http.MaxBytesReader(w, r.Body, maxUploadBytes))
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		writeError(w, http.StatusRequestEntityTooLarge, "the upload is too large")
		return
	} else if err != nil {
		writeError(w, http.StatusBadRequest, "upload failed: "+err.Error())
		return
	}
	item, err := s.lib.Import(r.Context(), tmp.Name(), store.Item{Origin: store.OriginUpload, Owner: currentUser(r).ID})
	if errors.Is(err, media.ErrUnsupported) {
		writeError(w, http.StatusUnsupportedMediaType, "unsupported file: use an image, video, audio file or standalone GLB mesh")
		return
	} else if err != nil {
		fail(w, err)
		return
	}
	s.publishTo(currentUser(r).ID, "item", item.ID)
	writeJSON(w, http.StatusCreated, view(item))
}

// parseFilter reads the gallery query parameters.
func parseFilter(q url.Values) (store.Filter, error) {
	f := store.Filter{Media: q.Get("media"), Kind: q.Get("kind"), Origin: q.Get("origin"), Query: strings.TrimSpace(q.Get("q"))}
	if len(f.Query) > 200 {
		return f, badRequest("q must be at most 200 bytes")
	}
	switch q.Get("favorites") {
	case "", "0":
	case "1":
		f.Favorites = true
	default:
		return f, badRequest("favorites must be 0 or 1")
	}
	switch f.Media {
	case "", "image", "video", "audio", "mesh", "scene":
	default:
		return f, badRequest("media must be image, video, audio, mesh or scene")
	}
	switch f.Origin {
	case "", store.OriginJob, store.OriginUpload:
	default:
		return f, badRequest("origin must be job or upload")
	}
	var ok bool
	if raw := q.Get("before"); raw != "" {
		if f.Before, ok = positiveInt(raw); !ok {
			return f, badRequest("before must be a positive integer")
		}
	}
	if raw := q.Get("limit"); raw != "" {
		limit, ok := positiveInt(raw)
		if !ok {
			return f, badRequest("limit must be a positive integer")
		}
		f.Limit = int(min(limit, 500))
	}
	return f, nil
}

func (s *Server) listItems(w http.ResponseWriter, r *http.Request) {
	filter, err := parseFilter(r.URL.Query())
	if err != nil {
		fail(w, err)
		return
	}
	filter.Owner = currentUser(r).ID
	items, next, err := s.lib.Store.Items(r.Context(), filter)
	if err != nil {
		fail(w, err)
		return
	}
	page := views(items)
	var cursor *int64
	if next > 0 {
		cursor = &next
	}
	writeJSON(w, http.StatusOK, map[string]any{"items": page, "next": cursor})
}

// itemFor loads the user's item named in the path. It answers the client itself on failure;
// another user's item is not found.
func (s *Server) itemFor(w http.ResponseWriter, r *http.Request) (store.Item, bool) {
	id, ok := pathID(r, "id")
	if !ok {
		writeError(w, http.StatusNotFound, "item not found")
		return store.Item{}, false
	}
	item, err := s.lib.Store.Item(r.Context(), id)
	if err = owned(r.Context(), err, item.Owner); errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "item not found")
		return store.Item{}, false
	} else if err != nil {
		fail(w, err)
		return store.Item{}, false
	}
	return item, true
}

func (s *Server) getItem(w http.ResponseWriter, r *http.Request) {
	item, ok := s.itemFor(w, r)
	if !ok {
		return
	}
	out := struct {
		itemView
		Job *store.Job `json:"job,omitempty"` // the job that made it, for "reuse settings"
	}{itemView: view(item)}
	if item.JobID != nil {
		job, err := s.lib.Store.Job(r.Context(), *item.JobID)
		if err == nil {
			out.Job = &job
		} else if !errors.Is(err, store.ErrNotFound) {
			log.Printf("item %d: job %d: %v", item.ID, *item.JobID, err)
		}
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *Server) setFavorite(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Favorite *bool `json:"favorite"`
	}
	item, ok := s.itemFor(w, r)
	if !ok || !readJSON(w, r, &body) {
		return
	}
	id := item.ID
	if body.Favorite == nil {
		writeError(w, http.StatusBadRequest, "favorite must be true or false")
		return
	}
	err := s.lib.Store.SetFavorite(r.Context(), id, *body.Favorite)
	if errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "item not found")
		return
	} else if err != nil {
		fail(w, err)
		return
	}
	s.publishTo(currentUser(r).ID, "item", id)
	writeJSON(w, http.StatusOK, map[string]bool{"favorite": *body.Favorite})
}

func (s *Server) deleteItem(w http.ResponseWriter, r *http.Request) {
	item, ok := s.itemFor(w, r)
	if !ok {
		return
	}
	id := item.ID
	_, err := s.lib.Delete(r.Context(), id)
	switch {
	case errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, "item not found")
	case errors.Is(err, store.ErrInUse):
		writeError(w, http.StatusConflict, err.Error())
	case err != nil:
		fail(w, err)
	default:
		s.publishTo(currentUser(r).ID, "item", id)
		writeJSON(w, http.StatusOK, map[string]bool{"deleted": true})
	}
}

func (s *Server) prune(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Through int64 `json:"through"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if body.Through <= 0 {
		writeError(w, http.StatusBadRequest, "through must be an item id")
		return
	}
	n, err := s.lib.Prune(r.Context(), currentUser(r).ID, body.Through)
	if err != nil {
		fail(w, err)
		return
	}
	if n > 0 {
		s.publishTo(currentUser(r).ID, "item")
	}
	writeJSON(w, http.StatusOK, map[string]int{"deleted": n})
}

// serveFile sends an immutable file (item ids are never reused) with range support.
func serveFile(w http.ResponseWriter, r *http.Request, path, contentType string) {
	serveContent(w, r, path, contentType, "")
}

func serveContent(w http.ResponseWriter, r *http.Request, file, contentType, member string) {
	f, err := os.Open(file)
	if err != nil {
		writeError(w, http.StatusNotFound, "file not found")
		return
	}
	defer f.Close()
	stat, err := f.Stat()
	if err != nil {
		fail(w, err)
		return
	}
	var content io.ReadSeeker = f
	if member != "" {
		content, err = media.SceneFile(f, stat.Size(), member)
		if err != nil {
			writeError(w, 404, "file not found")
			return
		}
		contentType = map[string]string{".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png", ".mp4": "video/mp4"}[path.Ext(member)]
		if contentType == "" {
			contentType = "application/octet-stream"
		}
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Add("Vary", "Cookie, Authorization")
	w.Header().Set("Cache-Control", "private, max-age=31536000, immutable") // private: files belong to one user
	w.Header().Set("X-Content-Type-Options", "nosniff")
	http.ServeContent(w, r, "", stat.ModTime(), content)
}

func (s *Server) serveMedia(w http.ResponseWriter, r *http.Request) {
	if item, ok := s.itemFor(w, r); ok {
		if name := r.PathValue("filename"); name != "" {
			if item.Media != string(media.Scene) {
				writeError(w, 404, "file not found")
				return
			}
			serveContent(w, r, s.lib.MediaPath(item), "", name)
			return
		}
		if item.Media == string(media.Scene) {
			w.Header().Set("Content-Disposition", `attachment; filename="scene.zip"`)
		}
		if item.Media == string(media.Mesh) {
			w.Header().Set("Content-Disposition", fmt.Sprintf(`inline; filename="%d.glb"`, item.ID))
		}
		serveFile(w, r, s.lib.MediaPath(item), item.MIME)
	}
}

func (s *Server) serveThumb(w http.ResponseWriter, r *http.Request) {
	item, ok := s.itemFor(w, r)
	if !ok {
		return
	}
	if item.Media == string(media.Scene) {
		serveContent(w, r, s.lib.MediaPath(item), "", "preview.jpg")
		return
	}
	path, err := s.lib.Thumb(r.Context(), item)
	if errors.Is(err, library.ErrNoThumb) {
		writeError(w, http.StatusNotFound, "this item has no thumbnail")
		return
	} else if err != nil {
		fail(w, err)
		return
	}
	serveFile(w, r, path, "image/jpeg")
}
