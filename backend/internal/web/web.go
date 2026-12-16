// Package web serves the frontend build (frontend/, built into dist/) from the labd binary.
package web

import (
	"embed"
	"io/fs"
	"net/http"
	"path"
	"strings"
)

//go:embed all:dist
var dist embed.FS

// Handler serves the embedded frontend.
func Handler() http.Handler {
	sub, _ := fs.Sub(dist, "dist")
	return handler(sub)
}

// handler serves files; unknown paths outside /assets/ get index.html, so app routes work on reload.
func handler(files fs.FS) http.Handler {
	server := http.FileServerFS(files)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(path.Clean(r.URL.Path), "/")
		if strings.HasPrefix(name, "assets/") {
			if exists(files, name) { // Vite puts a content hash in every asset name, so they never change
				w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
			}
			server.ServeHTTP(w, r)
			return
		}
		if _, err := fs.Stat(files, "index.html"); err != nil {
			http.Error(w, "the frontend is not built: run npm run build in frontend/", http.StatusServiceUnavailable)
			return
		}
		if name == "" || name == "." || fs.ValidPath(name) && !exists(files, name) {
			w.Header().Set("Cache-Control", "no-cache")
			http.ServeFileFS(w, r, files, "index.html")
			return
		}
		server.ServeHTTP(w, r)
	})
}

func exists(files fs.FS, name string) bool {
	info, err := fs.Stat(files, name)
	return err == nil && !info.IsDir()
}
