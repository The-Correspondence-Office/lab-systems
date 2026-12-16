package web

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/fstest"
)

func TestServesFilesAndFallsBackToTheApp(t *testing.T) {
	h := handler(fstest.MapFS{
		"index.html":       {Data: []byte("<html>app</html>")},
		"assets/app-1a.js": {Data: []byte("js")},
	})
	get := func(path string) (*http.Response, string) {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("GET", path, nil))
		res := rec.Result()
		body, _ := io.ReadAll(res.Body)
		return res, string(body)
	}
	if res, body := get("/"); body != "<html>app</html>" || res.Header.Get("Cache-Control") != "no-cache" {
		t.Fatalf("index: %q %v", body, res.Header)
	}
	if res, body := get("/assets/app-1a.js"); body != "js" || res.Header.Get("Cache-Control") != "public, max-age=31536000, immutable" {
		t.Fatalf("asset: %q %v", body, res.Header)
	}
	if _, body := get("/gallery/12"); body != "<html>app</html>" {
		t.Fatalf("app route: %q", body)
	}
	if res, _ := get("/assets/missing.js"); res.StatusCode != 404 || res.Header.Get("Cache-Control") != "" {
		t.Fatalf("missing asset: %d", res.StatusCode)
	}
}

func TestWithoutABuildItExplains(t *testing.T) {
	rec := httptest.NewRecorder()
	handler(fstest.MapFS{".gitkeep": {}}).ServeHTTP(rec, httptest.NewRequest("GET", "/", nil))
	if rec.Code != 503 {
		t.Fatalf("no build: %d", rec.Code)
	}
}
