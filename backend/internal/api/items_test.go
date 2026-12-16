package api

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"testing"

	"labd/internal/auth"
	"labd/internal/events"
	"labd/internal/library"
	"labd/internal/store"
	"labd/internal/testmedia"
)

type fixture struct {
	t     *testing.T
	lib   *library.Library
	srv   *httptest.Server
	admin testUser // requests go out as this user unless they set Authorization
}

type testUser struct {
	store.User
	key string
}

func newFixture(t *testing.T) *fixture { return newFixtureWith(t, func(*Options) {}) }

func newFixtureWith(t *testing.T, configure func(*Options)) *fixture {
	t.Helper()
	testmedia.Need(t)
	lib, err := library.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { lib.Close() })
	opts := Options{Lib: lib, Hosts: []string{"lab.example"}}
	configure(&opts)
	srv := httptest.NewServer(New(opts))
	t.Cleanup(srv.Close)
	f := &fixture{t: t, lib: lib, srv: srv}
	f.admin = f.addUser("admin", "admin password", true)
	return f
}

// addUser makes a user with an API key.
func (f *fixture) addUser(name, password string, admin bool) testUser {
	f.t.Helper()
	auth.Iterations = 1000
	ctx := context.Background()
	u, err := f.lib.Store.CreateUser(ctx, name, auth.HashPassword(password), admin)
	if err != nil {
		f.t.Fatal(err)
	}
	key, hash := auth.NewToken(auth.KeyPrefix)
	if _, err := f.lib.Store.CreateKey(ctx, u.ID, "test", auth.KeyHint(key), hash); err != nil {
		f.t.Fatal(err)
	}
	return testUser{u, key}
}

// as is the fixture acting as user u.
func (f *fixture) as(u testUser) *fixture { g := *f; g.admin = u; return &g }

func (f *fixture) do(method, path string, body io.Reader, headers ...string) (*http.Response, []byte) {
	f.t.Helper()
	req, _ := http.NewRequest(method, f.srv.URL+path, body)
	req.Header.Set("Authorization", "Bearer "+f.admin.key)
	for i := 0; i+1 < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
		if headers[i+1] == "" {
			req.Header.Del(headers[i])
		}
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		f.t.Fatal(err)
	}
	defer res.Body.Close()
	data, _ := io.ReadAll(res.Body)
	return res, data
}

func (f *fixture) json(method, path string, body any) (int, map[string]any) {
	f.t.Helper()
	var reader io.Reader
	if body != nil {
		data, _ := json.Marshal(body)
		reader = bytes.NewReader(data)
	}
	res, data := f.do(method, path, reader, "Content-Type", "application/json")
	out := map[string]any{}
	json.Unmarshal(data, &out)
	return res.StatusCode, out
}

func (f *fixture) upload(path string) map[string]any {
	f.t.Helper()
	data, _ := os.ReadFile(path)
	res, body := f.do("POST", "/api/uploads", bytes.NewReader(data))
	if res.StatusCode != http.StatusCreated {
		f.t.Fatalf("upload: %d %s", res.StatusCode, body)
	}
	out := map[string]any{}
	json.Unmarshal(body, &out)
	return out
}

func listIDs(t *testing.T, out map[string]any) []float64 {
	t.Helper()
	ids := []float64{}
	for _, item := range out["items"].([]any) {
		ids = append(ids, item.(map[string]any)["id"].(float64))
	}
	return ids
}

func TestUploadListAndServe(t *testing.T) {
	f := newFixture(t)
	item := f.upload(testmedia.PNG(t, "40x20"))
	if item["media"] != "image" || item["origin"] != "upload" || item["width"] != 40.0 ||
		item["url"] != "/media/1" || item["thumb"] != "/thumbs/1" {
		t.Fatalf("item %v", item)
	}
	res, body := f.do("GET", "/media/1", nil)
	if res.StatusCode != 200 || res.Header.Get("Content-Type") != "image/png" ||
		!strings.Contains(res.Header.Get("Cache-Control"), "immutable") || len(body) == 0 {
		t.Fatalf("media: %d %v", res.StatusCode, res.Header)
	}
	res, _ = f.do("GET", "/media/1", nil, "Range", "bytes=0-3")
	if res.StatusCode != http.StatusPartialContent {
		t.Fatalf("range: %d", res.StatusCode)
	}
	res, _ = f.do("GET", "/thumbs/1", nil)
	if res.StatusCode != 200 || res.Header.Get("Content-Type") != "image/jpeg" {
		t.Fatalf("thumb: %d %v", res.StatusCode, res.Header)
	}
	for _, path := range []string{"/media/2", "/thumbs/2", "/media/x"} {
		if res, _ := f.do("GET", path, nil); res.StatusCode != 404 {
			t.Fatalf("%s: %d", path, res.StatusCode)
		}
	}
	code, out := f.json("GET", "/api/items/1", nil)
	if code != 200 || out["id"] != 1.0 {
		t.Fatalf("item: %d %v", code, out)
	}
}

func TestUploadRejectsUnsupportedFiles(t *testing.T) {
	f := newFixture(t)
	res, _ := f.do("POST", "/api/uploads", strings.NewReader("just text"))
	if res.StatusCode != http.StatusUnsupportedMediaType {
		t.Fatalf("text upload: %d", res.StatusCode)
	}
	if entries, _ := os.ReadDir(f.lib.Dir + "/tmp"); len(entries) != 0 {
		t.Fatalf("tmp not empty: %v", entries)
	}
}

func TestListFiltersAndPages(t *testing.T) {
	f := newFixture(t)
	ctx := context.Background()
	for range 3 {
		f.lib.Import(ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginJob})
	}
	f.upload(testmedia.PNG(t, "8x8"))
	f.lib.Store.SetFavorite(ctx, 2, true)

	_, out := f.json("GET", "/api/items?origin=job&limit=2", nil)
	if ids := listIDs(t, out); len(ids) != 2 || ids[0] != 3 || ids[1] != 2 || out["next"] != 2.0 {
		t.Fatalf("page 1: %v", out)
	}
	_, out = f.json("GET", "/api/items?origin=job&limit=2&before=2", nil)
	if ids := listIDs(t, out); len(ids) != 1 || ids[0] != 1 || out["next"] != nil {
		t.Fatalf("page 2: %v", out)
	}
	_, out = f.json("GET", "/api/items?favorites=1", nil)
	if ids := listIDs(t, out); len(ids) != 1 || ids[0] != 2 {
		t.Fatalf("favorites: %v", out)
	}
	_, out = f.json("GET", "/api/items?origin=upload", nil)
	if ids := listIDs(t, out); len(ids) != 1 || ids[0] != 4 {
		t.Fatalf("uploads: %v", out)
	}
	for _, query := range []string{"media=text", "origin=x", "before=-1", "limit=abc"} {
		if code, _ := f.json("GET", "/api/items?"+query, nil); code != 400 {
			t.Fatalf("%s: %d", query, code)
		}
	}
}

func TestFavoriteDeleteAndPrune(t *testing.T) {
	f := newFixture(t)
	ctx := context.Background()
	for range 3 {
		f.lib.Import(ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginJob})
	}
	if code, out := f.json("PUT", "/api/items/2/favorite", map[string]any{"favorite": true}); code != 200 || out["favorite"] != true {
		t.Fatalf("favorite: %d %v", code, out)
	}
	if code, _ := f.json("PUT", "/api/items/2/favorite", map[string]any{"favorite": "yes"}); code != 400 {
		t.Fatalf("bad favorite: %d", code)
	}
	if code, _ := f.json("PUT", "/api/items/9/favorite", map[string]any{"favorite": true}); code != 404 {
		t.Fatalf("missing favorite: %d", code)
	}
	if code, _ := f.json("DELETE", "/api/items/3", nil); code != 200 {
		t.Fatalf("delete: %d", code)
	}
	if code, _ := f.json("DELETE", "/api/items/3", nil); code != 404 {
		t.Fatalf("delete again: %d", code)
	}
	for _, body := range []any{map[string]any{}, map[string]any{"through": 0}, map[string]any{"through": "2"}} {
		if code, _ := f.json("POST", "/api/items/prune", body); code != 400 {
			t.Fatalf("prune %v: %d", body, code)
		}
	}
	if code, out := f.json("POST", "/api/items/prune", map[string]any{"through": 2}); code != 200 || out["deleted"] != 1.0 {
		t.Fatalf("prune: %d %v", code, out)
	}
}

func TestDeletingAnInputOfAQueuedJobConflicts(t *testing.T) {
	f := newFixture(t)
	ctx := context.Background()
	item, _ := f.lib.Import(ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginUpload})
	f.lib.Store.AddJob(ctx, store.Job{Kind: "mock.image", Worker: "mock", Params: []byte("{}"), State: "queued"},
		[]store.Input{{Field: "image", ItemID: &item.ID}})
	if code, _ := f.json("DELETE", "/api/items/1", nil); code != 409 {
		t.Fatalf("delete input: %d", code)
	}
}

func TestMutationsNeedSameOriginAndJSON(t *testing.T) {
	f := newFixture(t)
	f.lib.Import(context.Background(), testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginJob})
	res, _ := f.do("DELETE", "/api/items/1", nil, "Origin", "http://evil.test")
	if res.StatusCode != 403 {
		t.Fatalf("cross-origin delete: %d", res.StatusCode)
	}
	res, _ = f.do("DELETE", "/api/items/1", nil, "Origin", f.srv.URL)
	if res.StatusCode != 200 {
		t.Fatalf("same-origin delete: %d", res.StatusCode)
	}
	res, _ = f.do("POST", "/api/items/prune", strings.NewReader(`{"through":1}`), "Content-Type", "text/plain")
	if res.StatusCode != http.StatusUnsupportedMediaType {
		t.Fatalf("prune as text: %d", res.StatusCode)
	}
}

func TestHostsMustBeAllowed(t *testing.T) {
	f := newFixture(t)
	for host, want := range map[string]int{"evil.example": 421, "lab.example": 200, "localhost:7870": 200, "192.168.1.20:7870": 200, "[::1]:7870": 200} {
		req, _ := http.NewRequest("GET", f.srv.URL+"/api/items", nil)
		req.Host = host
		req.Header.Set("Authorization", "Bearer "+f.admin.key)
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		if res.StatusCode != want {
			t.Fatalf("host %s: %d, want %d", host, res.StatusCode, want)
		}
	}
}

func TestStrictRequestParsing(t *testing.T) {
	f := newFixture(t)
	f.lib.Import(context.Background(), testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginJob})
	res, _ := f.do("POST", "/api/items/prune", strings.NewReader(`{"through":1}{}`), "Content-Type", "application/json")
	if res.StatusCode != 400 {
		t.Fatalf("trailing data: %d", res.StatusCode)
	}
	if code, _ := f.json("GET", "/api/items/+1", nil); code != 404 {
		t.Fatalf("plus sign id: %d", code)
	}
	if code, _ := f.json("GET", "/api/items?favorites=yes", nil); code != 400 {
		t.Fatalf("favorites=yes: %d", code)
	}
}

func TestTooLargeUploads(t *testing.T) {
	f := newFixture(t)
	old := maxUploadBytes
	maxUploadBytes = 10
	t.Cleanup(func() { maxUploadBytes = old })
	res, _ := f.do("POST", "/api/uploads", strings.NewReader(strings.Repeat("x", 100)))
	if res.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("large upload: %d", res.StatusCode)
	}
}

func itoa(n int64) string { return strconv.FormatInt(n, 10) }

func TestMutationsPublishEvents(t *testing.T) {
	hub := events.NewHub()
	f := newFixtureWith(t, func(o *Options) { o.Events = hub })
	got, cancel := hub.Subscribe()
	defer cancel()
	item := f.upload(testmedia.PNG(t, "8x8"))
	f.json("PUT", "/api/items/1/favorite", map[string]any{"favorite": true})
	f.json("DELETE", "/api/items/1", nil)
	for _, want := range []string{"item 1", "item 1", "item 1"} {
		e := <-got
		if fmt.Sprintf("%s %d", e.Type, e.ID) != want {
			t.Fatalf("event %+v, want %s (item %v)", e, want, item["id"])
		}
	}
	hub.Close() // ends streams, so a GET returns at once
	if res, _ := f.do("GET", "/api/events", nil); res.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("event route: %d %v", res.StatusCode, res.Header)
	}
}

func TestTheFrontendGetsEveryNonAPIPath(t *testing.T) {
	web := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "app") })
	f := newFixtureWith(t, func(o *Options) { o.Web = web })
	if _, body := f.do("GET", "/gallery/3", nil); string(body) != "app" {
		t.Fatalf("app route: %q", body)
	}
	if res, body := f.do("GET", "/api/nope", nil); res.StatusCode != 404 || !strings.Contains(string(body), "not found") {
		t.Fatalf("unknown API path: %d %s", res.StatusCode, body)
	}
}

func TestMeshUploadAndDownload(t *testing.T) {
	f := newFixture(t)
	glb := testmedia.GLB(testmedia.Triangle, nil)
	res, body := f.do("POST", "/api/uploads", bytes.NewReader(glb))
	var item map[string]any
	if res.StatusCode != 201 || json.Unmarshal(body, &item) != nil || item["media"] != "mesh" || item["mime"] != "model/gltf-binary" || item["thumb"] != nil {
		t.Fatalf("upload %d %s", res.StatusCode, body)
	}
	f.upload(testmedia.PNG(t, "8x8"))
	code, page := f.json("GET", "/api/items?media=mesh", nil)
	if code != 200 || len(listIDs(t, page)) != 1 || listIDs(t, page)[0] != item["id"] {
		t.Fatalf("filter %d %v", code, page)
	}
	res, body = f.do("GET", item["url"].(string), nil)
	if res.Header.Get("Content-Type") != "model/gltf-binary" || res.Header.Get("Content-Disposition") != `inline; filename="1.glb"` || !bytes.Equal(body, glb) {
		t.Fatal("bad mesh download")
	}
	if res, _ = f.do("GET", "/thumbs/1", nil); res.StatusCode != 404 {
		t.Fatal(res.Status)
	}
	if res, _ = f.do("POST", "/api/uploads", bytes.NewReader(glb[:len(glb)-1])); res.StatusCode != 415 {
		t.Fatal(res.Status)
	}
}
