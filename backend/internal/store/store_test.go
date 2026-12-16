package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"testing"
)

func open(t *testing.T) *Store {
	t.Helper()
	s, err := Open(filepath.Join(t.TempDir(), "lab.sqlite3"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func addItem(t *testing.T, s *Store, item Item) Item {
	t.Helper()
	if item.Media == "" {
		item.Media, item.MIME, item.File = "image", "image/png", "x.png"
	}
	if item.Origin == "" {
		item.Origin = OriginJob
	}
	got, err := s.AddItem(context.Background(), item)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func addJob(t *testing.T, s *Store, kind, state string, inputs ...Input) int64 {
	t.Helper()
	id, err := s.AddJob(context.Background(), Job{Kind: kind, Worker: "mock", Params: []byte(`{}`), State: state}, inputs)
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func ids(items []Item) []int64 {
	out := []int64{}
	for _, item := range items {
		out = append(out, item.ID)
	}
	return out
}

func equal(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestItemsPersistAcrossReopen(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lab.sqlite3")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	item, err := s.AddItem(context.Background(), Item{Origin: OriginUpload, Media: "video", MIME: "video/mp4", File: "1.mp4", Size: 9, Width: 4, Height: 2, Duration: 1.5})
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
	s, err = Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	got, err := s.Item(context.Background(), item.ID)
	if err != nil || got != item || got.Created == 0 {
		t.Fatalf("got %+v %v, want %+v", got, err, item)
	}
	if _, err := s.Item(context.Background(), 999); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing item: %v", err)
	}
}

func TestListFiltersAndCursor(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	h3 := addJob(t, s, "h3.t2v", "done")
	upload := addItem(t, s, Item{Origin: OriginUpload})
	video := addItem(t, s, Item{JobID: &h3, Media: "video", MIME: "video/mp4", File: "v.mp4"})
	first := addItem(t, s, Item{})
	second := addItem(t, s, Item{Favorite: true})

	check := func(name string, f Filter, want ...int64) {
		t.Helper()
		page, _, err := s.Items(ctx, f)
		if err != nil || !equal(ids(page), want) {
			t.Fatalf("%s: got %v %v, want %v", name, ids(page), err, want)
		}
	}
	check("all results, newest first", Filter{Origin: OriginJob}, second.ID, first.ID, video.ID)
	check("uploads", Filter{Origin: OriginUpload}, upload.ID)
	check("media", Filter{Media: "video"}, video.ID)
	check("kind", Filter{Kind: "h3.t2v"}, video.ID)
	check("favorites", Filter{Favorites: true}, second.ID)

	prompted, err := s.AddJob(ctx, Job{Kind: "krea.t2i", Worker: "mock", Params: []byte(`{"prompt":"A Lighthouse at 100% dusk"}`), State: "done"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	lighthouse := addItem(t, s, Item{JobID: &prompted})
	check("prompt search ignores case", Filter{Query: "lighthouse"}, lighthouse.ID)
	check("prompt search takes % literally", Filter{Query: "100% dusk"}, lighthouse.ID)
	check("prompt search without a match", Filter{Query: "10_% dusk"})
	if _, err := s.DeleteItem(ctx, lighthouse.ID); err != nil {
		t.Fatal(err)
	}

	page, next, err := s.Items(ctx, Filter{Limit: 2})
	if err != nil || !equal(ids(page), []int64{second.ID, first.ID}) || next != first.ID {
		t.Fatalf("page 1: %v next %d %v", ids(page), next, err)
	}
	page, next, _ = s.Items(ctx, Filter{Limit: 2, Before: next})
	if !equal(ids(page), []int64{video.ID, upload.ID}) || next != 0 {
		t.Fatalf("page 2: %v next %d", ids(page), next)
	}
	if page[0].Kind != "h3.t2v" {
		t.Fatalf("item kind: %q", page[0].Kind)
	}
}

func TestFavoriteAndDelete(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	item := addItem(t, s, Item{})
	if err := s.SetFavorite(ctx, item.ID, true); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.Item(ctx, item.ID); !got.Favorite {
		t.Fatal("favorite not stored")
	}
	if err := s.SetFavorite(ctx, 999, true); !errors.Is(err, ErrNotFound) {
		t.Fatalf("favorite missing: %v", err)
	}
	deleted, err := s.DeleteItem(ctx, item.ID)
	if err != nil || deleted.File != item.File {
		t.Fatalf("delete: %+v %v", deleted, err)
	}
	if _, err := s.DeleteItem(ctx, item.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("second delete: %v", err)
	}
}

func TestItemsUsedByActiveJobsCannotBeDeleted(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	input := addItem(t, s, Item{Origin: OriginUpload})
	job := addJob(t, s, "h3.i2v", "queued", Input{Field: "start_image", ItemID: &input.ID})
	if _, err := s.DeleteItem(ctx, input.ID); !errors.Is(err, ErrInUse) {
		t.Fatalf("delete input of queued job: %v", err)
	}
	if err := s.Transition(ctx, job, []string{"queued"}, "done", JobUpdate{}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.DeleteItem(ctx, input.ID); err != nil {
		t.Fatalf("delete input of finished job: %v", err)
	}
}

func TestPruneKeepsFavoritesNewerItemsAndNeededInputs(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	plain := addItem(t, s, Item{})
	favorite := addItem(t, s, Item{Favorite: true})
	// The source of a favorite result stays, so "reuse settings" still works.
	source := addItem(t, s, Item{Origin: OriginUpload})
	favJob := addJob(t, s, "h3.i2v", "done", Input{Field: "start_image", ItemID: &source.ID})
	addItem(t, s, Item{JobID: &favJob, Favorite: true})
	// The input of a queued job stays.
	pending := addItem(t, s, Item{})
	addJob(t, s, "h3.i2v", "queued", Input{Field: "start_image", ItemID: &pending.ID})
	// A deleted result does not protect its input (a result of another job; uploads are never pruned).
	orphanSource := addItem(t, s, Item{})
	doneJob := addJob(t, s, "h3.i2v", "done", Input{Field: "start_image", ItemID: &orphanSource.ID})
	doneResult := addItem(t, s, Item{JobID: &doneJob})
	through := doneResult.ID
	late := addItem(t, s, Item{}) // arrived after the user looked

	deleted, err := s.Prune(ctx, 0, through)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int64{plain.ID, orphanSource.ID, doneResult.ID}; !equal(ids(deleted), want) {
		t.Fatalf("deleted %v, want %v", ids(deleted), want)
	}
	for _, id := range []int64{favorite.ID, source.ID, pending.ID, late.ID} {
		if _, err := s.Item(ctx, id); err != nil {
			t.Fatalf("item %d was deleted: %v", id, err)
		}
	}
}

func TestPruneKeepsInputsOfAKeptNewerResult(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	source := addItem(t, s, Item{Origin: OriginUpload})
	job := addJob(t, s, "h3.i2v", "done", Input{Field: "start_image", ItemID: &source.ID})
	through := source.ID
	addItem(t, s, Item{JobID: &job}) // the result is newer than the bound, so it stays
	if deleted, err := s.Prune(ctx, 0, through); err != nil || len(deleted) != 0 {
		t.Fatalf("deleted %v %v", ids(deleted), err)
	}
}

func TestOutputsLinkedByActiveJobsAreProtected(t *testing.T) {
	s := open(t)
	ctx := context.Background()
	source := addJob(t, s, "mock.image", "done")
	first := addItem(t, s, Item{JobID: &source, Output: 0})
	second := addItem(t, s, Item{JobID: &source, Output: 1})
	addJob(t, s, "h3.i2v", "queued", Input{Field: "start_image", SourceJob: &source, SourceOutput: 1})
	if _, err := s.DeleteItem(ctx, second.ID); !errors.Is(err, ErrInUse) {
		t.Fatalf("delete linked output: %v", err)
	}
	deleted, err := s.Prune(ctx, 0, second.ID)
	if err != nil || !equal(ids(deleted), []int64{first.ID}) {
		t.Fatalf("prune: %v %v", ids(deleted), err)
	}
}

func TestOpenHandlesSpecialCharactersInThePath(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "a?b#c.sqlite3"))
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
}

func TestPruneLeavesUploadsAlone(t *testing.T) {
	s := open(t)
	upload := addItem(t, s, Item{Origin: OriginUpload})
	result := addItem(t, s, Item{})
	deleted, err := s.Prune(context.Background(), 0, result.ID)
	if err != nil || !equal(ids(deleted), []int64{result.ID}) {
		t.Fatalf("deleted %v %v (upload %d must stay)", ids(deleted), err, upload.ID)
	}
}

func TestMeshMigrationKeepsInputsAndItemIDs(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lab.sqlite3")
	db, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, sql := range migrations[:3] {
		if _, err = db.Exec(sql); err != nil {
			t.Fatal(err)
		}
	}
	if _, err = db.Exec(`PRAGMA user_version=3;
 INSERT INTO items(origin,media,mime,file,created) VALUES ('upload','video','video/mp4','a.mp4',1),('upload','audio','audio/wav','b.wav',1);
 DELETE FROM items WHERE id=2;
 INSERT INTO jobs(kind,worker,params,state,created) VALUES ('mock','mock','{}','queued',1);
 INSERT INTO job_inputs(job_id,field,position,item_id) VALUES (1,'video',0,1);`); err != nil {
		t.Fatal(err)
	}
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	job, err := s.Job(t.Context(), 1)
	if err != nil || len(job.Inputs) != 1 || job.Inputs[0].ItemID == nil || *job.Inputs[0].ItemID != 1 {
		t.Fatalf("job %+v %v", job, err)
	}
	if item, err := s.Item(t.Context(), 1); err != nil || item.Media != "video" {
		t.Fatalf("item %+v %v", item, err)
	}
	if mesh := addItem(t, s, Item{Media: "mesh", Origin: OriginUpload}); mesh.ID <= 2 {
		t.Fatal("reused item id")
	}
}

func TestSavedStudioMedia(t *testing.T) {
	s, ctx := open(t), context.Background()
	user, err := s.CreateUser(ctx, "pilot", "hash", true)
	if err != nil {
		t.Fatal(err)
	}
	save := func(kind, body string) Record {
		var key Record
		if err := s.WriteRecord(ctx, user.ID, kind, key, nil, nil, func(k Record, _ []int64) ([]byte, error) { key = k; return []byte(body), nil }); err != nil {
			t.Fatal(err)
		}
		return key
	}
	input := addItem(t, s, Item{})
	job := addJob(t, s, "image", "done", Input{Field: "image", ItemID: &input.ID})
	pic := addItem(t, s, Item{JobID: &job})
	mesh, voice := addItem(t, s, Item{}), addItem(t, s, Item{})
	save("characters", fmt.Sprintf(`{"images":[{"item":%d}],"mesh":%d,"reference":%d}`, pic.ID, mesh.ID, voice.ID))
	a, b := addJob(t, s, "voice", "done"), addJob(t, s, "voice", "done")
	scene := save("dialogue", fmt.Sprintf(`{"lines":[{"jobs":[]},{"jobs":[%d,%d],"selected":%d}]}`, a, b, b))
	first, second := addItem(t, s, Item{JobID: &a}), addItem(t, s, Item{JobID: &b})
	plain := addItem(t, s, Item{})
	if deleted, err := s.Prune(ctx, user.ID, plain.ID); err != nil || !equal(ids(deleted), []int64{plain.ID}) {
		t.Fatalf("pruned %v: %v", ids(deleted), err)
	}
	for _, item := range []Item{pic, mesh, voice, first, second} {
		if _, err := s.DeleteItem(ctx, item.ID); !errors.Is(err, ErrInUse) {
			t.Fatalf("delete %d: %v", item.ID, err)
		}
	}
	if err := s.WriteRecord(ctx, user.ID, "dialogue", scene, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if deleted, err := s.Prune(ctx, 0, plain.ID); err != nil || !equal(ids(deleted), []int64{first.ID, second.ID}) {
		t.Fatalf("pruned %v: %v", ids(deleted), err)
	}
}
