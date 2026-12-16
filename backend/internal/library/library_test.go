package library

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"labd/internal/media"
	"labd/internal/store"
	"labd/internal/testmedia"
)

func newLibrary(t *testing.T) *Library {
	t.Helper()
	lib, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { lib.Close() })
	return lib
}

func exists(path string) bool { _, err := os.Stat(path); return err == nil }

func TestImportMovesTheFileAndRecordsIt(t *testing.T) {
	testmedia.Need(t)
	lib := newLibrary(t)
	ctx := context.Background()
	src := testmedia.PNG(t, "64x32")
	item, err := lib.Import(ctx, src, store.Item{Origin: store.OriginUpload})
	if err != nil {
		t.Fatal(err)
	}
	if item.Media != "image" || item.Width != 64 || item.Height != 32 || item.Size == 0 {
		t.Fatalf("item %+v", item)
	}
	if exists(src) || !exists(lib.MediaPath(item)) || filepath.Ext(lib.MediaPath(item)) != ".png" {
		t.Fatalf("file not moved: src %v, dst %s", exists(src), lib.MediaPath(item))
	}
	thumb, err := lib.Thumb(ctx, item)
	if err != nil || !exists(thumb) {
		t.Fatalf("thumb %s %v", thumb, err)
	}
	big, err := lib.Scaled(ctx, item, 1024)
	if err != nil || !exists(big) || big == thumb {
		t.Fatalf("scaled %s %v", big, err)
	}

	deleted, err := lib.Delete(ctx, item.ID)
	if err != nil || deleted.ID != item.ID {
		t.Fatalf("delete %+v %v", deleted, err)
	}
	if exists(lib.MediaPath(item)) || exists(thumb) || exists(big) {
		t.Fatal("files left after delete")
	}
}

func TestImportRejectsUnsupportedFilesAndKeepsNothing(t *testing.T) {
	testmedia.Need(t)
	lib := newLibrary(t)
	src := filepath.Join(t.TempDir(), "notes.txt")
	os.WriteFile(src, []byte("hello"), 0o644)
	if _, err := lib.Import(context.Background(), src, store.Item{Origin: store.OriginUpload}); !errors.Is(err, media.ErrUnsupported) {
		t.Fatalf("import text: %v", err)
	}
	entries, _ := os.ReadDir(filepath.Join(lib.Dir, "media"))
	if len(entries) != 0 {
		t.Fatalf("media folder not empty: %v", entries)
	}
}

func TestAudioHasNoThumbnail(t *testing.T) {
	testmedia.Need(t)
	lib := newLibrary(t)
	ctx := context.Background()
	item, err := lib.Import(ctx, testmedia.Make(t, "a.wav", "-f", "lavfi", "-i", "sine=d=1"), store.Item{Origin: store.OriginUpload})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := lib.Thumb(ctx, item); !errors.Is(err, ErrNoThumb) {
		t.Fatalf("audio thumb: %v", err)
	}
}

func TestPruneRemovesFiles(t *testing.T) {
	testmedia.Need(t)
	lib := newLibrary(t)
	ctx := context.Background()
	old, _ := lib.Import(ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginJob})
	kept, _ := lib.Import(ctx, testmedia.PNG(t, "8x8"), store.Item{Origin: store.OriginJob})
	lib.Store.SetFavorite(ctx, kept.ID, true)
	n, err := lib.Prune(ctx, 0, kept.ID)
	if err != nil || n != 1 || exists(lib.MediaPath(old)) || !exists(lib.MediaPath(kept)) {
		t.Fatalf("prune: %d %v", n, err)
	}
}

func TestOpenMakesTheFolderAbsolute(t *testing.T) {
	t.Chdir(t.TempDir())
	lib, err := Open("data")
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Close()
	if !filepath.IsAbs(lib.Dir) {
		t.Fatalf("relative library folder %q (podman would read it as a volume name)", lib.Dir)
	}
}
