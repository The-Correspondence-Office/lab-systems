package training

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func newStore(t *testing.T) *Store {
	t.Helper()
	s, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}
func imageBytes(t *testing.T) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewRGBA(image.Rect(0, 0, 16, 8))); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}
func withImage(t *testing.T, s *Store) Dataset {
	t.Helper()
	d, err := s.Create("portrait", 0)
	if err != nil {
		t.Fatal(err)
	}
	d, err = s.AddImage(context.Background(), d.ID, "cat.png", bytes.NewReader(imageBytes(t)))
	if err != nil {
		t.Fatal(err)
	}
	return d
}
func edits(d Dataset) []ImageEdit {
	out := make([]ImageEdit, len(d.Images))
	for i, im := range d.Images {
		out[i] = ImageEdit{ID: im.ID, Caption: im.Caption, Tags: im.Tags}
	}
	return out
}

func TestDatasetRevisionAndPersistence(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	if d.Revision != 2 || d.Created <= 0 || d.Images[0].Width != 16 || d.Images[0].Height != 8 {
		t.Fatalf("dataset %+v", d)
	}
	updated := edits(d)
	updated[0].Caption = "a cat"
	updated[0].Tags = []string{"cat"}
	got, err := s.Update(d.ID, d.Revision, "renamed", "notes", d.Config, updated)
	if err != nil || got.Revision != 3 {
		t.Fatalf("update %+v %v", got, err)
	}
	if _, err = s.Update(d.ID, d.Revision, d.Name, "", d.Config, updated); !errors.Is(err, ErrConflict) {
		t.Fatalf("stale edit %v", err)
	}
	if _, err = s.Update(d.ID, got.Revision, d.Name, "", d.Config, nil); err == nil {
		t.Fatal("accepted incomplete image list")
	}
	reopened, err := Open(s.dir)
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	saved, err := reopened.Get(d.ID)
	if err != nil || saved.Images[0].Caption != "a cat" {
		t.Fatalf("persisted %+v %v", saved, err)
	}
	var wg sync.WaitGroup
	results := make(chan error, 2)
	for range 2 {
		wg.Go(func() { _, e := s.Update(d.ID, got.Revision, d.Name, "", d.Config, updated); results <- e })
	}
	wg.Wait()
	close(results)
	conflicts := 0
	for e := range results {
		if errors.Is(e, ErrConflict) {
			conflicts++
		} else if e != nil {
			t.Fatal(e)
		}
	}
	if conflicts != 1 {
		t.Fatalf("conflicts %d", conflicts)
	}
}

func TestImmutableSnapshot(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	e := edits(d)
	e[0].Caption = "original caption"
	d, _ = s.Update(d.ID, d.Revision, d.Name, "notes", d.Config, e)
	snap, err := s.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Dataset != d.ID || !snap.Config.Equal(d.Config) || snap.Images[0].File == "" || snap.Images[0].CaptionFile == "" {
		t.Fatalf("snapshot %+v", snap)
	}
	path := filepath.Join(s.dir, "snapshots", snap.ID, snap.Images[0].File)
	original, _ := os.ReadFile(path)
	source, _ := s.ImagePath(d.ID, d.Images[0].ID)
	os.WriteFile(source, []byte("changed externally"), 0600)
	if err := s.Delete(d.ID); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(path); err != nil || !bytes.Equal(data, original) {
		t.Fatal("snapshot changed with dataset")
	}
	cap, _ := os.ReadFile(filepath.Join(s.dir, "snapshots", snap.ID, snap.Images[0].CaptionFile))
	if string(cap) != "original caption" {
		t.Fatalf("caption %q", cap)
	}
	if _, err := s.GetSnapshot(snap.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Get(d.ID); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
}

func TestRejectPathsAndSymlinks(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	for _, id := range []string{"../escape", "/tmp", "..", "", d.ID + "/x"} {
		if _, err := s.Get(id); err == nil {
			t.Fatalf("accepted %q", id)
		}
	}
	path, _ := s.ImagePath(d.ID, d.Images[0].ID)
	outside := filepath.Join(t.TempDir(), "outside.png")
	os.WriteFile(outside, imageBytes(t), 0600)
	os.Remove(path)
	os.Symlink(outside, path)
	if _, err := s.ImagePath(d.ID, d.Images[0].ID); err == nil {
		t.Fatal("accepted image symlink")
	}
	if _, err := s.Snapshot(d.ID, d.Revision); err == nil {
		t.Fatal("snapshotted symlink")
	}
	manifest := filepath.Join(s.dir, "datasets", d.ID, "manifest.json")
	raw, _ := os.ReadFile(manifest)
	var v map[string]any
	json.Unmarshal(raw, &v)
	v["images"].([]any)[0].(map[string]any)["id"] = "../../outside"
	raw, _ = json.Marshal(v)
	os.WriteFile(manifest, raw, 0600)
	if _, err := s.Get(d.ID); err == nil {
		t.Fatal("accepted malicious manifest")
	}
}

func TestUploadsAreValidatedAndBounded(t *testing.T) {
	s := newStore(t)
	d, _ := s.Create("test", 0)
	for _, data := range [][]byte{[]byte("not an image"), append(imageBytes(t), imageBytes(t)...), imageBytes(t)[:20]} {
		if _, err := s.AddImage(context.Background(), d.ID, "evil.png", bytes.NewReader(data)); err == nil {
			t.Fatal("accepted invalid/multiframe image")
		}
	}
	old := s.maxImageBytes
	s.maxImageBytes = 8
	defer func() { s.maxImageBytes = old }()
	if _, err := s.AddImage(context.Background(), d.ID, "x.png", bytes.NewReader(imageBytes(t))); !errors.Is(err, ErrLimit) {
		t.Fatalf("limit %v", err)
	}
	got, _ := s.Get(d.ID)
	if len(got.Images) != 0 || got.Revision != d.Revision {
		t.Fatal("failed upload mutated dataset")
	}
	entries, _ := os.ReadDir(filepath.Join(s.dir, "datasets", d.ID, "images"))
	if len(entries) != 0 {
		t.Fatalf("orphaned files %v", entries)
	}
}

func TestRegularImagePathsAndAtomicManifestFailure(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	path, _ := s.ImagePath(d.ID, d.Images[0].ID)
	original, _ := os.ReadFile(path)
	os.Remove(path)
	os.Mkdir(path, 0755)
	if _, err := s.ImagePath(d.ID, d.Images[0].ID); err == nil {
		t.Fatal("accepted directory as image")
	}
	os.Remove(path)
	os.WriteFile(path, original, 0600)
	// A malicious manifest symlink must neither be followed nor replaced.
	manifest := filepath.Join(s.dir, "datasets", d.ID, "manifest.json")
	raw, _ := os.ReadFile(manifest)
	target := filepath.Join(t.TempDir(), "manifest.json")
	os.WriteFile(target, raw, 0600)
	os.Remove(manifest)
	os.Symlink(target, manifest)
	if _, err := s.Update(d.ID, d.Revision, d.Name, "changed", d.Config, edits(d)); err == nil {
		t.Fatal("updated through symlink")
	}
	if after, _ := os.ReadFile(target); !bytes.Equal(after, raw) {
		t.Fatal("mutated symlink target")
	}
}

func TestDatasetCountAndByteLimits(t *testing.T) {
	for _, tc := range []struct {
		name  string
		count int
		size  int64
	}{{"image count", MaxImages, 1}, {"dataset bytes", 64, MaxImageBytes}} {
		t.Run(tc.name, func(t *testing.T) {
			s := newStore(t)
			d, _ := s.Create("limits", 0)
			for range tc.count {
				d.Images = append(d.Images, Image{ID: opaqueID(), Name: "x.png", Width: 1, Height: 1, Size: tc.size, MIME: "image/png", Tags: []string{}})
			}
			if err := s.save("datasets/"+d.ID+"/manifest.json", d); err != nil {
				t.Fatal(err)
			}
			if _, err := s.AddImage(context.Background(), d.ID, "x.png", bytes.NewReader(imageBytes(t))); !errors.Is(err, ErrLimit) {
				t.Fatalf("limit %v", err)
			}
		})
	}
}

func TestManifestReadersNeverSeePartialJSON(t *testing.T) {
	s := newStore(t)
	d, _ := s.Create("atomic", 0)
	manifest := filepath.Join(s.dir, "datasets", d.ID, "manifest.json")
	stop := make(chan struct{})
	result := make(chan error, 1)
	go func() {
		for {
			select {
			case <-stop:
				result <- nil
				return
			default:
			}
			raw, err := os.ReadFile(manifest)
			if err == nil {
				var v Dataset
				err = json.Unmarshal(raw, &v)
			}
			if err != nil {
				result <- err
				return
			}
		}
	}()
	for range 20 {
		var err error
		d, err = s.Update(d.ID, d.Revision, d.Name, "atomic", d.Config, []ImageEdit{})
		if err != nil {
			close(stop)
			t.Fatal(err)
		}
	}
	close(stop)
	if err := <-result; err != nil {
		t.Fatal(err)
	}
}

type blockedImageReader struct {
	reader  *bytes.Reader
	started chan struct{}
	release <-chan struct{}
	once    sync.Once
}

func (r *blockedImageReader) Read(p []byte) (int, error) {
	r.once.Do(func() { close(r.started); <-r.release })
	return r.reader.Read(p)
}

func TestSlowUploadDoesNotBlockUnrelatedSnapshot(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	other, err := s.Create("slow upload", 0)
	if err != nil {
		t.Fatal(err)
	}
	release := make(chan struct{})
	reader := &blockedImageReader{reader: bytes.NewReader(imageBytes(t)), started: make(chan struct{}), release: release}
	uploaded := make(chan error, 1)
	go func() { _, err := s.AddImage(context.Background(), other.ID, "slow.png", reader); uploaded <- err }()
	<-reader.started
	snapshot := make(chan error, 1)
	go func() { _, err := s.Snapshot(d.ID, d.Revision); snapshot <- err }()
	var blocked bool
	select {
	case err := <-snapshot:
		if err != nil {
			close(release)
			<-uploaded
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		blocked = true
	}
	close(release)
	if err := <-uploaded; err != nil {
		t.Fatal(err)
	}
	if blocked {
		<-snapshot
		t.Fatal("slow image upload blocked unrelated snapshot")
	}
}

func TestStagedUploadRechecksDatasetBeforePublish(t *testing.T) {
	for _, mutation := range []string{"edit", "delete", "upload", "limit"} {
		t.Run(mutation, func(t *testing.T) {
			s := newStore(t)
			d := withImage(t, s)
			release := make(chan struct{})
			reader := &blockedImageReader{reader: bytes.NewReader(imageBytes(t)), started: make(chan struct{}), release: release}
			uploaded := make(chan error, 1)
			go func() { _, err := s.AddImage(context.Background(), d.ID, "staged.png", reader); uploaded <- err }()
			<-reader.started
			want := ErrConflict
			var err error
			switch mutation {
			case "edit":
				e := edits(d)
				e[0].Caption = "preserve this edit"
				_, err = s.Update(d.ID, d.Revision, d.Name, d.Instructions, d.Config, e)
			case "delete":
				err = s.Delete(d.ID)
				want = ErrNotFound
			case "upload":
				_, err = s.AddImage(context.Background(), d.ID, "other.png", bytes.NewReader(imageBytes(t)))
			case "limit":
				s.mu.Lock()
				s.maxImageBytes = 1
				s.mu.Unlock()
				want = ErrLimit
			}
			close(release)
			uploadErr := <-uploaded
			if err != nil {
				t.Fatal(err)
			}
			if !errors.Is(uploadErr, want) {
				t.Fatalf("staged upload after %s: %v, want %v", mutation, uploadErr, want)
			}
			if mutation != "delete" {
				got, err := s.Get(d.ID)
				if err != nil {
					t.Fatal(err)
				}
				expected := 1
				if mutation == "upload" {
					expected = 2
				}
				if len(got.Images) != expected {
					t.Fatalf("stale upload published: %+v", got)
				}
				if mutation == "edit" && got.Images[0].Caption != "preserve this edit" {
					t.Fatal("upload overwrote concurrent edit")
				}
				files, err := os.ReadDir(filepath.Join(s.dir, "datasets", d.ID, "images"))
				if err != nil || len(files) != expected {
					t.Fatalf("orphaned image files %v %v", files, err)
				}
			}
			staged, err := filepath.Glob(filepath.Join(s.dir, ".tmp-upload-*"))
			if err != nil || len(staged) != 0 {
				t.Fatalf("staged upload leaked %v %v", staged, err)
			}
		})
	}
}

func TestDiscardSnapshotOnlyRollsBackOwnedSnapshot(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	snap, err := s.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	if err = s.DiscardSnapshot(snap.ID); err != nil {
		t.Fatal(err)
	}
	if _, err = s.GetSnapshot(snap.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("discarded snapshot: %v", err)
	}
	if _, err = s.ImagePath(d.ID, d.Images[0].ID); err != nil {
		t.Fatal("discard removed source image:", err)
	}
	if err = s.DiscardSnapshot("../datasets/" + d.ID); err == nil {
		t.Fatal("accepted rollback traversal")
	}
	outside := t.TempDir()
	sentinel := filepath.Join(outside, "sentinel")
	if err = os.WriteFile(sentinel, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	id := opaqueID()
	if err = os.Symlink(outside, filepath.Join(s.dir, "snapshots", id)); err != nil {
		t.Fatal(err)
	}
	if err = s.DiscardSnapshot(id); err == nil {
		t.Fatal("accepted symlink rollback")
	}
	if _, err = os.Stat(sentinel); err != nil {
		t.Fatal("rollback removed symlink target:", err)
	}
}

func TestPreviewConfigSnapshotAndParams(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	c := d.Config
	c.PreviewPrompts, c.PreviewSteps = []string{"a private cat"}, 17
	d, err := s.Update(d.ID, d.Revision, d.Name, "", c, edits(d))
	if err != nil {
		t.Fatal(err)
	}
	snap, err := s.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	p := Params{Config: snap.Config, Dataset: snap.ID}
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var got Params
	if err = json.Unmarshal(raw, &got); err != nil || !p.Config.Equal(got.Config) {
		t.Fatalf("round trip: %+v %v", got, err)
	}
	c.PreviewPrompts[0] = "changed prompt"
	if _, err = s.Update(d.ID, d.Revision, d.Name, "", c, edits(d)); err != nil {
		t.Fatal(err)
	}
	if err = s.ValidateSnapshot(p); err != nil {
		t.Fatalf("dataset edit changed immutable snapshot: %v", err)
	}
	got.PreviewPrompts[0] = "different frozen config"
	if err = s.ValidateSnapshot(got); !errors.Is(err, ErrInvalid) {
		t.Fatalf("accepted mismatched previews: %v", err)
	}
}

func TestSubjectMaskSnapshot(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	id := d.Images[0].ID
	var buf bytes.Buffer
	mask := image.NewGray(image.Rect(0, 0, 16, 8))
	mask.Pix[2] = 255
	if err := png.Encode(&buf, mask); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SetMask(d.ID, id, d.Revision, imageBytes(t)); err == nil {
		t.Fatal("accepted transparent mask")
	}
	saved, err := s.SetMask(d.ID, id, d.Revision, buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	unsupported := saved.Config
	unsupported.Base = "flux3"
	if _, err = s.Update(d.ID, saved.Revision, d.Name, "", unsupported, edits(saved)); err == nil {
		t.Fatal("switched to unsupported trainer")
	}
	if _, err = s.SetMask(d.ID, id, d.Revision, nil); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	snap, err := s.Snapshot(d.ID, saved.Revision)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.SetMask(d.ID, id, saved.Revision, nil); err != nil {
		t.Fatal(err)
	}
	if _, err = s.GetSnapshot(snap.ID); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.dir, "snapshots", snap.ID, "masks", id+".png")
	if err = os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if _, err = s.GetSnapshot(snap.ID); err == nil {
		t.Fatal("missing snapshot mask accepted")
	}
}
