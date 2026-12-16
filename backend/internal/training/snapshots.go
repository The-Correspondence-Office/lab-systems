package training

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

type SnapshotImage struct {
	Image
	File        string `json:"file"`
	CaptionFile string `json:"caption_file"`
}
type Snapshot struct {
	ID           string          `json:"id"`
	Dataset      string          `json:"dataset"`
	Name         string          `json:"name"`
	Instructions string          `json:"instructions"`
	Revision     int64           `json:"revision"`
	Created      int64           `json:"created"`
	Config       Config          `json:"config"`
	Images       []SnapshotImage `json:"images"`
}

// Params is the flattened worker contract. Do not embed Config directly in a
// wire struct: its strict UnmarshalJSON would hide dataset/resume_from fields.
type Params struct {
	Config
	Dataset    string `json:"dataset"`
	ResumeFrom int64  `json:"resume_from"`
}
type configFields Config
type paramsWire struct {
	configFields
	Dataset    string `json:"dataset"`
	ResumeFrom int64  `json:"resume_from"`
}

func (p Params) MarshalJSON() ([]byte, error) {
	return json.Marshal(paramsWire{configFields(p.Config), p.Dataset, p.ResumeFrom})
}
func (p *Params) UnmarshalJSON(raw []byte) error {
	if err := rejectNullJSON(raw); err != nil {
		return err
	}
	v := paramsWire{configFields: configFields(DefaultConfig(""))}
	if err := decodeStrict(raw, &v); err != nil {
		return err
	}
	candidate := Params{Config: Config(v.configFields), Dataset: v.Dataset, ResumeFrom: v.ResumeFrom}
	if err := ValidateParams(candidate); err != nil {
		return err
	}
	*p = candidate
	return nil
}
func ValidateParams(p Params) error {
	if err := ValidateConfig(p.Config); err != nil {
		return invalid("%v", err)
	}
	if !validID(p.Dataset) || p.ResumeFrom < 0 {
		return invalid("invalid dataset snapshot or resume_from")
	}
	return nil
}

func (s *Store) Snapshot(id string, revision int64) (Snapshot, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.get(id)
	if err != nil {
		return Snapshot{}, err
	}
	if d.Revision != revision {
		return Snapshot{}, ErrConflict
	}
	if len(d.Images) == 0 {
		return Snapshot{}, invalid("training needs at least one image")
	}
	snap := Snapshot{ID: opaqueID(), Dataset: d.ID, Name: d.Name, Instructions: d.Instructions, Revision: d.Revision, Created: time.Now().UnixMilli(), Config: d.Config, Images: []SnapshotImage{}}
	if err = s.check("snapshots"); err != nil {
		return Snapshot{}, err
	}
	stage := "snapshots/.tmp-" + snap.ID
	if err = s.root.Mkdir(stage, 0755); err != nil {
		return Snapshot{}, err
	}
	defer s.root.RemoveAll(stage)
	if err = s.root.Mkdir(stage+"/images", 0755); err != nil {
		return Snapshot{}, err
	}
	if err = s.root.Mkdir(stage+"/masks", 0755); err != nil {
		return Snapshot{}, err
	}
	// Alternate only complete pairs in dataset order. Freeze one caption in
	// the existing worker format, without changing the editable dataset.
	nextDetailed := false
	for _, im := range d.Images {
		if strings.TrimSpace(im.DetailedCaption) != "" {
			paired := strings.TrimSpace(im.Caption) != ""
			if !paired || d.CaptionMode == "detailed" || (d.CaptionMode == "mixed" && nextDetailed) {
				im.Caption = im.DetailedCaption
			}
			if paired {
				nextDetailed = !nextDetailed
			}
		}
		im.DetailedCaption = ""
		src, err := s.imagePath(d, im.ID)
		if err != nil {
			return Snapshot{}, err
		}
		file := "images/" + imageName(im)
		caption := "images/" + im.ID + ".txt"
		if err = s.copy(src, stage+"/"+file, im.Size); err != nil {
			return Snapshot{}, err
		}
		if err = s.atomic(stage+"/"+caption, []byte(im.Caption)); err != nil {
			return Snapshot{}, err
		}
		if im.Mask != nil {
			raw, err := s.readMask(im.maskPath(id), *im.Mask)
			if err != nil {
				return Snapshot{}, err
			}
			if err = s.atomic(stage+"/masks/"+im.ID+".png", raw); err != nil {
				return Snapshot{}, err
			}
		}
		snap.Images = append(snap.Images, SnapshotImage{Image: im, File: file, CaptionFile: caption})
	}
	if err = s.save(stage+"/manifest.json", snap); err != nil {
		return Snapshot{}, err
	}
	if err = s.root.Rename(stage, "snapshots/"+snap.ID); err != nil {
		return Snapshot{}, err
	}
	s.syncDir("snapshots")
	return snap, nil
}
func (s *Store) copy(src, dst string, size int64) error {
	if err := s.check(src); err != nil {
		return err
	}
	in, err := s.root.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	info, err := in.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() != size {
		return invalid("source image size changed")
	}
	out, err := s.root.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	n, err := io.Copy(out, io.LimitReader(in, size+1))
	if err == nil && n != size {
		err = invalid("source image size changed")
	}
	if err == nil {
		err = out.Sync()
	}
	closeErr := out.Close()
	if err == nil {
		err = closeErr
	}
	return err
}
func (s *Store) getSnapshot(id string) (Snapshot, error) {
	dir, err := idPath("snapshots", id)
	if err != nil {
		return Snapshot{}, err
	}
	var snap Snapshot
	if err = s.readJSON(dir+"/manifest.json", &snap); err != nil {
		return Snapshot{}, err
	}
	d := Dataset{ID: snap.Dataset, Name: snap.Name, Instructions: snap.Instructions, Revision: snap.Revision, Created: snap.Created, Config: snap.Config, Images: []Image{}}
	if snap.ID != id || !validID(snap.Dataset) || snap.Revision < 1 || snap.Created <= 0 || len(snap.Images) == 0 {
		return Snapshot{}, invalid("invalid snapshot identity")
	}
	for _, im := range snap.Images {
		if im.Mask != nil {
			if !validID(im.ID) {
				return Snapshot{}, invalid("invalid mask image ID")
			}
			if _, err = s.readMask(dir+"/masks/"+im.ID+".png", *im.Mask); err != nil {
				return Snapshot{}, err
			}
		}
		if im.File != "images/"+imageName(im.Image) || im.CaptionFile != "images/"+im.ID+".txt" {
			return Snapshot{}, invalid("invalid snapshot image path")
		}
		if err = s.check(dir + "/" + im.File); err != nil {
			return Snapshot{}, err
		}
		info, err := s.root.Stat(dir + "/" + im.File)
		if err != nil {
			return Snapshot{}, err
		}
		if !info.Mode().IsRegular() || info.Size() != im.Size {
			return Snapshot{}, invalid("snapshot image size changed")
		}
		if err = s.check(dir + "/" + im.CaptionFile); err != nil {
			return Snapshot{}, err
		}
		f, err := s.root.Open(dir + "/" + im.CaptionFile)
		if err != nil {
			return Snapshot{}, err
		}
		raw, err := io.ReadAll(io.LimitReader(f, 8001))
		f.Close()
		if err != nil {
			return Snapshot{}, err
		}
		if string(raw) != im.Caption {
			return Snapshot{}, invalid("snapshot caption changed")
		}
		d.Images = append(d.Images, im.Image)
	}
	if err = validateDataset(d); err != nil {
		return Snapshot{}, err
	}
	return snap, nil
}
func (s *Store) GetSnapshot(id string) (Snapshot, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.getSnapshot(id)
}
func (s *Store) ValidateSnapshot(p Params) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.validateSnapshot(p)
}
func (s *Store) validateSnapshot(p Params) error {
	if err := ValidateParams(p); err != nil {
		return err
	}
	snap, err := s.getSnapshot(p.Dataset)
	if err != nil {
		return err
	}
	if !snap.Config.SameRun(p.Config) {
		return invalid("job config does not match immutable snapshot")
	}
	return nil
}

// ValidateResume checks the backend-owned boundary. The worker additionally
// validates checkpoint schema and its config fingerprint before copying state.
func (s *Store) ValidateResume(jobID int64, p Params) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if jobID <= 0 {
		return invalid("invalid resume job")
	}
	if err := s.validateSnapshot(p); err != nil {
		return err
	}
	dir := "runs/" + strconv.FormatInt(jobID, 10)
	files := 0
	var walk func(string) error
	walk = func(path string) error {
		if err := s.check(path); err != nil {
			return err
		}
		f, err := s.root.Open(path)
		if err != nil {
			return err
		}
		defer f.Close()
		info, err := f.Stat()
		if err != nil {
			return err
		}
		if info.Mode().IsRegular() {
			files++
			return nil
		}
		entries, err := f.ReadDir(-1)
		if err != nil {
			return err
		}
		for _, entry := range entries {
			if err := walk(path + "/" + entry.Name()); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(dir); err != nil {
		return err
	}
	if files == 0 {
		return invalid("run has no saved state")
	}
	return nil
}

// SafeOutputPath rejects absolute paths, traversal and symlinks in worker output
// paths. It is deliberately scoped to the final training output, not an artifact API.
func SafeOutputPath(dir, file string) (string, error) {
	if strings.Contains(file, "\\") || file == "" || !filepath.IsLocal(file) || filepath.Clean(file) != file {
		return "", invalid("unsafe output path")
	}
	info, err := os.Lstat(dir)
	if err != nil {
		return "", err
	}
	if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return "", invalid("unsafe output directory")
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return "", err
	}
	defer root.Close()
	current := ""
	for _, part := range strings.Split(filepath.ToSlash(file), "/") {
		if current == "" {
			current = part
		} else {
			current = filepath.Join(current, part)
		}
		info, err := root.Lstat(current)
		if err != nil {
			return "", err
		}
		if info.Mode()&os.ModeSymlink != 0 || (!info.IsDir() && !info.Mode().IsRegular()) {
			return "", invalid("unsafe output file")
		}
	}
	info, err = root.Stat(file)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("output is not a regular file")
	}
	return filepath.Join(dir, file), nil
}

// DiscardSnapshot rolls back a newly created snapshot when enqueue failed. It
// must only be called before a job references it; queued snapshots stay immutable.
func (s *Store) DiscardSnapshot(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	dir, err := idPath("snapshots", id)
	if err != nil {
		return err
	}
	if err = s.check(dir); err != nil {
		return err
	}
	if err = s.root.RemoveAll(dir); err != nil {
		return err
	}
	s.syncDir("snapshots")
	return nil
}
