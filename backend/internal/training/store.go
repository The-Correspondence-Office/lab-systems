package training

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

const (
	MaxImages             = 100
	MaxImageBytes   int64 = 32 << 20
	MaxDatasetBytes int64 = 2 << 30
)

var (
	ErrNotFound = errors.New("training record not found")
	ErrConflict = errors.New("dataset revision conflict")
	ErrInvalid  = errors.New("invalid training data")
	ErrLimit    = errors.New("training storage limit exceeded")
)

type Image struct {
	Mask            *Mask    `json:"mask,omitempty"`
	DetailedCaption string   `json:"detailed_caption,omitempty"`
	ID              string   `json:"id"`
	Name            string   `json:"name"`
	Caption         string   `json:"caption"`
	Tags            []string `json:"tags"`
	Width           int      `json:"width"`
	Height          int      `json:"height"`
	Size            int64    `json:"size"`
	MIME            string   `json:"mime"`
}

type Dataset struct {
	CaptionMode  string  `json:"caption_mode,omitempty"`
	ID           string  `json:"id"`
	Name         string  `json:"name"`
	Instructions string  `json:"instructions"`
	Revision     int64   `json:"revision"`
	Created      int64   `json:"created"`
	Config       Config  `json:"config"`
	Images       []Image `json:"images"`
	Owner        int64   `json:"owner,omitempty"` // the user; 0 (from before accounts existed): the first user
}

// Store serializes manifest mutations within this labd instance. Every published
// manifest is a synced, atomic replacement; readers never see partial JSON.
type Store struct {
	mu            sync.Mutex
	dir           string
	root          *os.Root
	maxImageBytes int64
}

func Open(dir string) (*Store, error) {
	dir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	if err = os.MkdirAll(dir, 0755); err != nil {
		return nil, err
	}
	info, err := os.Lstat(dir)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("training directory must not be a symlink")
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	s := &Store{dir: dir, root: root, maxImageBytes: MaxImageBytes}
	for _, sub := range []string{"datasets", "snapshots", "runs", "loras"} {
		if err = root.Mkdir(sub, 0755); err != nil && !errors.Is(err, os.ErrExist) {
			root.Close()
			return nil, err
		}
		if err = s.check(sub); err != nil {
			root.Close()
			return nil, err
		}
	}
	return s, nil
}

func (s *Store) Close() error { return s.root.Close() }
func opaqueID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b[:])
}
func validID(id string) bool {
	if len(id) != 32 {
		return false
	}
	_, err := hex.DecodeString(id)
	return err == nil && strings.ToLower(id) == id
}
func invalid(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalid, fmt.Sprintf(format, args...))
}
func idPath(kind, id string) (string, error) {
	if !validID(id) {
		return "", ErrNotFound
	}
	return kind + "/" + id, nil
}

// check rejects symlinks (including intermediate components) and non-regular
// nodes. os.Root additionally confines actual IO if paths change concurrently.
func (s *Store) check(path string) error {
	if !filepath.IsLocal(path) || filepath.ToSlash(filepath.Clean(path)) != path || strings.Contains(path, "\\") {
		return invalid("unsafe path")
	}
	parts := strings.Split(path, "/")
	for i := range parts {
		info, err := s.root.Lstat(strings.Join(parts[:i+1], "/"))
		if errors.Is(err, os.ErrNotExist) {
			return ErrNotFound
		}
		if err != nil {
			return err
		}
		if info.Mode()&os.ModeSymlink != 0 || (!info.IsDir() && !info.Mode().IsRegular()) || (i < len(parts)-1 && !info.IsDir()) {
			return invalid("not a regular path: %s", path)
		}
	}
	return nil
}

func (s *Store) readJSON(path string, v any) error {
	if err := s.check(path); err != nil {
		return err
	}
	f, err := s.root.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, (4<<20)+1))
	if err != nil {
		return err
	}
	if len(raw) > 4<<20 {
		return invalid("manifest too large")
	}
	if err := decodeStrict(raw, v); err != nil {
		return invalid("manifest: %v", err)
	}
	return nil
}

func (s *Store) atomic(path string, data []byte) error {
	parent := filepath.ToSlash(filepath.Dir(path))
	if err := s.check(parent); err != nil {
		return err
	}
	if _, err := s.root.Lstat(path); err == nil {
		if err = s.check(path); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	tmp := parent + "/.tmp-" + opaqueID()
	defer s.root.Remove(tmp)
	f, err := s.root.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	if err = s.root.Rename(tmp, path); err != nil {
		return err
	}
	// Rename has committed. A directory sync failure must not trigger callers to
	// remove files now referenced by the published manifest.
	s.syncDir(parent)
	return nil
}
func (s *Store) syncDir(path string) {
	if d, err := s.root.Open(path); err == nil {
		defer d.Close()
		_ = d.Sync()
	}
}
func (s *Store) save(path string, v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return s.atomic(path, raw)
}

func (s *Store) get(id string) (Dataset, error) {
	dir, err := idPath("datasets", id)
	if err != nil {
		return Dataset{}, err
	}
	var d Dataset
	if err = s.readJSON(dir+"/manifest.json", &d); err != nil {
		return Dataset{}, err
	}
	if d.ID != id || d.Revision < 1 || d.Created <= 0 {
		return Dataset{}, invalid("invalid dataset identity")
	}
	if err = validateDataset(d); err != nil {
		return Dataset{}, err
	}
	return d, nil
}
func (s *Store) Get(id string) (Dataset, error) { s.mu.Lock(); defer s.mu.Unlock(); return s.get(id) }

func validateDataset(d Dataset) error {
	switch d.CaptionMode {
	case "", "short", "detailed", "mixed":
	default:
		return invalid("invalid caption mode")
	}
	if strings.TrimSpace(d.Name) == "" || !validText(d.Name, 80, true) || !validText(d.Instructions, 4000, false) {
		return invalid("invalid dataset name or instructions")
	}
	if err := ValidateConfig(d.Config); err != nil {
		return invalid("%v", err)
	}
	if len(d.Images) > MaxImages {
		return ErrLimit
	}
	seen := map[string]bool{}
	var total int64
	for _, im := range d.Images {
		if !validID(im.ID) || seen[im.ID] || !validText(im.Name, 255, true) || im.Width < 1 || im.Height < 1 || int64(im.Width) > maxPixels/int64(im.Height) || im.Size < 1 || im.Size > MaxImageBytes || extension(im.MIME) == "" {
			return invalid("invalid image metadata")
		}
		if err := ValidateCaption(im.DetailedCaption, nil); err != nil {
			return invalid("detailed %v", err)
		}
		if err := ValidateCaption(im.Caption, im.Tags); err != nil {
			return invalid("%v", err)
		}
		seen[im.ID] = true
		total += im.Size
		if im.Mask != nil {
			if !im.Mask.valid() || (d.Config.Base != "sft" && d.Config.Base != "base") {
				return invalid("subject masks require MOSS SFT or Base and valid mask metadata")
			}
			total += im.Mask.Size
		}
	}
	if total > MaxDatasetBytes {
		return ErrLimit
	}
	return nil
}

func (s *Store) List() ([]Dataset, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.check("datasets"); err != nil {
		return nil, err
	}
	dir, err := s.root.Open("datasets")
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	entries, err := dir.ReadDir(-1)
	if err != nil {
		return nil, err
	}
	out := []Dataset{}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".") {
			continue
		}
		d, err := s.get(e.Name())
		if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	slices.SortFunc(out, func(a, b Dataset) int {
		if a.Created != b.Created {
			if a.Created > b.Created {
				return -1
			}
			return 1
		}
		return strings.Compare(a.ID, b.ID)
	})
	return out, nil
}

func (s *Store) Create(name string, owner int64) (Dataset, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d := Dataset{ID: opaqueID(), Name: name, Revision: 1, Created: time.Now().UnixMilli(), Config: DefaultConfig(name), Images: []Image{}, Owner: owner}
	if err := validateDataset(d); err != nil {
		return Dataset{}, err
	}
	stage := "datasets/.tmp-" + d.ID
	if err := s.check("datasets"); err != nil {
		return Dataset{}, err
	}
	if err := s.root.Mkdir(stage, 0755); err != nil {
		return Dataset{}, err
	}
	defer s.root.RemoveAll(stage)
	if err := s.root.Mkdir(stage+"/images", 0755); err != nil {
		return Dataset{}, err
	}
	if err := s.save(stage+"/manifest.json", d); err != nil {
		return Dataset{}, err
	}
	if err := s.root.Rename(stage, "datasets/"+d.ID); err != nil {
		return Dataset{}, err
	}
	s.syncDir("datasets")
	return d, nil
}

func (s *Store) Update(id string, revision int64, name, instructions string, config Config, edits []ImageEdit) (Dataset, error) {
	return s.UpdateWithCaptionMode(id, revision, name, instructions, config, edits, nil)
}

// Omitted mode and detailed captions preserve values saved by newer clients.
func (s *Store) UpdateWithCaptionMode(id string, revision int64, name, instructions string, config Config, edits []ImageEdit, mode *string) (Dataset, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.get(id)
	if err != nil {
		return Dataset{}, err
	}
	if d.Revision != revision {
		return Dataset{}, ErrConflict
	}
	if d.Revision == math.MaxInt64 {
		return Dataset{}, ErrConflict
	}
	if len(edits) != len(d.Images) {
		return Dataset{}, invalid("images must contain every existing image exactly once")
	}
	byID := map[string]ImageEdit{}
	for _, e := range edits {
		if _, dup := byID[e.ID]; dup {
			return Dataset{}, invalid("duplicate image")
		}
		byID[e.ID] = e
	}
	for i := range d.Images {
		e, ok := byID[d.Images[i].ID]
		if !ok {
			return Dataset{}, invalid("unknown or missing image")
		}
		d.Images[i].Caption = e.Caption
		if e.DetailedCaption != nil {
			d.Images[i].DetailedCaption = *e.DetailedCaption
		}
		d.Images[i].Tags = slices.Clone(e.Tags)
		if d.Images[i].Tags == nil {
			d.Images[i].Tags = []string{}
		}
	}
	if mode != nil {
		d.CaptionMode = *mode
	}
	d.Name, d.Instructions, d.Config = name, instructions, config
	d.Revision++
	if err := validateDataset(d); err != nil {
		return Dataset{}, err
	}
	if err := s.save("datasets/"+id+"/manifest.json", d); err != nil {
		return Dataset{}, err
	}
	return d, nil
}
func (s *Store) Delete(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := s.get(id); err != nil {
		return err
	}
	dir := "datasets/" + id
	trash := "datasets/.deleted-" + opaqueID()
	if err := s.root.Rename(dir, trash); err != nil {
		return err
	}
	s.syncDir("datasets")
	return s.root.RemoveAll(trash)
}

func extension(mime string) string {
	switch mime {
	case "image/jpeg":
		return ".jpg"
	case "image/png":
		return ".png"
	case "image/webp":
		return ".webp"
	}
	return ""
}
func imageName(im Image) string { return im.ID + extension(im.MIME) }
func (s *Store) imagePath(d Dataset, imageID string) (string, error) {
	for _, im := range d.Images {
		if im.ID == imageID {
			rel := "datasets/" + d.ID + "/images/" + imageName(im)
			if err := s.check(rel); err != nil {
				return "", err
			}
			info, err := s.root.Stat(rel)
			if err != nil {
				return "", err
			}
			if !info.Mode().IsRegular() {
				return "", invalid("image is not a regular file")
			}
			return rel, nil
		}
	}
	return "", ErrNotFound
}
func (s *Store) ImagePath(datasetID, imageID string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.get(datasetID)
	if err != nil {
		return "", err
	}
	rel, err := s.imagePath(d, imageID)
	if err != nil {
		return "", err
	}
	return filepath.Join(s.dir, rel), nil
}
func (s *Store) DeleteImage(id, imageID string, revision int64) (Dataset, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.get(id)
	if err != nil {
		return Dataset{}, err
	}
	rel, err := s.imagePath(d, imageID)
	if err != nil {
		return Dataset{}, err
	}
	if d.Revision == math.MaxInt64 || (revision != 0 && revision != d.Revision) {
		return Dataset{}, ErrConflict
	}
	var mask string
	for _, im := range d.Images {
		if im.ID == imageID && im.Mask != nil {
			if revision == 0 {
				return Dataset{}, ErrConflict
			}
			mask = im.maskPath(id)
		}
	}
	d.Images = slices.DeleteFunc(d.Images, func(im Image) bool { return im.ID == imageID })
	d.Revision++
	if err := s.save("datasets/"+id+"/manifest.json", d); err != nil {
		return Dataset{}, err
	}
	_ = s.root.Remove(rel)
	if mask != "" {
		_ = s.root.Remove(mask)
	}
	return d, nil
}
