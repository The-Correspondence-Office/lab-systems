package training

import (
	"bytes"
	"context"
	"encoding/binary"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"labd/internal/media"
)

const maxPixels int64 = 64 << 20

func (s *Store) AddImage(ctx context.Context, id, name string, r io.Reader) (Dataset, error) {
	// Capture the revision and limits, but never hold the manifest lock while
	// reading an HTTP body or decoding/probing untrusted image data.
	d, err := s.Get(id)
	if err != nil {
		return Dataset{}, err
	}
	if len(d.Images) >= MaxImages {
		return Dataset{}, ErrLimit
	}
	if d.Revision == math.MaxInt64 {
		return Dataset{}, ErrConflict
	}
	revision := d.Revision
	name = filepath.Base(strings.ReplaceAll(name, "\\", "/"))
	if name == "." || name == "" {
		name = "image"
	}
	if !validText(name, 255, true) {
		return Dataset{}, invalid("invalid image name")
	}
	var total int64
	for _, im := range d.Images {
		total += im.Size
		if im.Mask != nil {
			total += im.Mask.Size
		}
	}
	limit := min(s.maxImageBytes, MaxDatasetBytes-total)
	// Stage outside the dataset: concurrent dataset deletion cannot remove the
	// in-flight upload, and unpublished bytes are never visible to snapshots.
	tmp := ".tmp-upload-" + opaqueID()
	defer s.root.Remove(tmp)
	f, err := s.root.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return Dataset{}, err
	}
	n, err := io.Copy(f, io.LimitReader(r, limit+1))
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return Dataset{}, err
	}
	if n > limit {
		return Dataset{}, ErrLimit
	}
	raw, err := s.root.ReadFile(tmp)
	if err != nil {
		return Dataset{}, err
	}
	width, height, mime, err := validateImage(ctx, filepath.Join(s.dir, tmp), raw)
	if err != nil {
		return Dataset{}, err
	}
	im := Image{ID: opaqueID(), Name: name, Tags: []string{}, Width: width, Height: height, Size: n, MIME: mime}

	s.mu.Lock()
	defer s.mu.Unlock()
	if err = ctx.Err(); err != nil {
		return Dataset{}, err
	}
	d, err = s.get(id)
	if err != nil {
		return Dataset{}, err
	}
	if d.Revision != revision {
		return Dataset{}, ErrConflict
	}
	total = 0
	for _, existing := range d.Images {
		total += existing.Size
		if existing.Mask != nil {
			total += existing.Mask.Size
		}
	}
	if len(d.Images) >= MaxImages || n > s.maxImageBytes || n > MaxDatasetBytes-total {
		return Dataset{}, ErrLimit
	}
	dir := "datasets/" + id + "/images"
	if err = s.check(dir); err != nil {
		return Dataset{}, err
	}
	dst := dir + "/" + imageName(im)
	if err = s.root.Rename(tmp, dst); err != nil {
		return Dataset{}, err
	}
	s.syncDir(dir)
	d.Images = append(d.Images, im)
	d.Revision++
	if err = s.save("datasets/"+id+"/manifest.json", d); err != nil {
		_ = s.root.Remove(dst)
		return Dataset{}, err
	}
	return d, nil
}

func validateImage(ctx context.Context, path string, raw []byte) (int, int, string, error) {
	mime := ""
	switch {
	case bytes.HasPrefix(raw, []byte("\x89PNG\r\n\x1a\n")):
		mime = "image/png"
		pos := 8
		ended := false
		for pos+12 <= len(raw) {
			size := int64(binary.BigEndian.Uint32(raw[pos:]))
			if size > int64(len(raw)-pos-12) {
				break
			}
			kind := string(raw[pos+4 : pos+8])
			pos += 12 + int(size)
			if kind == "acTL" || kind == "fcTL" || kind == "fdAT" {
				return 0, 0, "", invalid("animated PNG is not supported")
			}
			if kind == "IEND" {
				ended = size == 0 && pos == len(raw)
				break
			}
		}
		if !ended {
			return 0, 0, "", invalid("invalid or multi-frame PNG")
		}
	case bytes.HasPrefix(raw, []byte{0xff, 0xd8}):
		mime = "image/jpeg"
		if !singleJPEG(raw) {
			return 0, 0, "", invalid("invalid or multi-frame JPEG")
		}
	case len(raw) >= 12 && string(raw[:4]) == "RIFF" && string(raw[8:12]) == "WEBP":
		mime = "image/webp"
		if int64(binary.LittleEndian.Uint32(raw[4:8]))+8 != int64(len(raw)) {
			return 0, 0, "", invalid("invalid WebP size")
		}
		pos, frames := 12, 0
		for pos+8 <= len(raw) {
			kind := string(raw[pos : pos+4])
			if kind == "VP8 " || kind == "VP8L" {
				frames++
			}
			size := int64(binary.LittleEndian.Uint32(raw[pos+4:]))
			if kind == "ANIM" || kind == "ANMF" {
				return 0, 0, "", invalid("animated WebP is not supported")
			}
			if kind == "VP8X" && size >= 1 && pos+8 < len(raw) && raw[pos+8]&2 != 0 {
				return 0, 0, "", invalid("animated WebP is not supported")
			}
			if size > int64(len(raw)-pos-8) {
				return 0, 0, "", invalid("invalid WebP chunk")
			}
			pos += 8 + int(size) + (int(size) & 1)
		}
		if pos != len(raw) || frames != 1 {
			return 0, 0, "", invalid("invalid or multi-frame WebP chunks")
		}
	default:
		return 0, 0, "", invalid("only single-frame JPEG, PNG and WebP images are accepted")
	}
	if err := ctx.Err(); err != nil {
		return 0, 0, "", err
	}
	if mime != "image/webp" {
		cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
		if err != nil || cfg.Width < 1 || cfg.Height < 1 || int64(cfg.Width) > maxPixels/int64(cfg.Height) {
			return 0, 0, "", invalid("invalid or oversized image dimensions")
		}
		if _, _, err = image.Decode(bytes.NewReader(raw)); err != nil {
			return 0, 0, "", invalid("image decode: %v", err)
		}
		return cfg.Width, cfg.Height, mime, nil
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	info, err := media.Probe(ctx, path)
	if err != nil {
		return 0, 0, "", invalid("WebP probe: %v", err)
	}
	if info.MIME != mime || info.Width < 1 || info.Height < 1 || int64(info.Width) > maxPixels/int64(info.Height) {
		return 0, 0, "", invalid("invalid WebP dimensions")
	}
	if out, err := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-xerror", "-protocol_whitelist", "file", "-i", path, "-frames:v", "1", "-f", "null", "-").CombinedOutput(); err != nil {
		return 0, 0, "", invalid("WebP decode: %v: %.256s", err, out)
	}
	return info.Width, info.Height, mime, nil
}

// JPEG may contain several scans; entropy-coded bytes escape FF as FF00.
// Walk markers, not raw EOI searches (metadata may itself contain JPEGs).
func singleJPEG(b []byte) bool {
	pos := 2
	for pos < len(b) {
		if b[pos] != 0xff {
			return false
		}
		for pos < len(b) && b[pos] == 0xff {
			pos++
		}
		if pos >= len(b) {
			return false
		}
		marker := b[pos]
		pos++
		if marker == 0xd9 {
			return pos == len(b)
		}
		if marker == 0x00 || marker == 0xd8 {
			return false
		}
		if marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7) {
			continue
		}
		if pos+2 > len(b) {
			return false
		}
		n := int(binary.BigEndian.Uint16(b[pos:]))
		if n < 2 || n > len(b)-pos {
			return false
		}
		pos += n
		if marker == 0xda {
			for pos < len(b) {
				if b[pos] != 0xff {
					pos++
					continue
				}
				if pos+1 >= len(b) {
					return false
				}
				next := b[pos+1]
				if next == 0x00 || (next >= 0xd0 && next <= 0xd7) {
					pos += 2
					continue
				}
				break
			}
		}
	}
	return false
}

// Thumbnail caches a generated JPEG separately from immutable owned images.
func (s *Store) Thumbnail(ctx context.Context, datasetID, imageID string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.get(datasetID)
	if err != nil {
		return "", err
	}
	src, err := s.imagePath(d, imageID)
	if err != nil {
		return "", err
	}
	dir := "datasets/" + d.ID + "/thumbs"
	if err = s.root.Mkdir(dir, 0755); err != nil && !os.IsExist(err) {
		return "", err
	}
	if err = s.check(dir); err != nil {
		return "", err
	}
	dst := dir + "/" + imageID + ".jpg"
	if _, err = s.root.Lstat(dst); err == nil {
		if err = s.check(dst); err != nil {
			return "", err
		}
		return filepath.Join(s.dir, dst), nil
	} else if !os.IsNotExist(err) {
		return "", err
	}
	tmp := dir + "/.tmp-" + opaqueID() + ".jpg"
	defer s.root.Remove(tmp)
	if err = media.Thumbnail(ctx, filepath.Join(s.dir, src), filepath.Join(s.dir, tmp)); err != nil {
		return "", err
	}
	if err = s.check(tmp); err != nil {
		return "", err
	}
	if err = s.root.Rename(tmp, dst); err != nil {
		return "", err
	}
	return filepath.Join(s.dir, dst), nil
}
