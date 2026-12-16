package training

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"image"
	"image/png"
	"math"
	"slices"
)

// Mask is an opaque grayscale PNG. White contributes to loss, black does not.
type Mask struct {
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
}

func (im Image) maskPath(dataset string) string {
	return "datasets/" + dataset + "/images/" + im.ID + "-" + im.Mask.SHA256 + ".png"
}
func (m Mask) valid() bool {
	_, err := hex.DecodeString(m.SHA256)
	return err == nil && len(m.SHA256) == 64 && m.Size > 0 && m.Size <= MaxImageBytes
}
func canonicalMask(raw []byte, im Image) ([]byte, error) {
	if int64(len(raw)) > MaxImageBytes {
		return nil, ErrLimit
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(raw))
	if err != nil || cfg.Width != im.Width || cfg.Height != im.Height {
		return nil, invalid("mask must be a PNG matching the image dimensions")
	}
	src, err := png.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, invalid("invalid mask PNG")
	}
	gray := image.NewGray(src.Bounds())
	nonempty := false
	for y := 0; y < im.Height; y++ {
		for x := 0; x < im.Width; x++ {
			r, g, b, a := src.At(x, y).RGBA()
			if r != g || g != b || a != 65535 {
				return nil, invalid("use an opaque grayscale mask")
			}
			gray.Pix[y*gray.Stride+x] = byte(r >> 8)
			nonempty = nonempty || r >= 256
		}
	}
	if !nonempty {
		return nil, invalid("paint the subject before saving the mask")
	}
	var out bytes.Buffer
	if err := png.Encode(&out, gray); err != nil {
		return nil, err
	}
	if int64(out.Len()) > MaxImageBytes {
		return nil, ErrLimit
	}
	return out.Bytes(), nil
}

// SetMask publishes new bytes before replacing the manifest. nil removes the mask.
func (s *Store) SetMask(id, imageID string, revision int64, raw []byte) (Dataset, error) {
	d, err := s.Get(id)
	if err != nil {
		return Dataset{}, err
	}
	if d.Revision != revision || revision == math.MaxInt64 {
		return Dataset{}, ErrConflict
	}
	i := slices.IndexFunc(d.Images, func(im Image) bool { return im.ID == imageID })
	if i < 0 {
		return Dataset{}, ErrNotFound
	}
	old := d.Images[i]
	im := &d.Images[i]
	im.Mask = nil
	if raw != nil {
		raw, err = canonicalMask(raw, old)
		if err != nil {
			return Dataset{}, err
		}
		im.Mask = &Mask{SHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), Size: int64(len(raw))}
	}
	d.Revision++
	if err = validateDataset(d); err != nil {
		return Dataset{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	current, err := s.get(id)
	if err != nil {
		return Dataset{}, err
	}
	if current.Revision != revision {
		return Dataset{}, ErrConflict
	}
	changed := old.Mask == nil || im.Mask == nil || *old.Mask != *im.Mask
	if im.Mask != nil {
		if err = s.atomic(im.maskPath(id), raw); err != nil {
			return Dataset{}, err
		}
	}
	if err = s.save("datasets/"+id+"/manifest.json", d); err != nil {
		if changed && im.Mask != nil {
			_ = s.root.Remove(im.maskPath(id))
		}
		return Dataset{}, err
	}
	if changed && old.Mask != nil {
		_ = s.root.Remove(old.maskPath(id))
	}
	return d, nil
}
func (s *Store) readMask(path string, m Mask) ([]byte, error) {
	if !m.valid() {
		return nil, invalid("invalid mask metadata")
	}
	if err := s.check(path); err != nil {
		return nil, err
	}
	info, err := s.root.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() != m.Size {
		return nil, invalid("invalid mask size")
	}
	raw, err := s.root.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != m.SHA256 {
		return nil, invalid("mask changed")
	}
	return raw, nil
}
func (s *Store) MaskPNG(id, imageID string) ([]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.get(id)
	if err != nil {
		return nil, err
	}
	for _, im := range d.Images {
		if im.ID == imageID && im.Mask != nil {
			return s.readMask(im.maskPath(id), *im.Mask)
		}
	}
	return nil, ErrNotFound
}
