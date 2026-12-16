package media

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"os"
	"strings"
	"unicode/utf8"
)

// probeGLB only reads the headers and bounded JSON, never the BIN payload.
// Once the magic matches, malformed files must not fall through to ffprobe.
func probeGLB(path string) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	var h [20]byte
	n, err := io.ReadFull(f, h[:])
	if n < 4 || string(h[:4]) != "glTF" {
		return false, nil
	}
	if err != nil {
		return false, ErrUnsupported
	}
	stat, err := f.Stat()
	if err != nil {
		return false, err
	}
	word := binary.LittleEndian.Uint32
	size := word(h[12:16])
	if word(h[4:8]) != 2 || int64(word(h[8:12])) != stat.Size() {
		return false, ErrUnsupported
	}
	if string(h[16:]) != "JSON" || size > 4<<20 || size%4 != 0 || int64(size)+28 >= stat.Size() {
		return false, ErrUnsupported
	}
	doc := make([]byte, size)
	if _, err = io.ReadFull(f, doc); err != nil {
		return false, ErrUnsupported
	}
	var bin [8]byte
	if _, err = io.ReadFull(f, bin[:]); err != nil || string(bin[4:]) != "BIN\x00" {
		return false, ErrUnsupported
	}
	length := word(bin[:4])
	if length%4 != 0 || int64(size)+28+int64(length) != stat.Size() || !validMesh(doc, length) {
		return false, ErrUnsupported
	}
	return true, nil
}

// Check all object keys, including escaped names and extension data. Reject
// duplicate keys so different readers cannot disagree about the resources.
func standalone(d *json.Decoder, depth int) bool {
	if depth > 64 {
		return false
	}
	token, err := d.Token()
	if err != nil {
		return false
	}
	switch token {
	case json.Delim('{'):
		seen := map[string]bool{}
		for d.More() {
			key, err := d.Token()
			name, ok := key.(string)
			name = strings.ToUpper(name)
			if err != nil || !ok || name == "URI" || seen[name] || !standalone(d, depth+1) {
				return false
			}
			seen[name] = true
		}
	case json.Delim('['):
		for d.More() {
			if !standalone(d, depth+1) {
				return false
			}
		}
	default:
		return true
	}
	_, err = d.Token()
	return err == nil
}

// Check resource layout, not geometry. Buffer indices are required, even
// when zero. The BIN chunk can include up to three bytes of alignment padding.
func validMesh(doc []byte, bin uint32) bool {
	var g struct {
		Asset       struct{ Version string }
		Buffers     []struct{ ByteLength uint32 }
		BufferViews []struct {
			Buffer                 *uint32
			ByteOffset, ByteLength uint32
		}
		Images []struct {
			BufferView *uint32
			MimeType   string
		}
		Accessors []struct {
			BufferView *uint32
			Count      uint32
		}
		Meshes []struct {
			Primitives []struct{ Attributes struct{ Position *uint32 } }
		}
	}
	if !utf8.Valid(doc) || !standalone(json.NewDecoder(bytes.NewReader(doc)), 0) || json.Unmarshal(doc, &g) != nil {
		return false
	}
	if g.Asset.Version != "2.0" || len(g.Buffers) != 1 || len(g.Meshes) == 0 {
		return false
	}
	size := g.Buffers[0].ByteLength
	if size == 0 || size > bin || bin-size > 3 {
		return false
	}
	for _, v := range g.BufferViews {
		if v.Buffer == nil || *v.Buffer != 0 || v.ByteLength == 0 || v.ByteOffset > size || v.ByteLength > size-v.ByteOffset {
			return false
		}
	}
	for _, im := range g.Images {
		if im.BufferView == nil || *im.BufferView >= uint32(len(g.BufferViews)) {
			return false
		}
		// Do not accept document formats such as SVG that can refer to other files.
		switch im.MimeType {
		case "image/png", "image/jpeg", "image/webp", "image/ktx2", "image/avif":
		default:
			return false
		}
	}
	for _, m := range g.Meshes {
		if len(m.Primitives) == 0 {
			return false
		}
		for _, p := range m.Primitives {
			i := p.Attributes.Position
			if i == nil || *i >= uint32(len(g.Accessors)) {
				return false
			}
			a := g.Accessors[*i]
			if a.Count == 0 || a.BufferView == nil || *a.BufferView >= uint32(len(g.BufferViews)) {
				return false
			}
		}
	}
	return true
}
