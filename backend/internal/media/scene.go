package media

import (
	"archive/zip"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"regexp"
	"strings"
)

// ProbeScene is only for workers that declare a scene result.
func ProbeScene(path, kind string) (Info, error) {
	stat, err := os.Stat(path)
	if err != nil {
		return Info{}, err
	}
	z, err := zip.OpenReader(path)
	if err != nil {
		return Info{}, err
	}
	defer z.Close()
	files := map[string]*zip.File{}
	for _, f := range z.File {
		name := strings.TrimSuffix(f.Name, "/")
		if !fs.ValidPath(name) || name == "." || strings.ContainsAny(name, "\\:\x00") || files[name] != nil {
			return Info{}, fmt.Errorf("invalid scene path %q", f.Name)
		}
		if f.Method != zip.Store || f.Flags&1 != 0 || f.CompressedSize64 != f.UncompressedSize64 || !(f.Mode().IsRegular() || f.Mode().IsDir()) {
			return Info{}, fmt.Errorf("invalid scene entry %q", f.Name)
		}
		files[name] = f
	}
	required := []string{"scene.json", "preview.jpg"}
	switch kind {
	case "gvhmr.capture", "kimodo.motion":
		required = append(required, "motion.bvh", "skeleton.mp4")
	case "fdanyone.views":
		required = append(required, "metadata.json", "cameras.json")
		f := files["scene.json"]
		if f == nil || f.UncompressedSize64 > 65536 {
			return Info{}, fmt.Errorf("missing or oversized scene.json")
		}
		r, err := f.Open()
		if err != nil {
			return Info{}, err
		}
		defer r.Close()
		var meta struct {
			Views int `json:"views"`
		}
		if json.NewDecoder(io.LimitReader(r, 65536)).Decode(&meta) != nil || meta.Views < 6 || meta.Views > 72 || meta.Views%6 != 0 {
			return Info{}, fmt.Errorf("invalid view count")
		}
		for i := 0; i < meta.Views; i++ {
			required = append(required, fmt.Sprintf("view_%03d.mp4", i))
		}
	case "fdanyone.reconstruct":
		required = append(required, "orbit.mp4", "latest.npz", "motion.bin")
	default:
		required = append(required, "scene.splat")
	}
	for _, name := range required {
		f := files[name]
		if f == nil || !f.Mode().IsRegular() || f.UncompressedSize64 == 0 {
			return Info{}, fmt.Errorf("missing or empty %s", name)
		}
		if _, err := sceneOffset(f, stat.Size()); err != nil {
			return Info{}, err
		}
	}
	return Info{Media: Scene, MIME: "application/zip", Ext: ".zip"}, nil
}

var flatName = regexp.MustCompile(`^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$`)

// SceneFile returns a seekable slice of the stored bytes for HTTP ranges.
func SceneFile(src io.ReaderAt, size int64, name string) (*io.SectionReader, error) {
	if !flatName.MatchString(name) {
		return nil, fs.ErrNotExist
	}
	z, err := zip.NewReader(src, size)
	if err != nil {
		return nil, err
	}
	for _, f := range z.File {
		if f.Name != name || !f.Mode().IsRegular() || f.Method != zip.Store {
			continue
		}
		offset, err := sceneOffset(f, size)
		if err != nil {
			return nil, err
		}
		return io.NewSectionReader(src, offset, int64(f.CompressedSize64)), nil
	}
	return nil, fs.ErrNotExist
}

func sceneOffset(f *zip.File, size int64) (int64, error) {
	offset, err := f.DataOffset()
	if err != nil || offset < 0 || offset > size || f.CompressedSize64 > uint64(size-offset) {
		return 0, zip.ErrFormat
	}
	return offset, nil
}
