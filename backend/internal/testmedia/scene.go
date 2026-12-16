package testmedia

import (
	"archive/zip"
	"bytes"
	"slices"
	"testing"
)

func SceneZip(t *testing.T, method uint16, names ...string) []byte {
	var b bytes.Buffer
	z := zip.NewWriter(&b)
	for _, name := range names {
		w, err := z.CreateHeader(&zip.FileHeader{Name: name, Method: method})
		if err != nil {
			t.Fatal(err)
		}
		if name == "scene.json" && slices.Contains(names, "view_000.mp4") {
			name = `{"views":6}`
		}
		if _, err = w.Write([]byte(name)); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}
