package media

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"labd/internal/testmedia"
)

func TestEmbeddedTexture(t *testing.T) {
	testmedia.Need(t)
	png, err := os.ReadFile(testmedia.PNG(t, "8x8"))
	if err != nil {
		t.Fatal(err)
	}
	doc := strings.Replace(testmedia.Triangle, `"byteLength":36`, fmt.Sprintf(`"byteLength":%d`, 36+len(png)), 1)
	doc = strings.Replace(doc, `],"accessors"`, fmt.Sprintf(`,{"buffer":0,"byteOffset":36,"byteLength":%d}],"images":[{"bufferView":1,"mimeType":"image/png"}],"textures":[{"source":0}],"accessors"`, len(png)), 1)
	path := filepath.Join(t.TempDir(), "upload")
	if err := os.WriteFile(path, testmedia.GLB(doc, png), 0600); err != nil {
		t.Fatal(err)
	}
	got, err := Probe(t.Context(), path)
	if err != nil || got != (Info{Media: Mesh, MIME: "model/gltf-binary", Ext: ".glb"}) {
		t.Fatalf("%+v %v", got, err)
	}
}

func TestRejectUnsafeGLB(t *testing.T) {
	path := filepath.Join(t.TempDir(), "upload.glb")
	for name, doc := range map[string]string{
		"external buffer":    strings.Replace(testmedia.Triangle, `"byteLength"`, `"uri":"../other.bin","byteLength"`, 1),
		"external image":     `{"images":[{"bufferView":0,"mimeType":"image/png","u\u0072i":"https://example.org/x"}],` + testmedia.Triangle[1:],
		"data URI":           `{"extras":{"uri":"data:,x"},` + testmedia.Triangle[1:],
		"missing image view": `{"images":[{"mimeType":"image/png"}],` + testmedia.Triangle[1:],
		"duplicate images":   `{"images":[{}],"Images":[],` + testmedia.Triangle[1:],
		"vector image":       `{"images":[{"mimeType":"image/svg+xml","bufferView":0}],` + testmedia.Triangle[1:],
		"bad image index":    `{"images":[{"mimeType":"image/png","bufferView":1}],` + testmedia.Triangle[1:],
		"overflow":           strings.Replace(testmedia.Triangle, `"buffer":0`, `"buffer":0,"byteOffset":4294967295`, 1),
		"oversized buffer":   strings.Replace(testmedia.Triangle, `36`, `40`, 1),
		"no mesh":            strings.Replace(testmedia.Triangle, `meshes`, `nodes`, 1),
		"invalid JSON":       testmedia.Triangle + `{}`,
	} {
		if err := os.WriteFile(path, testmedia.GLB(doc, nil), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := Probe(t.Context(), path); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: %v", name, err)
		}
	}
}
