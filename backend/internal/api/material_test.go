package api

import (
	"archive/zip"
	"bytes"
	"fmt"
	"io"
	"os"
	"testing"

	"labd/internal/store"
	"labd/internal/testmedia"
)

func TestMaterialDownload(t *testing.T) {
	f := newFixture(t)
	ctx := t.Context()
	id, err := f.lib.Store.AddJob(ctx, store.Job{Kind: "tatami.material", Worker: "tatami", Params: []byte("{}"), Owner: f.admin.ID, State: "done"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var path string
	var want [5][]byte
	for i := range 5 {
		item, err := f.lib.Import(ctx, testmedia.PNG(t, fmt.Sprintf("%dx8", 8+i*2)), store.Item{Origin: store.OriginJob, Owner: f.admin.ID, JobID: &id, Output: i})
		if err != nil {
			t.Fatal(err)
		}
		want[i], err = os.ReadFile(f.lib.MediaPath(item))
		if err != nil {
			t.Fatal(err)
		}
		path = fmt.Sprintf("/api/items/%d/material.zip", item.ID)
		if i == 3 {
			if res, _ := f.do("GET", path, nil); res.StatusCode != 404 {
				t.Fatal("incomplete set", res.Status)
			}
		}
	}
	if res, _ := f.as(f.addUser("other", "password", false)).do("GET", path, nil); res.StatusCode != 404 {
		t.Fatal(res.Status)
	}
	res, data := f.do("GET", path, nil)
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(res.Status, err)
	}
	for i, name := range []string{"basecolor.png", "normal.png", "height.png", "roughness.png", "ao.png"} {
		file, err := z.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(file)
		file.Close()
		if err != nil || !bytes.Equal(data, want[i]) {
			t.Fatalf("wrong %s: %v", name, err)
		}
	}
}
