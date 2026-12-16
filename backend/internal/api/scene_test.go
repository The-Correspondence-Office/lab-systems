package api

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"slices"
	"testing"

	"labd/internal/kinds"
	"labd/internal/media"
	"labd/internal/store"
	"labd/internal/testmedia"
)

func TestSceneResult(t *testing.T) {
	f := newFixture(t)
	data := testmedia.SceneZip(t, zip.Store, "scene.json", "preview.jpg", "scene.splat", "points.ply", "view_000.jpg", "depth_000.png", "normal_000.png", "other/files.ply")
	if res, _ := f.do("POST", "/api/uploads", bytes.NewReader(data)); res.StatusCode != 415 {
		t.Fatal(res.Status)
	}
	path := t.TempDir() + "/scene.zip"
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	_, err := f.lib.Import(t.Context(), path, store.Item{Origin: store.OriginJob, Media: "scene", Owner: f.admin.ID})
	if err != nil {
		t.Fatal(err)
	}
	if code, item := f.json("GET", "/api/items/1", nil); code != 200 || item["media"] != "scene" || item["thumb"] != "/thumbs/1" || item["url"] != "/media/1" {
		t.Fatal(code, item)
	}
	if res, body := f.do("GET", "/media/1", nil); res.Header.Get("Content-Type") != "application/zip" || !bytes.Equal(body, data) {
		t.Fatal(res.Status)
	}
	if _, body := f.do("GET", "/thumbs/1", nil); string(body) != "preview.jpg" {
		t.Fatal(string(body))
	}
	for _, name := range []string{"scene.json", "scene.splat", "points.ply", "view_000.jpg", "depth_000.png", "normal_000.png"} {
		if res, body := f.do("GET", "/media/1/"+name, nil, "Range", "bytes=0-2"); res.StatusCode != 206 || string(body) != name[:3] {
			t.Error(name, res.Status, string(body))
		}
	}
	for _, name := range []string{"other%2Ffiles.ply", "..%2Fscene.json", "%5Cscene.json", "SCENE.JSON", "missing.jpg"} {
		if res, _ := f.do("GET", "/media/1/"+name, nil); res.StatusCode != 404 {
			t.Error(name, res.Status)
		}
	}
	bob := f.as(f.addUser("bob", "password", false))
	if res, _ := bob.do("GET", "/media/1/scene.json", nil); res.StatusCode != 404 {
		t.Fatal(res.Status)
	}
}

func TestInvalidScene(t *testing.T) {
	path := t.TempDir() + "/scene.zip"
	badSize := testmedia.SceneZip(t, zip.Store, "scene.json", "preview.jpg", "scene.splat")
	header := bytes.Index(badSize, []byte("PK\x01\x02"))
	binary.LittleEndian.PutUint32(badSize[header+20:], 999999)
	binary.LittleEndian.PutUint32(badSize[header+24:], 999999)
	for _, data := range [][]byte{badSize,
		testmedia.SceneZip(t, zip.Deflate, "scene.json", "preview.jpg", "scene.splat"),
		testmedia.SceneZip(t, zip.Store, "scene.json", "preview.jpg", "nested/scene.splat"),
		testmedia.SceneZip(t, zip.Store, "scene.json", "preview.jpg", "scene.splat", "scene.json"),
		testmedia.SceneZip(t, zip.Store, "scene.json", "preview.jpg", "scene.splat", "../bad"),
	} {
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := media.ProbeScene(path, "worldmirror.video"); err == nil {
			t.Error("accepted invalid scene")
		}
	}
}

func TestWorldMirrorKinds(t *testing.T) {
	reg, err := kinds.Load(map[string][]byte{"worldmirror": []byte(`{"worker":"worldmirror","kinds":[
 {"id":"worldmirror.images","form":"worldmirror","params":{},"inputs":[{"field":"images","media":["image"],"min":2,"max":32}],"output":"scene"},
 {"id":"worldmirror.video","form":"worldmirror","params":{},"inputs":[{"field":"video","media":["video"],"min":1,"max":1}],"output":"scene"}]}`)})
	if err != nil {
		t.Fatal(err)
	}
	f := newFixtureWith(t, func(o *Options) { o.Kinds = reg; o.Queue = &fakeQueue{} })
	for _, id := range []string{"worldmirror.images", "worldmirror.video"} {
		if code, out := f.json("GET", "/api/kinds/"+id+"/prompt-guide", nil); code != 200 || out["rules"] == nil {
			t.Error(id, code, out)
		}
	}
}

func TestFDAnyone(t *testing.T) {
	reg, err := kinds.Load(map[string][]byte{"fdanyone": []byte(`{"worker":"fdanyone","kinds":[
 {"id":"fdanyone.views","form":"fdanyone","params":{},"inputs":[{"field":"video","media":["video"],"min":1,"max":1},{"field":"references","media":["video"],"min":0,"max":3}],"output":"scene"},
 {"id":"fdanyone.reconstruct","form":"fdanyone","params":{},"inputs":[{"field":"views","source_kind":"fdanyone.views","media":["scene"],"min":1,"max":1}],"output":"scene"}]}`)})
	if err != nil {
		t.Fatal(err)
	}
	f := newFixtureWith(t, func(o *Options) { o.Kinds = reg; o.Queue = &fakeQueue{} })
	for _, id := range []string{"fdanyone.views", "fdanyone.reconstruct"} {
		if code, out := f.json("GET", "/api/kinds/"+id+"/prompt-guide", nil); code != 200 || out["rules"] == nil {
			t.Error(id, code, out)
		}
	}
	video, err := f.lib.Store.AddItem(t.Context(), store.Item{Origin: store.OriginUpload, Owner: f.admin.ID, Media: "video", File: "clip.mp4"})
	if err != nil {
		t.Fatal(err)
	}
	type entry = map[string]int64
	clips := []entry{{"item": video.ID}}
	code, out := f.json("POST", "/api/jobs", map[string]any{"kind": "fdanyone.views", "params": map[string]any{}, "inputs": map[string][]entry{"video": clips, "references": clips}})
	if code != 201 {
		t.Fatal(code, out)
	}
	views := int64(out["jobs"].([]any)[0].(float64))
	reconstruct := func(input entry, want int) int64 {
		t.Helper()
		code, out := f.json("POST", "/api/jobs", map[string]any{"kind": "fdanyone.reconstruct", "params": map[string]any{}, "inputs": map[string][]entry{"views": {input}}})
		if code != want {
			t.Fatal(code, out)
		}
		if code == 201 {
			return int64(out["jobs"].([]any)[0].(float64))
		}
		return 0
	}
	result := reconstruct(entry{"job": views}, 201)
	reconstruct(entry{"job": result}, 400)
	reconstruct(entry{"job": views, "output": 1}, 400)
	for _, tc := range []struct {
		job        int64
		kind, clip string
		files      []string
		want       int
	}{
		{views, "fdanyone.views", "view_000.mp4", []string{"cameras.json", "metadata.json", "view_001.mp4", "view_002.mp4", "view_003.mp4", "view_004.mp4", "view_005.mp4"}, 201},
		{result, "fdanyone.reconstruct", "orbit.mp4", []string{"latest.npz", "motion.bin"}, 400},
	} {
		path := t.TempDir() + "/scene.zip"
		files := append([]string{"scene.json", "preview.jpg", tc.clip}, tc.files...)
		for i, name := range files {
			incomplete := slices.Delete(slices.Clone(files), i, i+1)
			if err := os.WriteFile(path, testmedia.SceneZip(t, zip.Store, incomplete...), 0600); err != nil {
				t.Fatal(err)
			}
			if _, err := media.ProbeScene(path, tc.kind); err == nil {
				t.Errorf("%s accepted without %s", tc.kind, name)
			}
		}
		data := testmedia.SceneZip(t, zip.Store, files...)
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		item, err := f.lib.Import(t.Context(), path, store.Item{Origin: store.OriginJob, JobID: &tc.job, Kind: tc.kind, Media: "scene"})
		if err != nil {
			t.Fatal(err)
		}
		reconstruct(entry{"item": item.ID}, tc.want)
		if res, body := f.do("GET", fmt.Sprintf("/media/%d/%s", item.ID, tc.clip), nil, "Range", "bytes=0-2"); res.StatusCode != 206 || res.Header.Get("Content-Type") != "video/mp4" || string(body) != tc.clip[:3] {
			t.Error(res.Status, res.Header, string(body))
		}
	}
}
