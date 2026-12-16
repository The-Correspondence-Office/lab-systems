package training

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func tensorFile(header string, data []byte) []byte {
	out := make([]byte, 8)
	binary.LittleEndian.PutUint64(out, uint64(len(header)))
	out = append(out, []byte(header)...)
	return append(out, data...)
}
func validTensor() []byte {
	return tensorFile(`{"layer.lora_A.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"__metadata__":{"format":"pt"}}`, []byte{0, 0, 0, 0})
}

func TestSafetensorsValidation(t *testing.T) {
	if err := validateSafetensors(bytes.NewReader(validTensor()), int64(len(validTensor()))); err != nil {
		t.Fatal(err)
	}
	for _, data := range [][]byte{
		[]byte("not safetensors"), tensorFile(`{"__metadata__":{}}`, nil),
		tensorFile(`{"x.lora":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}`, make([]byte, 4)),
		tensorFile(`{"x.lora":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}`, make([]byte, 5)),
		tensorFile(`{"x.lora":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y.lora":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`, make([]byte, 4)),
		tensorFile(`{"x.lora":{"dtype":"PICKLE","shape":[1],"data_offsets":[0,4]}}`, make([]byte, 4)),
		tensorFile(`{"x.lora":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"unknown":true}}`, make([]byte, 4)),
	} {
		if validateSafetensors(bytes.NewReader(data), int64(len(data))) == nil {
			t.Fatalf("accepted unsafe tensor %q", data)
		}
	}
}

func TestLoRAImportCatalogChecksumAndSafety(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	snap, err := s.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	p := Params{Config: snap.Config, Dataset: snap.ID}
	work := t.TempDir()
	os.Mkdir(filepath.Join(work, "out"), 0755)
	src := filepath.Join(work, "out", "final.safetensors")
	raw := validTensor()
	os.WriteFile(src, raw, 0600)
	l, err := s.ImportLoRA(7, p, work, "out/final.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	if l.JobID != 7 || l.SHA256 != hex.EncodeToString(sum[:]) || l.Dataset != snap.ID || !l.Config.Equal(p.Config) {
		t.Fatalf("LoRA %+v", l)
	}
	again, err := s.ImportLoRA(7, p, work, "out/final.safetensors")
	if err != nil || again.ID != l.ID {
		t.Fatalf("non-idempotent import %+v %v", again, err)
	}
	list, err := s.LoRAs()
	if err != nil || len(list) != 1 {
		t.Fatalf("catalog %+v %v", list, err)
	}
	path, err := s.LoRAPath(l.ID)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(path)
	if !bytes.Equal(data, raw) {
		t.Fatal("wrong managed bytes")
	}
	for _, file := range []string{"../escape", src, "out/../out/final.safetensors"} {
		if _, err := s.ImportLoRA(8, p, work, file); err == nil {
			t.Fatalf("accepted %s", file)
		}
	}
	os.Symlink(filepath.Join(work, "out"), filepath.Join(work, "linked"))
	if _, err := s.ImportLoRA(8, p, work, "linked/final.safetensors"); err == nil {
		t.Fatal("accepted intermediate symlink")
	}
	os.WriteFile(path, append([]byte{1}, raw[1:]...), 0600)
	if _, err := s.LoRAPath(l.ID); err == nil {
		t.Fatal("served corrupt checksum")
	}
	sidecar := filepath.Join(s.dir, "loras", l.ID+".json")
	content, _ := os.ReadFile(sidecar)
	var obj map[string]any
	json.Unmarshal(content, &obj)
	obj["id"] = "../outside"
	content, _ = json.Marshal(obj)
	os.WriteFile(sidecar, content, 0600)
	if _, err := s.GetLoRA(l.ID); err == nil {
		t.Fatal("accepted corrupt record")
	}
}

func TestRejectSymlinkedOutputRoot(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "lora.safetensors"), validTensor(), 0600)
	link := filepath.Join(t.TempDir(), "linked")
	os.Symlink(dir, link)
	if _, err := SafeOutputPath(link, "lora.safetensors"); err == nil {
		t.Fatal("accepted symlinked work directory")
	}
}

func TestLoRAImportReusesVerifiedArtifactWithoutWork(t *testing.T) {
	s := newStore(t)
	d := withImage(t, s)
	snap, err := s.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	p := Params{Config: snap.Config, Dataset: snap.ID}
	work := t.TempDir()
	if err := os.WriteFile(filepath.Join(work, "final.safetensors"), validTensor(), 0600); err != nil {
		t.Fatal(err)
	}
	first, err := s.ImportLoRA(17, p, work, "final.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(work); err != nil {
		t.Fatal(err)
	}
	again, err := s.ImportLoRA(17, p, work, "final.safetensors")
	if err != nil || again.ID != first.ID {
		t.Fatalf("reuse without disposable output: %+v %v", again, err)
	}
	mismatch := p
	mismatch.Config.Name = "different"
	if _, err := s.ImportLoRA(17, mismatch, work, "final.safetensors"); err == nil {
		t.Fatal("reused artifact for different config")
	}
	if err := os.WriteFile(filepath.Join(s.dir, "loras", first.ID+".safetensors"), bytes.Repeat([]byte{0}, int(first.Size)), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.ImportLoRA(17, p, work, "final.safetensors"); err == nil {
		t.Fatal("reused corrupt artifact")
	}
}
