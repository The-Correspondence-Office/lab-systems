package kinds

import (
	"encoding/json"
	"os"
	"os/exec"
	"testing"
)

func TestAceSong(t *testing.T) {
	cmd := exec.Command("python3", "../../../workers/ace/ace_worker.py", "manifest")
	cmd.Env = append(os.Environ(), "PYTHONPATH=../../../workers/sdk")
	manifest, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	r, err := Load(map[string][]byte{"ace": manifest})
	if err != nil {
		t.Fatal(err)
	}
	batch, err := r.Prepare("ace.t2m", json.RawMessage(`{"prompt":"Instrumental jazz"}`), 1, func() int64 { return 42 })
	if err != nil {
		t.Fatal(err)
	}
	var song struct {
		Duration, Seed int
		Format         string
	}
	if json.Unmarshal(batch[0], &song) != nil || song.Duration != 60 || song.Seed != 42 || song.Format != "mp3" {
		t.Fatalf("wrong defaults: %s", batch[0])
	}
}
