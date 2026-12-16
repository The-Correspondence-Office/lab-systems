package training

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func checkpointParams(t *testing.T, s *Store) Params {
	t.Helper()
	d := withImage(t, s)
	snap, err := s.Snapshot(d.ID, d.Revision)
	if err != nil {
		t.Fatal(err)
	}
	return Params{Config: snap.Config, Dataset: snap.ID}
}
func checkpointFixture(t *testing.T, s *Store, p Params, step int) string {
	t.Helper()
	run := "runs/7"
	if err := os.MkdirAll(filepath.Join(s.dir, run, "checkpoints"), 0755); err != nil {
		t.Fatal(err)
	}
	fp := strings.Repeat("a", 64)
	if err := s.save(run+"/run.json", map[string]any{"config": p.Config, "dataset": p.Dataset, "fingerprint": fp, "resume_from": p.ResumeFrom}); err != nil {
		t.Fatal(err)
	}
	dir := fmt.Sprintf("%s/checkpoints/step-%09d-%s", run, step, opaqueID())
	if err := os.Mkdir(filepath.Join(s.dir, dir), 0755); err != nil {
		t.Fatal(err)
	}
	files := map[string]string{}
	for name, data := range map[string][]byte{"adapter.safetensors": validTensor(), "optimizer.pt": []byte("opaque optimizer state")} {
		if err := os.WriteFile(filepath.Join(s.dir, dir, name), data, 0600); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		files[name] = hex.EncodeToString(sum[:])
	}
	if err := s.save(dir+"/manifest.json", map[string]any{"fingerprint": fp, "step": step, "files": files}); err != nil {
		t.Fatal(err)
	}
	return dir
}
func TestCheckpointsPendingAndActualSteps(t *testing.T) {
	s := newStore(t)
	p := checkpointParams(t, s)
	pending, err := s.Checkpoints(7, p)
	if err != nil || len(pending) != 0 {
		t.Fatalf("pending: %v %v", pending, err)
	}
	checkpointFixture(t, s, p, 311)
	checkpointFixture(t, s, p, 2)
	os.MkdirAll(filepath.Join(s.dir, "runs/7/checkpoints/.partial-ignored"), 0755)
	got, err := s.Checkpoints(7, p)
	if err != nil || len(got) != 2 || got[0].Step != 2 || got[1].Step != 311 || got[0].LoRA != nil {
		t.Fatalf("actual: %+v %v", got, err)
	}
}
func TestCheckpointsFailClosed(t *testing.T) {
	cases := map[string]func(*testing.T, *Store, Params, string){
		"incomplete": func(t *testing.T, s *Store, p Params, d string) { os.Remove(filepath.Join(s.dir, d, "optimizer.pt")) },
		"symlink adapter": func(t *testing.T, s *Store, p Params, d string) {
			f := filepath.Join(s.dir, d, "adapter.safetensors")
			os.Remove(f)
			os.Symlink("optimizer.pt", f)
		},
		"symlink bundle": func(t *testing.T, s *Store, p Params, d string) {
			os.Rename(filepath.Join(s.dir, d), filepath.Join(s.dir, "bundle"))
			os.Symlink(filepath.Join(s.dir, "bundle"), filepath.Join(s.dir, d))
		},
		"symlink manifest": func(t *testing.T, s *Store, p Params, d string) {
			f := filepath.Join(s.dir, d, "manifest.json")
			os.Rename(f, f+".real")
			os.Symlink("manifest.json.real", f)
		},
		"ambiguous": func(t *testing.T, s *Store, p Params, d string) { checkpointFixture(t, s, p, 311) },
		"bad hash": func(t *testing.T, s *Store, p Params, d string) {
			s.save(d+"/manifest.json", map[string]any{"fingerprint": strings.Repeat("a", 64), "step": 311, "files": map[string]string{"adapter.safetensors": "bad", "optimizer.pt": strings.Repeat("a", 64)}})
		},
		"wrong fingerprint": func(t *testing.T, s *Store, p Params, d string) {
			raw, _ := os.ReadFile(filepath.Join(s.dir, d, "manifest.json"))
			os.WriteFile(filepath.Join(s.dir, d, "manifest.json"), bytes.ReplaceAll(raw, []byte(strings.Repeat("a", 64)), []byte(strings.Repeat("b", 64))), 0600)
		},
		"bad run config": func(t *testing.T, s *Store, p Params, d string) {
			p.Name = "other"
			s.save("runs/7/run.json", map[string]any{"config": p.Config, "dataset": p.Dataset, "fingerprint": strings.Repeat("a", 64), "resume_from": 0})
		},
		"bad dataset": func(t *testing.T, s *Store, p Params, d string) {
			s.save("runs/7/run.json", map[string]any{"config": p.Config, "dataset": opaqueID(), "fingerprint": strings.Repeat("a", 64), "resume_from": 0})
		},
		"past max": func(t *testing.T, s *Store, p Params, d string) { checkpointFixture(t, s, p, p.Steps+1) },
	}
	for name, change := range cases {
		t.Run(name, func(t *testing.T) {
			s := newStore(t)
			p := checkpointParams(t, s)
			dir := checkpointFixture(t, s, p, 311)
			change(t, s, p, dir)
			if _, err := s.Checkpoints(7, p); err == nil {
				t.Fatal("accepted unsafe checkpoint")
			}
		})
	}
}
func TestCheckpointPromotionRenameAndFinalIdempotency(t *testing.T) {
	for _, finalFirst := range []bool{false, true} {
		t.Run(fmt.Sprint(finalFirst), func(t *testing.T) {
			s := newStore(t)
			p := checkpointParams(t, s)
			dir := checkpointFixture(t, s, p, 311)
			checkpointFixture(t, s, p, p.Steps)
			var final LoRA
			var err error
			if finalFirst {
				final, err = s.ImportLoRA(7, p, filepath.Join(s.dir, dir), "adapter.safetensors")
				if err != nil {
					t.Fatal(err)
				}
			}
			original, _ := os.ReadFile(filepath.Join(s.dir, dir, "adapter.safetensors"))
			optimizer, _ := os.ReadFile(filepath.Join(s.dir, dir, "optimizer.pt"))
			l, err := s.PromoteCheckpoint(7, p, 311, "favorite")
			if err != nil {
				t.Fatal(err)
			}
			renamed, err := s.PromoteCheckpoint(7, p, 311, "new nickname")
			if err != nil || l.ID != renamed.ID || renamed.Nickname != "new nickname" || renamed.Name != p.Name || !renamed.Config.Equal(p.Config) || l.SHA256 != renamed.SHA256 || renamed.Step != 311 {
				t.Fatalf("rename: %+v %v", renamed, err)
			}
			promotedFinal, err := s.PromoteCheckpoint(7, p, p.Steps, "final nickname")
			if err != nil {
				t.Fatal(err)
			}
			if finalFirst && final.ID != promotedFinal.ID {
				t.Fatal("legacy final lost ID")
			}
			auto, err := s.ImportLoRA(7, p, "/nonexistent", "final.safetensors")
			if err != nil || auto.ID != promotedFinal.ID || auto.ID == l.ID {
				t.Fatalf("final import: %+v %v", auto, err)
			}
			got, _ := s.Checkpoints(7, p)
			if len(got) != 2 || got[0].LoRA == nil || got[0].LoRA.ID != l.ID {
				t.Fatalf("catalog binding: %+v", got)
			}
			after, _ := os.ReadFile(filepath.Join(s.dir, dir, "adapter.safetensors"))
			afterOpt, _ := os.ReadFile(filepath.Join(s.dir, dir, "optimizer.pt"))
			if !bytes.Equal(original, after) || !bytes.Equal(optimizer, afterOpt) {
				t.Fatal("source mutated")
			}
			for _, nickname := range []string{"", "  ", "two\nlines", strings.Repeat("x", 81)} {
				if _, err := s.PromoteCheckpoint(7, p, 311, nickname); err == nil {
					t.Fatalf("accepted %q", nickname)
				}
			}
		})
	}
}
func TestCheckpointPromotionChecksPayload(t *testing.T) {
	for _, data := range [][]byte{bytes.Repeat([]byte("x"), len(validTensor())), []byte("not safetensors")} {
		t.Run(fmt.Sprint(len(data)), func(t *testing.T) {
			s := newStore(t)
			p := checkpointParams(t, s)
			dir := checkpointFixture(t, s, p, 311)
			os.WriteFile(filepath.Join(s.dir, dir, "adapter.safetensors"), data, 0600)
			if len(data) != len(validTensor()) {
				sum := sha256.Sum256(data)
				opt := sha256.Sum256([]byte("opaque optimizer state"))
				s.save(dir+"/manifest.json", map[string]any{"fingerprint": strings.Repeat("a", 64), "step": 311, "files": map[string]string{"adapter.safetensors": hex.EncodeToString(sum[:]), "optimizer.pt": hex.EncodeToString(opt[:])}})
			}
			if _, err := s.PromoteCheckpoint(7, p, 311, "bad"); err == nil {
				t.Fatal("accepted corrupt payload")
			}
			all, err := s.LoRAs()
			if err != nil || len(all) != 0 {
				t.Fatalf("published corrupt catalog: %+v %v", all, err)
			}
		})
	}
}

func TestAutomaticFinalIgnoresIntermediateAndLegacyFinalKeepsID(t *testing.T) {
	s := newStore(t)
	p := checkpointParams(t, s)
	mid := checkpointFixture(t, s, p, 311)
	finalDir := checkpointFixture(t, s, p, p.Steps)
	// Different, valid tensor bytes prove the final importer selects final weights.
	raw := validTensor()
	raw[len(raw)-1] = 1
	os.WriteFile(filepath.Join(s.dir, finalDir, "adapter.safetensors"), raw, 0600)
	sum := sha256.Sum256(raw)
	opt := sha256.Sum256([]byte("opaque optimizer state"))
	s.save(finalDir+"/manifest.json", map[string]any{"fingerprint": strings.Repeat("a", 64), "step": p.Steps, "files": map[string]string{"adapter.safetensors": hex.EncodeToString(sum[:]), "optimizer.pt": hex.EncodeToString(opt[:])}})
	intermediate, err := s.PromoteCheckpoint(7, p, 311, "middle")
	if err != nil {
		t.Fatal(err)
	}
	final, err := s.ImportLoRA(7, p, s.dir, finalDir+"/adapter.safetensors")
	if err != nil || final.ID == intermediate.ID || final.SHA256 == intermediate.SHA256 || final.Step != p.Steps {
		t.Fatalf("final: %+v %v", final, err)
	}
	// Simulate an existing sidecar without either optional field.
	final.Step = 0
	final.Nickname = ""
	if err = s.save("loras/"+final.ID+".json", final); err != nil {
		t.Fatal(err)
	}
	loaded, err := s.GetLoRA(final.ID)
	if err != nil || loaded.Step != 0 || loaded.EffectiveStep() != p.Steps {
		t.Fatalf("legacy: %+v %v", loaded, err)
	}
	renamed, err := s.PromoteCheckpoint(7, p, p.Steps, "legacy final")
	if err != nil || renamed.ID != final.ID || renamed.Name != p.Name || renamed.Nickname != "legacy final" {
		t.Fatalf("legacy rename: %+v %v", renamed, err)
	}
	auto, err := s.ImportLoRA(7, p, "/gone", "final.safetensors")
	if err != nil || auto.ID != final.ID {
		t.Fatalf("legacy completion: %+v %v", auto, err)
	}
	all, err := s.LoRAs()
	if err != nil || len(all) != 2 {
		t.Fatalf("catalog: %+v %v", all, err)
	}
	source, _ := os.ReadFile(filepath.Join(s.dir, mid, "adapter.safetensors"))
	if !bytes.Equal(source, validTensor()) {
		t.Fatal("intermediate source changed")
	}
}

func TestCheckpointListingDoesNotHashPayloads(t *testing.T) {
	s := newStore(t)
	p := checkpointParams(t, s)
	dir := checkpointFixture(t, s, p, 311)
	raw := validTensor()
	raw[len(raw)-1] = 1
	os.WriteFile(filepath.Join(s.dir, dir, "adapter.safetensors"), raw, 0600)
	os.WriteFile(filepath.Join(s.dir, dir, "optimizer.pt"), []byte("changed optimizer state"), 0600)
	if all, err := s.Checkpoints(7, p); err != nil || len(all) != 1 {
		t.Fatalf("listing hashed payloads: %+v %v", all, err)
	}
	if _, err := s.PromoteCheckpoint(7, p, 311, "bad hash"); err == nil {
		t.Fatal("promotion skipped adapter checksum")
	}
}

func TestLoRANicknameAndStepMetadataValidation(t *testing.T) {
	s := newStore(t)
	p := checkpointParams(t, s)
	dir := checkpointFixture(t, s, p, 311)
	l, err := s.PromoteCheckpoint(7, p, 311, strings.Repeat("猫", 80))
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range []func(*LoRA){
		func(l *LoRA) { l.Step = -1 }, func(l *LoRA) { l.Step = p.Steps + 1 },
		func(l *LoRA) { l.Nickname = " " }, func(l *LoRA) { l.Nickname = "x\u2028y" },
		func(l *LoRA) { l.Name = "renamed original" },
	} {
		bad := l
		change(&bad)
		if err = s.save("loras/"+l.ID+".json", bad); err != nil {
			t.Fatal(err)
		}
		if _, err = s.GetLoRA(l.ID); err == nil {
			t.Fatalf("accepted invalid metadata %+v", bad)
		}
	}
	if err = s.save("loras/"+l.ID+".json", l); err != nil {
		t.Fatal(err)
	}
	// The selected adapter remains read-only regardless of catalog corruption.
	raw, _ := os.ReadFile(filepath.Join(s.dir, dir, "adapter.safetensors"))
	if !bytes.Equal(raw, validTensor()) {
		t.Fatal("source changed")
	}
}
