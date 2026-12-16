package training

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Checkpoint describes a published pair. Internal paths never enter the API.
type Checkpoint struct {
	Step   int    `json:"step"`
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
	LoRA   *LoRA  `json:"lora"`
	dir    string
}

var checkpointName = regexp.MustCompile(`^step-([0-9]{9})-[a-f0-9]{32}$`)

func validSHA256(value string) bool {
	raw, err := hex.DecodeString(value)
	return err == nil && len(raw) == sha256.Size && strings.ToLower(value) == value
}

// checkpointRun binds worker-owned identity to the frozen job, not client paths.
// The worker's fingerprint covers model assets too; we use that opaque identity
// to bind every bundle to this run, without reading model weights or optimizers.
func (s *Store) checkpointRun(jobID int64, p Params) (string, error) {
	var fields map[string]json.RawMessage
	if err := s.readJSON(fmt.Sprintf("runs/%d/run.json", jobID), &fields); err != nil {
		return "", err
	}
	var c Config
	var dataset, fp string
	var resume int64
	if json.Unmarshal(fields["config"], &c) != nil || json.Unmarshal(fields["dataset"], &dataset) != nil || json.Unmarshal(fields["fingerprint"], &fp) != nil || json.Unmarshal(fields["resume_from"], &resume) != nil || !c.Equal(p.Config) || dataset != p.Dataset || resume != p.ResumeFrom || !validSHA256(fp) {
		return "", invalid("run identity does not match frozen job")
	}
	return fp, nil
}

func (s *Store) checkpoints(jobID int64, p Params) ([]Checkpoint, error) {
	if jobID <= 0 {
		return nil, invalid("invalid training job")
	}
	if err := ValidateParams(p); err != nil {
		return nil, err
	}
	out := []Checkpoint{}
	run := fmt.Sprintf("runs/%d", jobID)
	if err := s.check(run); errors.Is(err, ErrNotFound) {
		return out, nil
	} else if err != nil {
		return nil, err
	}
	// A newly created run directory may precede run.json. Once bundles exist,
	// however, a missing identity must never make them appear valid.
	dir := run + "/checkpoints"
	if err := s.check(dir); errors.Is(err, ErrNotFound) {
		return out, nil
	} else if err != nil {
		return nil, err
	}
	f, err := s.root.Open(dir)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	entries, err := f.ReadDir(-1)
	if err != nil {
		return nil, err
	}
	fp, err := s.checkpointRun(jobID, p)
	if err != nil {
		return nil, err
	}
	seen := map[int]bool{}
	for _, entry := range entries {
		match := checkpointName.FindStringSubmatch(entry.Name())
		if match == nil {
			continue
		}
		step, _ := strconv.Atoi(match[1])
		if step < 1 || step > p.Steps || seen[step] {
			return nil, invalid("invalid or ambiguous checkpoint step")
		}
		seen[step] = true
		path := dir + "/" + entry.Name()
		var m struct {
			Fingerprint string            `json:"fingerprint"`
			Step        int               `json:"step"`
			Files       map[string]string `json:"files"`
		}
		if err = s.readJSON(path+"/manifest.json", &m); err != nil {
			return nil, err
		}
		if m.Fingerprint != fp || m.Step != step || len(m.Files) != 2 || !validSHA256(m.Files["adapter.safetensors"]) || !validSHA256(m.Files["optimizer.pt"]) {
			return nil, invalid("invalid checkpoint manifest")
		}
		var size int64
		for _, name := range []string{"adapter.safetensors", "optimizer.pt"} {
			file := path + "/" + name
			if err = s.check(file); err != nil {
				return nil, err
			}
			info, err := s.root.Stat(file)
			if err != nil {
				return nil, err
			}
			if !info.Mode().IsRegular() || info.Size() <= 0 {
				return nil, invalid("incomplete checkpoint pair")
			}
			if name == "adapter.safetensors" {
				size = info.Size()
				if size < 10 || size > MaxLoRABytes {
					return nil, invalid("invalid checkpoint adapter size")
				}
			}
		}
		out = append(out, Checkpoint{Step: step, SHA256: m.Files["adapter.safetensors"], Size: size, dir: path})
	}
	slices.SortFunc(out, func(a, b Checkpoint) int { return a.Step - b.Step })
	if len(out) == 0 {
		return out, nil
	}
	all, err := s.loras()
	if err != nil {
		return nil, err
	}
	for i := range out {
		for _, l := range all {
			if l.JobID == jobID && l.EffectiveStep() == out[i].Step {
				if out[i].LoRA != nil || !l.Config.Equal(p.Config) || l.Dataset != p.Dataset || l.SHA256 != out[i].SHA256 {
					return nil, invalid("ambiguous or mismatched managed checkpoint")
				}
				copy := l
				out[i].LoRA = &copy
			}
		}
	}
	return out, nil
}

// Checkpoints checks bounded metadata only, never all adapter/optimizer hashes.
func (s *Store) Checkpoints(jobID int64, p Params) ([]Checkpoint, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.checkpoints(jobID, p)
}

func (s *Store) PromoteCheckpoint(jobID int64, p Params, step int, nickname string) (LoRA, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ValidateNickname(nickname); err != nil {
		return LoRA{}, err
	}
	if step < 1 || step > p.Steps {
		return LoRA{}, ErrNotFound
	}
	all, err := s.checkpoints(jobID, p)
	if err != nil {
		return LoRA{}, err
	}
	for _, ck := range all {
		if ck.Step == step {
			// Root-confined copy, safetensors validation and expected checksum verification
			// happen together before publishing the catalog record. Sources are read-only.
			return s.importLoRA(jobID, p, step, nickname, s.dir, ck.dir+"/adapter.safetensors", ck.SHA256)
		}
	}
	return LoRA{}, ErrNotFound
}
