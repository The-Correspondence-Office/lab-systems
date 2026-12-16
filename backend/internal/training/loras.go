package training

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

const MaxLoRABytes int64 = 2 << 30

type LoRA struct {
	ID       string `json:"id"`
	JobID    int64  `json:"job_id"`
	Name     string `json:"name"`
	Nickname string `json:"nickname,omitempty"`
	Step     int    `json:"step,omitempty"`
	Base     string `json:"base"`
	Trigger  string `json:"trigger"`
	Size     int64  `json:"size"`
	SHA256   string `json:"sha256"`
	Created  int64  `json:"created"`
	Config   Config `json:"config"`
	Dataset  string `json:"dataset"` // immutable source snapshot ID
}

type tensor struct {
	DType   string  `json:"dtype"`
	Shape   []int64 `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

// validateSafetensors accepts only a bounded, fully described, non-overlapping
// safetensors payload containing LoRA weights. No pickle or executable metadata.
func validateSafetensors(r io.ReaderAt, size int64) error {
	if size < 10 || size > MaxLoRABytes {
		return invalid("invalid safetensors size")
	}
	var prefix [8]byte
	if _, err := r.ReadAt(prefix[:], 0); err != nil {
		return err
	}
	length := binary.LittleEndian.Uint64(prefix[:])
	if length < 2 || length > 8<<20 || length > uint64(size-8) {
		return invalid("invalid safetensors header length")
	}
	header := make([]byte, int(length))
	if _, err := r.ReadAt(header, 8); err != nil {
		return err
	}
	if header[0] != '{' {
		return invalid("invalid safetensors header")
	}
	if err := rejectNullJSON(header); err != nil {
		return invalid("invalid safetensors JSON: %v", err)
	}
	var fields map[string]json.RawMessage
	if err := decodeStrict(header, &fields); err != nil || fields == nil {
		return invalid("invalid safetensors JSON")
	}
	widths := map[string]int64{"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
	spans := [][2]int64{}
	hasLoRA := false
	dataSize := size - 8 - int64(length)
	for name, raw := range fields {
		if name == "__metadata__" {
			var metadata map[string]string
			if err := decodeStrict(raw, &metadata); err != nil || metadata == nil {
				return invalid("invalid safetensors metadata")
			}
			continue
		}
		var t tensor
		if err := decodeStrict(raw, &t); err != nil {
			return invalid("invalid tensor %s", name)
		}
		width, ok := widths[t.DType]
		if !ok || t.Shape == nil || len(t.Shape) > 16 || len(t.Offsets) != 2 || t.Offsets[0] < 0 || t.Offsets[1] <= t.Offsets[0] || t.Offsets[1] > dataSize {
			return invalid("invalid tensor layout")
		}
		count := int64(1)
		for _, dim := range t.Shape {
			if dim < 1 || dim > MaxLoRABytes/count {
				return invalid("invalid tensor shape")
			}
			count *= dim
		}
		if count > MaxLoRABytes/width || count*width != t.Offsets[1]-t.Offsets[0] {
			return invalid("tensor shape does not match data")
		}
		spans = append(spans, [2]int64{t.Offsets[0], t.Offsets[1]})
		hasLoRA = hasLoRA || strings.Contains(strings.ToLower(name), "lora")
	}
	if !hasLoRA || len(spans) == 0 {
		return invalid("safetensors contains no LoRA weights")
	}
	slices.SortFunc(spans, func(a, b [2]int64) int {
		if a[0] < b[0] {
			return -1
		}
		if a[0] > b[0] {
			return 1
		}
		return 0
	})
	end := int64(0)
	for _, span := range spans {
		if span[0] != end {
			return invalid("overlapping or incomplete tensor data")
		}
		end = span[1]
	}
	if end != dataSize {
		return invalid("unclaimed tensor data")
	}
	return nil
}

// ImportLoRA copies the one final worker output. Only generated IDs enter the
// managed catalog. Completion is idempotent by job + final step, including legacy records.
func (s *Store) ImportLoRA(jobID int64, p Params, workDir, file string) (LoRA, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.importLoRA(jobID, p, p.Steps, "", workDir, file, "")
}

// importLoRA shares the durable copy/validation path with checkpoint promotion.
// The caller holds mu. expectedSHA is checked against the bytes actually copied.
func (s *Store) importLoRA(jobID int64, p Params, step int, nickname, workDir, file, expectedSHA string) (LoRA, error) {
	if jobID <= 0 {
		return LoRA{}, invalid("invalid job id")
	}
	if err := s.validateSnapshot(p); err != nil {
		return LoRA{}, err
	}
	existing, err := s.loras()
	if err != nil {
		return LoRA{}, err
	}
	for _, l := range existing {
		if l.JobID == jobID && l.EffectiveStep() == step {
			if !l.Config.Equal(p.Config) || l.Dataset != p.Dataset {
				return LoRA{}, invalid("job already has a different LoRA")
			}
			if expectedSHA != "" && l.SHA256 != expectedSHA {
				return LoRA{}, invalid("checkpoint differs from managed LoRA")
			}
			if err = s.verifyLoRA(l); err != nil {
				return LoRA{}, err
			}
			if nickname != "" && l.Nickname != nickname {
				l.Nickname = nickname
				if err = s.save("loras/"+l.ID+".json", l); err != nil {
					return LoRA{}, err
				}
			}
			return l, nil
		}
	}
	// Persisted, checksummed output is authoritative for an already imported
	// job; its disposable work directory may no longer exist after a restart.
	if _, err := SafeOutputPath(workDir, file); err != nil {
		return LoRA{}, err
	}
	inRoot, err := os.OpenRoot(workDir)
	if err != nil {
		return LoRA{}, err
	}
	defer inRoot.Close()
	in, err := inRoot.Open(file)
	if err != nil {
		return LoRA{}, err
	}
	defer in.Close()
	info, err := in.Stat()
	if err != nil {
		return LoRA{}, err
	}
	if !info.Mode().IsRegular() || info.Size() < 10 || info.Size() > MaxLoRABytes {
		return LoRA{}, invalid("invalid safetensors file")
	}
	if err = s.check("loras"); err != nil {
		return LoRA{}, err
	}
	id := opaqueID()
	tmp := "loras/.tmp-" + id
	defer s.root.Remove(tmp)
	out, err := s.root.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0600)
	if err != nil {
		return LoRA{}, err
	}
	defer out.Close()
	hash := sha256.New()
	n, err := io.Copy(io.MultiWriter(out, hash), io.LimitReader(in, MaxLoRABytes+1))
	if err != nil {
		return LoRA{}, err
	}
	if n != info.Size() {
		return LoRA{}, invalid("safetensors changed during import")
	}
	if err = validateSafetensors(out, n); err != nil {
		return LoRA{}, err
	}
	if expectedSHA != "" && hex.EncodeToString(hash.Sum(nil)) != expectedSHA {
		return LoRA{}, invalid("checkpoint adapter checksum mismatch")
	}
	if err = out.Sync(); err != nil {
		return LoRA{}, err
	}
	if err = out.Close(); err != nil {
		return LoRA{}, err
	}
	l := LoRA{Step: step, Nickname: nickname, ID: id, JobID: jobID, Name: p.Name, Base: p.Base, Trigger: p.Trigger, Size: n, SHA256: hex.EncodeToString(hash.Sum(nil)), Created: time.Now().UnixMilli(), Config: p.Config, Dataset: p.Dataset}
	dst := "loras/" + id + ".safetensors"
	if err = s.root.Rename(tmp, dst); err != nil {
		return LoRA{}, err
	}
	if err = s.save("loras/"+id+".json", l); err != nil {
		_ = s.root.Remove(dst)
		return LoRA{}, err
	}
	return l, nil
}

// EffectiveStep preserves the identity of final adapters imported before step metadata.
func (l LoRA) EffectiveStep() int {
	if l.Step == 0 {
		return l.Config.Steps
	}
	return l.Step
}

func ValidateNickname(nickname string) error {
	if strings.TrimSpace(nickname) == "" || !validText(nickname, 80, true) {
		return invalid("nickname must be 1–80 characters on one line")
	}
	return nil
}

func (s *Store) getLoRA(id string) (LoRA, error) {
	if !validID(id) {
		return LoRA{}, ErrNotFound
	}
	var l LoRA
	if err := s.readJSON("loras/"+id+".json", &l); err != nil {
		return LoRA{}, err
	}
	hash, err := hex.DecodeString(l.SHA256)
	if err != nil || len(hash) != 32 || l.Step < 0 || l.Step > l.Config.Steps || (l.Nickname != "" && ValidateNickname(l.Nickname) != nil) || l.ID != id || l.JobID <= 0 || !validID(l.Dataset) || l.Created <= 0 || l.Size < 10 || l.Size > MaxLoRABytes || l.Name != l.Config.Name || l.Base != l.Config.Base || l.Trigger != l.Config.Trigger {
		return LoRA{}, invalid("invalid LoRA record")
	}
	if err = s.check("loras/" + id + ".safetensors"); err != nil {
		return LoRA{}, err
	}
	info, err := s.root.Stat("loras/" + id + ".safetensors")
	if err != nil {
		return LoRA{}, err
	}
	if !info.Mode().IsRegular() || info.Size() != l.Size {
		return LoRA{}, invalid("LoRA size changed")
	}
	return l, nil
}
func (s *Store) GetLoRA(id string) (LoRA, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.getLoRA(id)
}
func (s *Store) loras() ([]LoRA, error) {
	if err := s.check("loras"); err != nil {
		return nil, err
	}
	dir, err := s.root.Open("loras")
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	entries, err := dir.ReadDir(-1)
	if err != nil {
		return nil, err
	}
	out := []LoRA{}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), ".") || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		id := strings.TrimSuffix(entry.Name(), ".json")
		l, err := s.getLoRA(id)
		if err != nil {
			return nil, err
		}
		out = append(out, l)
	}
	slices.SortFunc(out, func(a, b LoRA) int {
		if a.Created > b.Created {
			return -1
		}
		if a.Created < b.Created {
			return 1
		}
		return strings.Compare(a.ID, b.ID)
	})
	return out, nil
}
func (s *Store) LoRAs() ([]LoRA, error) { s.mu.Lock(); defer s.mu.Unlock(); return s.loras() }
func (s *Store) verifyLoRA(l LoRA) error {
	f, err := s.root.Open("loras/" + l.ID + ".safetensors")
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, MaxLoRABytes+1))
	if err != nil {
		return err
	}
	if n != l.Size || hex.EncodeToString(h.Sum(nil)) != l.SHA256 {
		return invalid("LoRA checksum mismatch")
	}
	return nil
}
func (s *Store) LoRAPath(id string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	l, err := s.getLoRA(id)
	if err != nil {
		return "", err
	}
	if err = s.verifyLoRA(l); err != nil {
		return "", err
	}
	return filepath.Join(s.dir, "loras", id+".safetensors"), nil
}

// NicknameUpdate is the strict metadata-only mutation body. Do not permit config,
// paths, aliases, duplicate fields or nulls to enter this operation.
type NicknameUpdate struct {
	Nickname string `json:"nickname"`
}

func (v *NicknameUpdate) UnmarshalJSON(raw []byte) error {
	if err := rejectNullJSON(raw); err != nil {
		return err
	}
	var fields map[string]json.RawMessage
	if err := decodeStrict(raw, &fields); err != nil {
		return err
	}
	if _, ok := fields["nickname"]; !ok || len(fields) != 1 {
		return invalid("body must contain only nickname")
	}
	type wire NicknameUpdate
	if err := decodeStrict(raw, (*wire)(v)); err != nil {
		return err
	}
	return ValidateNickname(v.Nickname)
}
