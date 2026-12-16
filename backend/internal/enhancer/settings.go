package enhancer

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"sync"
)

// Settings is the user's choice of remote LLM. The API key never leaves labd.
type Settings struct {
	BaseURL string `json:"base_url"`
	Model   string `json:"model"`
	APIKey  string `json:"api_key,omitempty"`
}

// PublicSettings is what the browser may see.
type PublicSettings struct {
	BaseURL       string `json:"base_url"`
	Model         string `json:"model"`
	LocalCaptions bool   `json:"local_captions,omitempty"`
	HasAPIKey     bool   `json:"has_api_key"`
}

// ForURL returns settings for another base URL; the API key stays only for the same origin.
func (s Settings) ForURL(raw string) Settings {
	out := Settings{BaseURL: raw, Model: s.Model}
	if SameOrigin(s.BaseURL, raw) {
		out.APIKey = s.APIKey
	}
	return out
}

var modelID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:/+@-]{0,255}$`)

func ValidModel(id string) bool { return modelID.MatchString(id) }

// ValidAPIKey accepts one line of printable ASCII (it goes into an HTTP header).
func ValidAPIKey(key string) bool {
	for _, r := range key {
		if r < 0x21 || r > 0x7e {
			return false
		}
	}
	return len(key) <= 4096
}

func (s Settings) Public() PublicSettings {
	return PublicSettings{BaseURL: s.BaseURL, Model: s.Model, HasAPIKey: s.APIKey != ""}
}

// Store keeps the settings in a JSON file that only the owner can read.
type Store struct {
	path string
	mu   sync.Mutex
}

func NewStore(path string) *Store { return &Store{path: path} }

func (s *Store) Load() (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out Settings
	data, err := os.ReadFile(s.path)
	if errors.Is(err, os.ErrNotExist) {
		return out, nil
	} else if err != nil {
		return out, err
	}
	return out, json.Unmarshal(data, &out)
}

func (s *Store) Save(settings Settings) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	data, err := json.MarshalIndent(settings, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(s.path), ".settings-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), s.path)
}
