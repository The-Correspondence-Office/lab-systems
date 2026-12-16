// Package config reads deploy/workers.toml: which workers exist and how to run them.
package config

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/BurntSushi/toml"
)

// Worker is one worker. It runs as a podman container (Image) or as a local process (Command).
type Worker struct {
	Name    string   `toml:"name"`
	Image   string   `toml:"image"`
	Command []string `toml:"command"`
	Port    int      `toml:"port"`
	GPU     bool     `toml:"gpu"`
	Mounts  []string `toml:"mounts"` // host:container[:options], host paths absolute
	Env     []string `toml:"env"`
}

func (w Worker) Podman() bool { return w.Image != "" }

type Config struct {
	RequiredFiles map[string]string `toml:"required_files"` // kind -> host model file checked before the first job
	CDISpecDir    string            `toml:"cdi_spec_dir"`   // optional: podman --cdi-spec-dir for GPU workers
	Workers       []Worker          `toml:"worker"`
}

var namePattern = regexp.MustCompile(`^[a-z][a-z0-9-]{0,30}$`)

func Load(path string) (Config, error) {
	var cfg Config
	meta, err := toml.DecodeFile(path, &cfg)
	if err != nil {
		return cfg, fmt.Errorf("%s: %w", path, err)
	}
	if extra := meta.Undecoded(); len(extra) > 0 {
		return cfg, fmt.Errorf("%s: unknown keys %v", path, extra)
	}
	names, ports := map[string]bool{}, map[int]bool{}
	for _, w := range cfg.Workers {
		problem := ""
		switch {
		case !namePattern.MatchString(w.Name):
			problem = "name must be lowercase letters, digits and dashes"
		case names[w.Name]:
			problem = "duplicate name"
		case w.Port < 1 || w.Port > 65535:
			problem = "port must be 1 to 65535"
		case ports[w.Port]:
			problem = fmt.Sprintf("port %d is used twice", w.Port)
		case (w.Image == "") == (len(w.Command) == 0):
			problem = "needs either image (podman) or command (process)"
		}
		for _, m := range w.Mounts {
			if host, _, ok := strings.Cut(m, ":"); !ok || !filepath.IsAbs(host) {
				problem = fmt.Sprintf("mount %q needs an absolute host path and a container path", m)
			}
		}
		if problem != "" {
			return cfg, fmt.Errorf("%s: worker %q: %s", path, w.Name, problem)
		}
		names[w.Name], ports[w.Port] = true, true
	}
	return cfg, nil
}
