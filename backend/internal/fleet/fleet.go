// Package fleet runs each configured worker either as a podman container or as a local process.
package fleet

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"

	"labd/internal/config"
	"labd/internal/kinds"
	"labd/internal/podman"
	"labd/internal/procs"
)

// backend is what podman.Podman and procs.Procs have in common.
type backend interface {
	Start(ctx context.Context, name string) error
	Stop(ctx context.Context, name string) error
	Running(ctx context.Context, name string) (bool, error)
	Manifest(ctx context.Context, name string) ([]byte, error)
	URL(name string) string
}

type Fleet struct {
	names  []string
	routes map[string]backend
	local  *procs.Procs
	Podman *podman.Podman

	mu    sync.Mutex
	known map[string]string // worker -> manifest last given to the registry
}

// New builds the fleet. Process commands and their paths are relative to dir (the config folder).
func New(cfg config.Config, workDir, dir string, run podman.Runner) *Fleet {
	f := &Fleet{routes: map[string]backend{}, Podman: podman.New(cfg, workDir, run), known: map[string]string{}}
	specs := map[string]procs.Spec{}
	for _, w := range cfg.Workers {
		f.names = append(f.names, w.Name)
		if w.Podman() {
			f.routes[w.Name] = f.Podman
			continue
		}
		specs[w.Name] = procs.Spec{Command: w.Command, Env: w.Env, Port: w.Port, Dir: dir}
	}
	f.local = procs.New(workDir, specs)
	for name := range specs {
		f.routes[name] = f.local
	}
	return f
}

// StopProcesses stops the process workers (containers stay; the next labd adopts them).
func (f *Fleet) StopProcesses(ctx context.Context) { f.local.StopAll(ctx) }

func (f *Fleet) Names() []string { return f.names }

func (f *Fleet) route(name string) (backend, error) {
	b, ok := f.routes[name]
	if !ok {
		return nil, fmt.Errorf("no worker named %q", name)
	}
	return b, nil
}

func (f *Fleet) Start(ctx context.Context, name string) error {
	b, err := f.route(name)
	if err != nil {
		return err
	}
	return b.Start(ctx, name)
}

func (f *Fleet) Stop(ctx context.Context, name string) error {
	b, err := f.route(name)
	if err != nil {
		return err
	}
	return b.Stop(ctx, name)
}

func (f *Fleet) Running(ctx context.Context, name string) (bool, error) {
	b, err := f.route(name)
	if err != nil {
		return false, err
	}
	return b.Running(ctx, name)
}

func (f *Fleet) Manifest(ctx context.Context, name string) ([]byte, error) {
	b, err := f.route(name)
	if err != nil {
		return nil, err
	}
	return b.Manifest(ctx, name)
}

func (f *Fleet) URL(name string) string {
	if b, ok := f.routes[name]; ok {
		return b.URL(name)
	}
	return ""
}

// AbsDir returns the folder of a config file, for relative process commands.
func AbsDir(configPath string) string {
	abs, err := filepath.Abs(filepath.Dir(configPath))
	if err != nil {
		return filepath.Dir(configPath)
	}
	return abs
}

// SyncKinds reads every worker's manifest and updates the registry where it changed.
// For podman workers this is cheap while the image stays the same (one image inspect).
// It returns one error per worker whose manifest could not be read or used.
func (f *Fleet) SyncKinds(ctx context.Context, reg *kinds.Registry) []error {
	var errs []error
	for _, name := range f.names {
		m, err := f.Manifest(ctx, name)
		f.mu.Lock()
		same := string(m) == f.known[name]
		f.mu.Unlock()
		if err == nil && !same {
			err = reg.Replace(name, m)
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("worker %s: %w", name, err))
			continue
		}
		f.mu.Lock()
		f.known[name] = string(m)
		f.mu.Unlock()
	}
	return errs
}
