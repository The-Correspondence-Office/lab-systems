// Package podman runs workers as rootless podman containers through the podman CLI.
// It implements scheduler.Containers for the workers that have an image.
package podman

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"sync"

	"labd/internal/config"
)

// The port and work folder inside every worker container.
const (
	innerPort = 8000
	innerWork = "/lab/work"
)

// ExitError is a podman command that exited with a non-zero code.
type ExitError struct {
	Code   int
	Stderr string
}

func (e *ExitError) Error() string { return fmt.Sprintf("podman exited %d: %s", e.Code, e.Stderr) }

// Runner runs one podman command and returns its stdout.
type Runner func(ctx context.Context, args ...string) ([]byte, error)

// CLI runs the real podman binary.
func CLI(ctx context.Context, args ...string) ([]byte, error) {
	var stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, "podman", args...)
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		return out, &ExitError{Code: exit.ExitCode(), Stderr: strings.TrimSpace(stderr.String())}
	}
	return out, err
}

func missing(err error) bool {
	var e *ExitError
	return errors.As(err, &e) && strings.Contains(strings.ToLower(e.Stderr), "no such container")
}

type Podman struct {
	cdi     string
	work    string // host folder mounted at /lab/work
	workers map[string]config.Worker
	run     Runner

	mu        sync.Mutex
	manifests map[string][]byte // image id -> manifest
}

func New(cfg config.Config, workDir string, run Runner) *Podman {
	p := &Podman{cdi: cfg.CDISpecDir, work: workDir, workers: map[string]config.Worker{}, run: run, manifests: map[string][]byte{}}
	for _, w := range cfg.Workers {
		if w.Podman() {
			p.workers[w.Name] = w
		}
	}
	return p
}

func containerName(name string) string { return "lab-worker-" + name }

func (p *Podman) worker(name string) (config.Worker, error) {
	w, ok := p.workers[name]
	if !ok {
		return w, fmt.Errorf("no podman worker named %q", name)
	}
	return w, nil
}

func (p *Podman) inspect(ctx context.Context, format, name string) (string, error) {
	out, err := p.run(ctx, "container", "inspect", "--format", format, containerName(name))
	return strings.TrimSpace(string(out)), err
}

func (p *Podman) imageID(ctx context.Context, image string) (string, error) {
	out, err := p.run(ctx, "image", "inspect", "--format", "{{.Id}}", image)
	if err != nil {
		return "", fmt.Errorf("image %s: %w (build it first)", image, err)
	}
	return normalizeID(string(out)), nil
}

func normalizeID(id string) string { return strings.TrimPrefix(strings.TrimSpace(id), "sha256:") }

// global returns the podman flags that come before the subcommand. podman resolves
// CDI devices on create and again on start, so both need the spec folder.
func (p *Podman) global(w config.Worker, args ...string) []string {
	if p.cdi != "" && w.GPU {
		return append([]string{"--cdi-spec-dir", p.cdi}, args...)
	}
	return args
}

func (p *Podman) Running(ctx context.Context, name string) (bool, error) {
	if _, err := p.worker(name); err != nil {
		return false, err
	}
	state, err := p.inspect(ctx, "{{.State.Running}}", name)
	if missing(err) {
		return false, nil
	}
	return state == "true", err
}

// Start creates the container if it is missing or its image changed, then starts it.
func (p *Podman) Start(ctx context.Context, name string) error {
	w, err := p.worker(name)
	if err != nil {
		return err
	}
	want, err := p.imageID(ctx, w.Image)
	if err != nil {
		return err
	}
	have, err := p.inspect(ctx, "{{.Image}}", name)
	switch {
	case missing(err):
		err = p.create(ctx, w, want)
	case err != nil:
		return err
	case normalizeID(have) != want:
		if err = p.Remove(ctx, name); err == nil {
			err = p.create(ctx, w, want)
		}
	}
	if err != nil {
		return err
	}
	_, err = p.run(ctx, p.global(w, "start", containerName(name))...)
	return err
}

// create makes the container from an image id, so a rebuild between two calls cannot mix versions.
func (p *Podman) create(ctx context.Context, w config.Worker, imageID string) error {
	args := p.global(w, "create", "--name", containerName(w.Name), "--label", "lab.worker="+w.Name,
		"-p", fmt.Sprintf("127.0.0.1:%d:%d", w.Port, innerPort),
		"-v", p.work+":"+innerWork,
		"-e", "LAB_PORT="+strconv.Itoa(innerPort), "-e", "LAB_HOST=0.0.0.0", "-e", "LAB_WORK="+innerWork,
		"--security-opt", "label=disable",
		"--init") // an init process forwards SIGTERM; a bare PID 1 ignores it and stops only on the kill timeout
	if w.GPU {
		args = append(args, "--device", "nvidia.com/gpu=all")
	}
	for _, m := range w.Mounts {
		args = append(args, "-v", m)
	}
	for _, e := range w.Env {
		args = append(args, "-e", e)
	}
	_, err := p.run(ctx, append(args, imageID, "serve")...)
	return err
}

func (p *Podman) Stop(ctx context.Context, name string) error {
	if _, err := p.worker(name); err != nil {
		return err
	}
	_, err := p.run(ctx, "stop", "--time", "10", containerName(name))
	if missing(err) {
		return nil
	}
	return err
}

// Remove deletes the container; the next Start creates it again from the current image.
func (p *Podman) Remove(ctx context.Context, name string) error {
	if _, err := p.worker(name); err != nil {
		return err
	}
	_, err := p.run(ctx, "rm", "--force", "--ignore", containerName(name))
	return err
}

// Manifest runs the image's manifest command once per image id (no network, no GPU).
func (p *Podman) Manifest(ctx context.Context, name string) ([]byte, error) {
	w, err := p.worker(name)
	if err != nil {
		return nil, err
	}
	id, err := p.imageID(ctx, w.Image)
	if err != nil {
		return nil, err
	}
	p.mu.Lock()
	cached, ok := p.manifests[id]
	p.mu.Unlock()
	if ok {
		return cached, nil
	}
	out, err := p.run(ctx, "run", "--rm", "--network", "none", id, "manifest")
	if err != nil {
		return nil, fmt.Errorf("manifest of %s: %w", name, err)
	}
	p.mu.Lock()
	p.manifests[id] = out
	p.mu.Unlock()
	return out, nil
}

// URL is the base URL of the worker's HTTP API on the host.
func (p *Podman) URL(name string) string {
	return "http://127.0.0.1:" + strconv.Itoa(p.workers[name].Port)
}
