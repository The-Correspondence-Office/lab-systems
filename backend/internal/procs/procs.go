// Package procs runs workers as local processes (development and tests).
// It implements scheduler.Containers; production uses podman containers.
package procs

import (
	"context"
	"fmt"
	"log"
	"os"
	"os/exec"
	"strconv"
	"sync"
	"syscall"
	"time"
)

// Spec says how to run one worker: Command plus "serve" or "manifest".
type Spec struct {
	Command []string
	Env     []string
	Port    int
	Dir     string // working folder; relative command paths start here
}

type proc struct {
	cmd  *exec.Cmd
	done chan struct{}
}

type Procs struct {
	work  string
	specs map[string]Spec
	mu    sync.Mutex
	procs map[string]*proc
}

func New(workRoot string, specs map[string]Spec) *Procs {
	return &Procs{work: workRoot, specs: specs, procs: map[string]*proc{}}
}

func (p *Procs) spec(name string) (Spec, error) {
	spec, ok := p.specs[name]
	if !ok || len(spec.Command) == 0 {
		return spec, fmt.Errorf("no worker named %q", name)
	}
	return spec, nil
}

func (p *Procs) command(ctx context.Context, spec Spec, arg string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, spec.Command[0], append(spec.Command[1:], arg)...)
	cmd.Dir = spec.Dir
	cmd.Env = append(append(os.Environ(), spec.Env...),
		"LAB_PORT="+strconv.Itoa(spec.Port), "LAB_WORK="+p.work, "LAB_HOST=127.0.0.1")
	return cmd
}

// URL is the base URL of the worker's HTTP API.
func (p *Procs) URL(name string) string {
	return "http://127.0.0.1:" + strconv.Itoa(p.specs[name].Port)
}

// Manifest runs the worker's manifest command.
func (p *Procs) Manifest(ctx context.Context, name string) ([]byte, error) {
	spec, err := p.spec(name)
	if err != nil {
		return nil, err
	}
	out, err := p.command(ctx, spec, "manifest").Output()
	if err != nil {
		return nil, fmt.Errorf("manifest of %s: %w", name, err)
	}
	return out, nil
}

func (p *Procs) Start(_ context.Context, name string) error {
	spec, err := p.spec(name)
	if err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if running(p.procs[name]) {
		return nil
	}
	// Not tied to the request context: the worker outlives the call that starts it.
	cmd := p.command(context.Background(), spec, "serve")
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start %s: %w", name, err)
	}
	pr := &proc{cmd: cmd, done: make(chan struct{})}
	go func() {
		err := cmd.Wait()
		log.Printf("worker %s exited: %v", name, err)
		close(pr.done)
	}()
	p.procs[name] = pr
	return nil
}

func running(pr *proc) bool {
	if pr == nil {
		return false
	}
	select {
	case <-pr.done:
		return false
	default:
		return true
	}
}

func (p *Procs) Running(_ context.Context, name string) (bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return running(p.procs[name]), nil
}

// StopAll stops every process. Unlike containers, a process cannot be adopted by the next
// labd, so labd stops them when it exits.
func (p *Procs) StopAll(ctx context.Context) {
	p.mu.Lock()
	names := make([]string, 0, len(p.procs))
	for name := range p.procs {
		names = append(names, name)
	}
	p.mu.Unlock()
	for _, name := range names {
		p.Stop(ctx, name)
	}
}

// Stop sends SIGTERM and kills the process if it is still there after 10 seconds.
func (p *Procs) Stop(ctx context.Context, name string) error {
	p.mu.Lock()
	pr := p.procs[name]
	delete(p.procs, name)
	p.mu.Unlock()
	if !running(pr) {
		return nil
	}
	pr.cmd.Process.Signal(syscall.SIGTERM)
	select {
	case <-pr.done:
	case <-time.After(10 * time.Second):
		pr.cmd.Process.Kill()
		<-pr.done
	case <-ctx.Done():
		pr.cmd.Process.Kill()
		return ctx.Err()
	}
	return nil
}
