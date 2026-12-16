// Command labd is the lab backend: queue, storage and worker control.
//
//	labd [flags]                     run the service
//	labd worker recreate <name>      delete a worker container; the next job creates it from the current image
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"labd/internal/api"
	"labd/internal/config"
	"labd/internal/enhancer"
	"labd/internal/events"
	"labd/internal/fleet"
	"labd/internal/kinds"
	"labd/internal/library"
	"labd/internal/podman"
	"labd/internal/scheduler"
	"labd/internal/store"
	"labd/internal/web"
	"labd/internal/workers"
)

func main() {
	data := flag.String("data", envOr("LABD_DATA", ""), "data folder")
	listen := flag.String("listen", envOr("LABD_LISTEN", "127.0.0.1:7861"), "listen address")
	hosts := flag.String("hosts", envOr("LABD_HOSTS", ""), "comma-separated DNS names the lab is reached by")
	workersFile := flag.String("workers", envOr("LABD_WORKERS", ""), "worker config (TOML); empty: no workers")
	idle := flag.Duration("idle-stop", 30*time.Minute, "stop the active worker after this long without jobs")
	enhancerHosts := flag.String("enhancer-hosts", envOr("LABD_ENHANCER_HOSTS", ""), "comma-separated hosts the prompt enhancer may call")
	devPorts := flag.String("enhancer-dev-ports", envOr("LABD_ENHANCER_DEV_PORTS", ""), "development only: loopback ports the enhancer may call")
	localPort := flag.String("local-caption-port", envOr("LABD_LOCAL_CAPTION_PORT", ""), "loopback port of a CPU-only Qwen VL llama-server (empty disables local captions)")
	flag.Parse()
	if *data == "" {
		log.Fatal("set LABD_DATA or pass -data with the Lab data directory")
	}

	cfg := config.Config{}
	if *workersFile != "" {
		var err error
		if cfg, err = config.Load(*workersFile); err != nil {
			log.Fatal(err)
		}
	}
	if args := flag.Args(); len(args) > 0 {
		if err := command(args, cfg, *data); err != nil {
			log.Fatal(err)
		}
		return
	}
	guard := &enhancer.Guard{Hosts: splitList(*enhancerHosts)}
	for _, p := range splitList(*devPorts) {
		port, err := strconv.Atoi(p)
		if err != nil {
			log.Fatalf("-enhancer-dev-ports: %v", err)
		}
		guard.LoopbackPorts = append(guard.LoopbackPorts, port)
	}
	var local *enhancer.LocalCaptions
	if *localPort != "" {
		port, err := strconv.Atoi(*localPort)
		if err != nil || port < 1 || port > 65535 {
			log.Fatal("-local-caption-port must be 1 to 65535")
		}
		local = enhancer.NewLocalCaptions(port)
	}
	if err := serve(cfg, *workersFile, *data, *listen, splitList(*hosts), *idle, guard, local); err != nil {
		log.Fatal(err)
	}
}

func command(args []string, cfg config.Config, data string) error {
	if args[0] == "user" {
		st, err := store.Open(filepath.Join(data, "lab.sqlite3"))
		if err != nil {
			return err
		}
		defer st.Close()
		return userCommand(st, args[1:], os.Stdout)
	}
	if len(args) != 3 || args[0] != "worker" || args[1] != "recreate" {
		return errors.New("usage: labd [-workers file] worker recreate <name>\n       " + userUsage)
	}
	ctx, name := context.Background(), args[2]
	p := fleet.New(cfg, filepath.Join(data, "work"), "", podman.CLI).Podman
	if up, err := p.Running(ctx, name); err != nil {
		return fmt.Errorf("%w (pass the same -workers file as the service)", err)
	} else if up {
		return fmt.Errorf("%s is running a job or waiting for one; it stops after the idle time, or stop it with: podman stop lab-worker-%s", name, name)
	}
	if err := p.Remove(ctx, name); err != nil {
		return err
	}
	fmt.Printf("removed the container of %s; the next job creates it from the current image\n", name)
	return nil
}

func serve(cfg config.Config, workersFile, data, listen string, hosts []string, idle time.Duration, guard *enhancer.Guard, local *enhancer.LocalCaptions) error {
	lib, err := library.Open(data)
	if err != nil {
		return fmt.Errorf("open data folder: %w", err)
	}
	defer lib.Close()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	f := fleet.New(cfg, filepath.Join(lib.Dir, "work"), fleet.AbsDir(workersFile), podman.CLI)
	clients := map[string]scheduler.Worker{}
	for _, name := range f.Names() {
		clients[name] = workers.New(f.URL(name)) // every worker, so Recover also stops leftovers of broken ones
	}
	reg, _ := kinds.Load(nil)
	syncKinds := func() {
		for _, err := range f.SyncKinds(ctx, reg) {
			log.Printf("%v (its kinds are not available)", err)
		}
	}
	syncKinds()
	go func() { // a rebuilt or newly built image brings its new kinds without a restart
		for {
			select {
			case <-ctx.Done():
				return
			case <-time.After(time.Minute):
				syncKinds()
			}
		}
	}()
	hub := events.NewHub()
	sched := scheduler.New(lib, reg, clients, f, scheduler.Config{IdleStop: idle, RequiredFiles: cfg.RequiredFiles})
	sched.OnChange = hub.Publish
	schedCtx, stopSched := context.WithCancel(context.Background())
	schedDone := make(chan struct{})
	go func() { sched.Run(schedCtx); close(schedDone) }()

	// No write timeout: media downloads and the event stream can run long.
	srv := &http.Server{Addr: listen, ReadHeaderTimeout: 10 * time.Second,
		Handler: api.New(api.Options{Events: hub, Lib: lib, Kinds: reg, Queue: sched, Hosts: hosts,
			LocalCaptions: local,
			Enhancer:      enhancer.NewClient(guard), Settings: enhancer.NewStore(filepath.Join(lib.Dir, "settings.json")),
			Web: web.Handler()})}
	srv.RegisterOnShutdown(hub.Close) // open event streams would hold Shutdown until its timeout
	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.ListenAndServe() }()
	log.Printf("labd listening on http://%s, data in %s, %d workers, %d job kinds", listen, lib.Dir, len(clients), len(reg.All()))
	select {
	case err = <-serveErr: // for example the port is in use
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		if err = srv.Shutdown(shutdown); errors.Is(err, context.DeadlineExceeded) { // waits for open requests
			log.Printf("shutdown: requests still open after 10 s; closing them")
			err = srv.Close()
		}
		cancel()
	}
	// Then the scheduler; a running container keeps its job and the next labd adopts it.
	stopSched()
	<-schedDone
	f.StopProcesses(context.Background())
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

func splitList(raw string) []string {
	var out []string
	for _, part := range strings.Split(raw, ",") {
		if part = strings.TrimSpace(part); part != "" {
			out = append(out, part)
		}
	}
	return out
}

func envOr(name, fallback string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return fallback
}
