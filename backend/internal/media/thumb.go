package media

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
)

// ThumbEdge is the longest edge of a thumbnail in pixels.
const ThumbEdge = 512

var (
	thumbLocksMu sync.Mutex
	thumbLocks   = map[string]*sync.Mutex{}
)

func lockFor(path string) *sync.Mutex {
	thumbLocksMu.Lock()
	defer thumbLocksMu.Unlock()
	if thumbLocks[path] == nil {
		thumbLocks[path] = &sync.Mutex{}
	}
	return thumbLocks[path]
}

// Thumbnail writes a ThumbEdge JPEG of the first frame of an image or video to dst, once.
func Thumbnail(ctx context.Context, src, dst string) error { return Scaled(ctx, src, dst, ThumbEdge) }

// Scaled writes a JPEG of the first frame, at most edge pixels on its longest side, to dst, once.
// Media files never change (ids are not reused), so an existing dst is final.
func Scaled(ctx context.Context, src, dst string, edge int) error {
	if _, err := os.Stat(dst); err == nil {
		return nil
	}
	lock := lockFor(dst)
	lock.Lock()
	defer lock.Unlock()
	if _, err := os.Stat(dst); err == nil {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	tmp := dst + ".tmp.jpg"
	defer os.Remove(tmp)
	cmd := scaledCommand(ctx, src, edge, "-update", "1", tmp)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("thumbnail: %v: %s", err, out)
	}
	return os.Rename(tmp, dst)
}

// ScaledJPEG returns a resized first frame without persisting private derivatives.
func ScaledJPEG(ctx context.Context, src string, edge int) ([]byte, error) {
	data, err := scaledCommand(ctx, src, edge, "-protocol_whitelist", "pipe", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1").Output()
	if err != nil {
		return nil, fmt.Errorf("scale JPEG: %w", err)
	}
	return data, nil
}

func scaledCommand(ctx context.Context, src string, edge int, output ...string) *exec.Cmd {
	scale := fmt.Sprintf("scale=w='min(%d,iw)':h='min(%d,ih)':force_original_aspect_ratio=decrease", edge, edge)
	args := []string{"-v", "error", "-y", "-protocol_whitelist", "file", "-i", src,
		"-frames:v", "1", "-vf", scale, "-q:v", "4"}
	return exec.CommandContext(ctx, "ffmpeg", append(args, output...)...)
}
