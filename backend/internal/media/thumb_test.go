package media

import (
	"bytes"
	"context"
	"errors"
	"image/jpeg"
	"net"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"labd/internal/testmedia"
)

func TestProbeAndThumbnailRealFiles(t *testing.T) {
	testmedia.Need(t)
	ctx := context.Background()
	png := testmedia.Make(t, "a.png", "-f", "lavfi", "-i", "color=c=red:s=1600x800", "-frames:v", "1")
	mp4 := testmedia.Make(t, "a.mp4", "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=1", "-pix_fmt", "yuv420p")
	wav := testmedia.Make(t, "a.wav", "-f", "lavfi", "-i", "sine=d=1")

	for path, want := range map[string]Kind{png: Image, mp4: Video, wav: Audio} {
		info, err := Probe(ctx, path)
		if err != nil || info.Media != want {
			t.Fatalf("%s: %+v %v", path, info, err)
		}
	}

	thumb := filepath.Join(t.TempDir(), "thumbs", "1.jpg")
	var wg sync.WaitGroup
	for range 4 { // concurrent requests build the thumbnail once and all succeed
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := Thumbnail(ctx, png, thumb); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	f, err := os.Open(thumb)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	cfg, err := jpeg.DecodeConfig(f)
	if err != nil || cfg.Width != 512 || cfg.Height != 256 {
		t.Fatalf("thumbnail %dx%d %v", cfg.Width, cfg.Height, err)
	}
	if err := Thumbnail(ctx, mp4, filepath.Join(t.TempDir(), "2.jpg")); err != nil {
		t.Fatal(err)
	}
	leftovers, _ := filepath.Glob(filepath.Join(filepath.Dir(thumb), "*.tmp*"))
	if len(leftovers) > 0 {
		t.Fatalf("temporary files left: %v", leftovers)
	}
}

func TestProbeWithoutFFprobeIsNotAnUnsupportedFile(t *testing.T) {
	testmedia.Need(t)
	png := testmedia.PNG(t, "8x8")
	t.Setenv("PATH", t.TempDir())
	if _, err := Probe(context.Background(), png); err == nil || errors.Is(err, ErrUnsupported) {
		t.Fatalf("missing ffprobe: %v", err)
	}
}

// Recent ffmpeg versions block this on their own too; -protocol_whitelist is a second guard.
func TestProbeDoesNotFollowURLsInPlaylists(t *testing.T) {
	testmedia.Need(t)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	connected := make(chan struct{}, 1)
	go func() {
		if conn, err := listener.Accept(); err == nil {
			conn.Close()
			connected <- struct{}{}
		}
	}()
	playlist := filepath.Join(t.TempDir(), "list.m3u8")
	os.WriteFile(playlist, []byte("#EXTM3U\n#EXTINF:1,\nhttp://"+listener.Addr().String()+"/x.ts\n"), 0o644)
	if _, err := Probe(context.Background(), playlist); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("playlist: %v", err)
	}
	select {
	case <-connected:
		t.Fatal("ffprobe followed a URL from the uploaded file")
	case <-time.After(200 * time.Millisecond):
	}
}

func TestScaledJPEGDoesNotCachePrivateDerivatives(t *testing.T) {
	src := testmedia.PNG(t, "1600x800")
	before, _ := os.ReadDir(filepath.Dir(src))
	data, err := ScaledJPEG(context.Background(), src, 1024)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := jpeg.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width != 1024 || cfg.Height != 512 {
		t.Fatalf("scaled %dx%d: %v", cfg.Width, cfg.Height, err)
	}
	after, _ := os.ReadDir(filepath.Dir(src))
	if len(before) != len(after) {
		t.Fatal("scaling left a persistent derivative")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := ScaledJPEG(ctx, src, 1024); err == nil {
		t.Fatal("cancelled scaling succeeded")
	}
}
