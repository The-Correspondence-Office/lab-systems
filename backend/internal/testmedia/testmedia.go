// Package testmedia makes small media files for tests with ffmpeg.
package testmedia

import (
	"os/exec"
	"path/filepath"
	"testing"
)

// Need skips the test when ffmpeg or ffprobe is missing.
func Need(t testing.TB) {
	t.Helper()
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skip("needs " + tool)
		}
	}
}

// Make writes a generated file (lavfi source) into a temporary folder and returns its path.
func Make(t testing.TB, name string, args ...string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	cmd := exec.Command("ffmpeg", append(append([]string{"-v", "error", "-y"}, args...), path)...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg: %v\n%s", err, out)
	}
	return path
}

// PNG makes a solid-color PNG of the given size, for example "64x32".
func PNG(t testing.TB, size string) string {
	return Make(t, "sample.png", "-f", "lavfi", "-i", "color=c=red:s="+size, "-frames:v", "1")
}
