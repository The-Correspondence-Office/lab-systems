// Package media detects media types and makes thumbnails with ffmpeg.
package media

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
)

type Kind string

const (
	Image Kind = "image"
	Video Kind = "video"
	Audio Kind = "audio"
	Mesh  Kind = "mesh"
	Scene Kind = "scene"
)

func (k Kind) HasThumbnail() bool { return k == Image || k == Video || k == Scene }

// Info describes one media file.
type Info struct {
	Media    Kind
	MIME     string
	Ext      string
	Width    int
	Height   int
	Duration float64
}

type format struct {
	image, video, audio struct{ mime, ext string }
}

// Known container formats by ffprobe format_name. An empty MIME type means the
// format cannot hold that kind of media. ffprobe reports QuickTime as the mp4 family
// and MKV as webm; browsers play both under these MIME types well enough.
var formats = map[string]format{
	"png_pipe":                {image: mime("image/png", ".png")},
	"jpeg_pipe":               {image: mime("image/jpeg", ".jpg")},
	"webp_pipe":               {image: mime("image/webp", ".webp")},
	"mov,mp4,m4a,3gp,3g2,mj2": {video: mime("video/mp4", ".mp4"), audio: mime("audio/mp4", ".m4a")},
	"matroska,webm":           {video: mime("video/webm", ".webm"), audio: mime("audio/webm", ".webm")},
	"mp3":                     {audio: mime("audio/mpeg", ".mp3")},
	"wav":                     {audio: mime("audio/wav", ".wav")},
	"ogg":                     {audio: mime("audio/ogg", ".ogg")},
	"flac":                    {audio: mime("audio/flac", ".flac")},
}

func mime(m, ext string) struct{ mime, ext string } { return struct{ mime, ext string }{m, ext} }

type probeOutput struct {
	Format struct {
		Name     string `json:"format_name"`
		Duration string `json:"duration"`
	} `json:"format"`
	Streams []struct {
		Type        string `json:"codec_type"`
		Width       int    `json:"width"`
		Height      int    `json:"height"`
		Disposition struct {
			AttachedPic int `json:"attached_pic"`
		} `json:"disposition"`
	} `json:"streams"`
}

var ErrUnsupported = errors.New("unsupported media type")

// Classify turns ffprobe JSON (-show_format -show_streams) into Info.
func Classify(probe []byte) (Info, error) {
	var out probeOutput
	if err := json.Unmarshal(probe, &out); err != nil {
		return Info{}, fmt.Errorf("%w: %v", ErrUnsupported, err)
	}
	known, ok := formats[out.Format.Name]
	if !ok {
		return Info{}, fmt.Errorf("%w: %s", ErrUnsupported, out.Format.Name)
	}
	var info Info
	hasAudio := false
	for _, s := range out.Streams {
		switch {
		case s.Type == "audio":
			hasAudio = true
		case s.Type == "video" && s.Disposition.AttachedPic == 0 && info.Width == 0:
			info.Width, info.Height = s.Width, s.Height
		}
	}
	duration, _ := strconv.ParseFloat(out.Format.Duration, 64)
	switch {
	case known.image.mime != "" && info.Width > 0:
		info.Media, info.MIME, info.Ext = Image, known.image.mime, known.image.ext
	case known.video.mime != "" && info.Width > 0:
		info.Media, info.MIME, info.Ext, info.Duration = Video, known.video.mime, known.video.ext, duration
	case known.audio.mime != "" && hasAudio:
		info = Info{Media: Audio, MIME: known.audio.mime, Ext: known.audio.ext, Duration: duration}
	default:
		return Info{}, fmt.Errorf("%w: no usable stream in %s", ErrUnsupported, out.Format.Name)
	}
	return info, nil
}

// Probe recognizes binary glTF directly and uses ffprobe for other media.
func Probe(ctx context.Context, path string) (Info, error) {
	if mesh, err := probeGLB(path); err != nil {
		return Info{}, err
	} else if mesh {
		return Info{Media: Mesh, MIME: "model/gltf-binary", Ext: ".glb"}, nil
	}
	// Uploads are untrusted: never let a playlist or concat file make ffprobe open URLs.
	out, err := exec.CommandContext(ctx, "ffprobe", "-v", "error", "-protocol_whitelist", "file",
		"-print_format", "json", "-show_format", "-show_streams", "--", path).Output()
	var exit *exec.ExitError
	if errors.As(err, &exit) && ctx.Err() == nil {
		return Info{}, fmt.Errorf("%w: ffprobe: %s", ErrUnsupported, exit.Stderr)
	} else if err != nil {
		return Info{}, fmt.Errorf("ffprobe: %w", err) // missing tool or cancelled: not the file's fault
	}
	return Classify(out)
}
