package media

import "testing"

func TestClassify(t *testing.T) {
	cases := []struct {
		name  string
		probe string
		want  Info
	}{
		{"png", `{"format":{"format_name":"png_pipe"},"streams":[{"codec_type":"video","width":1024,"height":768}]}`,
			Info{Media: Image, MIME: "image/png", Ext: ".png", Width: 1024, Height: 768}},
		{"jpeg", `{"format":{"format_name":"jpeg_pipe"},"streams":[{"codec_type":"video","width":10,"height":20}]}`,
			Info{Media: Image, MIME: "image/jpeg", Ext: ".jpg", Width: 10, Height: 20}},
		{"webp", `{"format":{"format_name":"webp_pipe"},"streams":[{"codec_type":"video","width":3,"height":4}]}`,
			Info{Media: Image, MIME: "image/webp", Ext: ".webp", Width: 3, Height: 4}},
		{"mp4 video with sound", `{"format":{"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"4.458"},"streams":[{"codec_type":"video","width":608,"height":352},{"codec_type":"audio"}]}`,
			Info{Media: Video, MIME: "video/mp4", Ext: ".mp4", Width: 608, Height: 352, Duration: 4.458}},
		{"m4a audio", `{"format":{"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"2.5"},"streams":[{"codec_type":"audio"}]}`,
			Info{Media: Audio, MIME: "audio/mp4", Ext: ".m4a", Duration: 2.5}},
		{"mp3 with cover art is audio", `{"format":{"format_name":"mp3","duration":"3"},"streams":[{"codec_type":"audio"},{"codec_type":"video","width":500,"height":500,"disposition":{"attached_pic":1}}]}`,
			Info{Media: Audio, MIME: "audio/mpeg", Ext: ".mp3", Duration: 3}},
		{"webm", `{"format":{"format_name":"matroska,webm","duration":"1"},"streams":[{"codec_type":"video","width":2,"height":2}]}`,
			Info{Media: Video, MIME: "video/webm", Ext: ".webm", Width: 2, Height: 2, Duration: 1}},
		{"wav", `{"format":{"format_name":"wav","duration":"1"},"streams":[{"codec_type":"audio"}]}`,
			Info{Media: Audio, MIME: "audio/wav", Ext: ".wav", Duration: 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := Classify([]byte(c.probe))
			if err != nil {
				t.Fatal(err)
			}
			if got != c.want {
				t.Fatalf("got %+v, want %+v", got, c.want)
			}
		})
	}
}

func TestClassifyRejectsUnknownFormats(t *testing.T) {
	for _, probe := range []string{
		`{"format":{"format_name":"tty"},"streams":[{"codec_type":"video","width":1,"height":1}]}`,
		`{"format":{"format_name":"png_pipe"},"streams":[]}`,
		`not json`,
	} {
		if _, err := Classify([]byte(probe)); err == nil {
			t.Fatalf("accepted %s", probe)
		}
	}
}
