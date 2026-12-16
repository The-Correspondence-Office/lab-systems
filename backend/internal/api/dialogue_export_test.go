package api

import (
	"encoding/binary"
	"math"
	"net/http/httptest"
	"strings"
	"testing"

	"labd/internal/testmedia"
)

func exportDialogue(t *testing.T, clips []dialogueClip, subtitles bool) *httptest.ResponseRecorder {
	t.Helper()
	w := httptest.NewRecorder()
	serveDialogueExport(w, httptest.NewRequest("GET", "/", nil), clips, subtitles)
	return w
}

func TestDialogueExportMix(t *testing.T) {
	testmedia.Need(t)
	long := testmedia.Make(t, "long.wav", "-f", "lavfi", "-i", "aevalsrc=0.25:s=24000:d=0.2")
	short := testmedia.Make(t, "short.wav", "-f", "lavfi", "-i", "aevalsrc=0.25:s=16000:d=0.05")
	w := exportDialogue(t, []dialogueClip{{long, "A", 20}, {short, "B", -150}}, false)
	b := w.Body.Bytes()
	if w.Code != 200 || w.Header().Get("Content-Type") != "audio/wav" || !strings.Contains(w.Header().Get("Content-Disposition"), "dialogue.wav") || len(b) != 44+220*48 || string(b[:4]) != "RIFF" || binary.LittleEndian.Uint32(b[40:]) != 220*48 {
		t.Fatalf("%d %v, %d bytes", w.Code, w.Header(), len(b))
	}
	for ms, want := range map[int]int{10: 0, 40: 8192, 90: 16384, 200: 8192} {
		if got := int(binary.LittleEndian.Uint16(b[44+ms*48:])); got != want {
			t.Errorf("at %d ms got %d, want %d", ms, got, want)
		}
	}
}

func TestDialogueExportSRT(t *testing.T) {
	testmedia.Need(t)
	p := testmedia.Make(t, "speech.mp3", "-f", "lavfi", "-i", "sine=r=24000:d=0.2")
	w := exportDialogue(t, []dialogueClip{{p, "Hi\r\n\nthere", 0}, {p, "Two", -50}, {p, "Three", 20}}, true)
	const want = "1\n00:00:00,000 --> 00:00:00,200\nHi there\n\n2\n00:00:00,150 --> 00:00:00,350\nTwo\n\n3\n00:00:00,370 --> 00:00:00,570\nThree\n\n"
	if w.Code != 200 || !strings.Contains(w.Header().Get("Content-Disposition"), "dialogue.srt") || w.Body.String() != want {
		t.Fatalf("%d %v %q", w.Code, w.Header(), w.Body.String())
	}
}

func TestDialogueExportInvalid(t *testing.T) {
	for _, clips := range [][]dialogueClip{nil, {{Path: "private-missing"}}, {{GapMS: math.MaxInt}}, make([]dialogueClip, 10000)} {
		w := exportDialogue(t, clips, false)
		if w.Code < 400 || w.Header().Get("Content-Disposition") != "" || strings.Contains(w.Body.String(), "private-missing") {
			t.Fatalf("%d %v %q", w.Code, w.Header(), w.Body.String())
		}
	}
}
