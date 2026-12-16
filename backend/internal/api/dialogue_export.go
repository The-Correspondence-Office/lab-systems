package api

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"net/http"
	"os/exec"
	"strings"
	"time"
)

type dialogueClip struct {
	Path, Text string
	GapMS      int // Relative to the previous line's end, not the end of the mix.
}

const dialogueRate = 24000

func serveDialogueExport(w http.ResponseWriter, r *http.Request, clips []dialogueClip, subtitles bool) {
	const maxSamples = 10 * 60 * dialogueRate
	if len(clips) == 0 || len(clips) > 128 {
		writeError(w, 400, "expected 1 to 128 dialogue lines")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), time.Minute)
	defer cancel()
	var mix []int32
	var srt strings.Builder
	end, total := 0, 0
	for i, c := range clips {
		if c.GapMS < -600000 || c.GapMS > 600000 || len(c.Text) > 16384 {
			writeError(w, 400, "invalid dialogue line")
			return
		}
		start := max(0, end+c.GapMS*(dialogueRate/1000))
		// Decode one take at a time. Read one extra second to detect oversized takes.
		cmd := exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file", "-format_whitelist", "wav,mp3", "-threads", "1", "-i", c.Path, "-map", "0:a:0", "-t", "121", "-ac", "1", "-ar", "24000", "-f", "s16le", "pipe:1")
		pcm, err := cmd.Output()
		if err != nil || len(pcm) == 0 {
			writeError(w, 422, "cannot decode dialogue audio")
			return
		}
		n := len(pcm) / 2
		end = start + n
		total += n
		if n > 120*dialogueRate || total > maxSamples || end > maxSamples {
			writeError(w, 413, "dialogue exceeds 2 minutes per take or 10 minutes total")
			return
		}
		if subtitles {
			fmt.Fprintf(&srt, "%d\n%s --> %s\n%s\n\n", i+1, dialogueTime(start), dialogueTime(end), strings.Join(strings.Fields(c.Text), " "))
			continue
		}
		if end > len(mix) {
			mix = append(mix, make([]int32, end-len(mix))...)
		}
		for j := range n {
			mix[start+j] += int32(int16(binary.LittleEndian.Uint16(pcm[2*j:])))
		}
	}
	w.Header().Set("Cache-Control", "private, no-store")
	if subtitles {
		w.Header().Set("Content-Type", "application/x-subrip; charset=utf-8")
		w.Header().Set("Content-Disposition", `attachment; filename="dialogue.srt"`)
		io.WriteString(w, srt.String())
		return
	}
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Content-Disposition", `attachment; filename="dialogue.wav"`)
	writeDialogueWAV(w, mix)
}

func dialogueTime(samples int) string {
	ms := (samples*1000 + dialogueRate/2) / dialogueRate
	return fmt.Sprintf("%02d:%02d:%02d,%03d", ms/3600000, ms/60000%60, ms/1000%60, ms%1000)
}

func writeDialogueWAV(w io.Writer, mix []int32) {
	// Mono PCM16. Saturate only after summing all overlapping lines.
	b := make([]byte, 44+2*len(mix))
	le := binary.LittleEndian
	copy(b, "RIFF")
	le.PutUint32(b[4:], uint32(len(b)-8))
	copy(b[8:], "WAVEfmt ")
	le.PutUint32(b[16:], 16)
	le.PutUint16(b[20:], 1)
	le.PutUint16(b[22:], 1)
	le.PutUint32(b[24:], dialogueRate)
	le.PutUint32(b[28:], 2*dialogueRate)
	le.PutUint16(b[32:], 2)
	le.PutUint16(b[34:], 16)
	copy(b[36:], "data")
	le.PutUint32(b[40:], uint32(len(b)-44))
	for i, v := range mix {
		le.PutUint16(b[44+2*i:], uint16(max(math.MinInt16, min(math.MaxInt16, v))))
	}
	w.Write(b)
}
