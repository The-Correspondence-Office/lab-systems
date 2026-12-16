package api

import (
	"encoding/json"
	"errors"
	"labd/internal/enhancer"
	"labd/internal/store"
	"net/http"
	"slices"
	"strings"
	"unicode/utf8"
)

var exportSlots = make(chan struct{}, 2)

type portrait struct {
	Item  int64  `json:"item"`
	Label string `json:"label"`
}
type character struct {
	store.Record
	Name        string     `json:"name"`
	Description string     `json:"description"`
	Personality string     `json:"personality"`
	Images      []portrait `json:"images"`
	Mesh        int64      `json:"mesh"`
	Loras       []string   `json:"loras"`
	Mode        string     `json:"mode"`
	Speaker     string     `json:"speaker"`
	Language    string     `json:"language"`
	Instruction string     `json:"instruction"`
	Reference   int64      `json:"reference"`
	Transcript  string     `json:"reference_text"`
}
type line struct {
	Character   int64   `json:"character"`
	Prompt      string  `json:"prompt"`
	Instruction string  `json:"instruction"`
	Target      int     `json:"target_ms"`
	Gap         int     `json:"gap_ms"`
	Jobs        []int64 `json:"jobs"`
	Selected    int64   `json:"selected"`
}
type dialogueScene struct {
	store.Record
	Name    string `json:"name"`
	Context string `json:"context"`
	Lines   []line `json:"lines"`
}

func (s *Server) studioRoutes() {
	for _, kind := range []string{"characters", "dialogue"} {
		for _, route := range []string{"GET /api/" + kind, "POST /api/" + kind, "GET /api/" + kind + "/{id}", "PUT /api/" + kind + "/{id}", "DELETE /api/" + kind + "/{id}"} {
			s.mux.HandleFunc(route, func(w http.ResponseWriter, r *http.Request) { s.studio(w, r, kind) })
		}
	}
	for _, action := range []string{"POST /api/dialogue/{id}/takes", "POST /api/dialogue/{id}/suggest", "GET /api/dialogue/{id}/mix.wav", "GET /api/dialogue/{id}/subtitles.srt"} {
		s.mux.HandleFunc(action, s.sceneAction)
	}
}

func studioError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, store.ErrNotFound):
		writeError(w, 404, "not found")
	case errors.Is(err, store.ErrRevision):
		writeError(w, 409, err.Error())
	default:
		fail(w, err)
	}
}

func (s *Server) studio(w http.ResponseWriter, r *http.Request, kind string) {
	ctx, owner := r.Context(), currentUser(r).ID
	id, ok := pathID(r, "id")
	if !ok && r.PathValue("id") != "" {
		studioError(w, store.ErrNotFound)
		return
	}
	read := r.Method == "GET" || r.Method == "HEAD"
	if id != 0 || read {
		rows, err := s.lib.Store.Records(ctx, owner, kind, id)
		if err != nil {
			studioError(w, err)
			return
		}
		if read {
			if id == 0 {
				writeJSON(w, 200, map[string]any{kind: rows})
			} else {
				writeJSON(w, 200, rows[0])
			}
			return
		}
	}
	if r.Method == "DELETE" {
		rev, ok := positiveInt(r.URL.Query().Get("revision"))
		if !ok {
			writeError(w, 400, "revision required")
			return
		}
		if err := s.lib.Store.WriteRecord(ctx, owner, kind, store.Record{ID: id, Revision: rev}, nil, nil, nil); err != nil {
			studioError(w, err)
			return
		}
		w.WriteHeader(204)
		return
	}
	var value any
	var key *store.Record
	var name string
	var err error
	if kind == "characters" {
		c := &character{Mode: "custom", Language: "Auto", Speaker: "Vivian"}
		if !readJSON(w, r, c) {
			return
		}
		value, key, name = c, &c.Record, c.Name
		err = s.checkCharacter(r, c)
	} else {
		d := &dialogueScene{}
		if !readJSON(w, r, d) {
			return
		}
		value, key, name = d, &d.Record, d.Name
		err = s.checkScene(r, d)
	}
	if err != nil {
		studioError(w, err)
		return
	}
	if strings.TrimSpace(name) == "" || key.ID != id || (id == 0 && key.Revision != 0) {
		writeError(w, 400, "provide a name and matching id")
		return
	}
	err = s.lib.Store.WriteRecord(ctx, owner, kind, *key, nil, nil, func(k store.Record, _ []int64) ([]byte, error) { *key = k; return encodeStudio(value) })
	if err != nil {
		studioError(w, err)
		return
	}
	code := 200
	if id == 0 {
		code = 201
	}
	writeJSON(w, code, value)
}

func encodeStudio(value any) ([]byte, error) {
	b, err := json.Marshal(value)
	if len(b) > maxJSONBytes-128 {
		return nil, badRequest("record too large; split the scene or remove old takes")
	}
	return b, err
}

func (s *Server) checkCharacter(r *http.Request, c *character) error {
	if c.Images == nil {
		c.Images = []portrait{}
	}
	if len(c.Loras) > 32 || len(c.Images) > 64 {
		return badRequest("at most 32 LoRAs and 64 images")
	}
	if c.Loras == nil {
		c.Loras = []string{}
	}
	if !slices.Contains([]string{"custom", "design", "clone"}, c.Mode) || c.Mode == "clone" && c.Reference == 0 || c.Mode == "design" && strings.TrimSpace(c.Instruction) == "" || utf8.RuneCountInString(c.Instruction) > 1000 || utf8.RuneCountInString(c.Transcript) > 2000 {
		return badRequest("check voice mode, instruction and reference")
	}
	valid := func(id int64, media string) bool {
		i, err := s.lib.Store.Item(r.Context(), id)
		return err == nil && i.Owner == currentUser(r).ID && i.Media == media
	}
	for _, p := range c.Images {
		if !valid(p.Item, "image") {
			return badRequest("unknown character image")
		}
	}
	if c.Mesh != 0 && !valid(c.Mesh, "mesh") || c.Reference != 0 && !valid(c.Reference, "audio") {
		return badRequest("unknown mesh or audio")
	}
	for _, id := range c.Loras {
		if !s.ownLoRA(r.Context(), id) {
			return badRequest("unknown LoRA")
		}
	}
	return nil
}

func (s *Server) cast(r *http.Request, id int64) (c character, err error) {
	if id <= 0 {
		return c, store.ErrNotFound
	}
	rows, err := s.lib.Store.Records(r.Context(), currentUser(r).ID, "characters", id)
	if err != nil {
		return c, err
	}
	err = json.Unmarshal(rows[0], &c)
	return
}

func (s *Server) checkScene(r *http.Request, d *dialogueScene) error {
	if d.Lines == nil {
		d.Lines = []line{}
	}
	if len(d.Lines) > 128 {
		return badRequest("at most 128 lines")
	}
	for i := range d.Lines {
		l := &d.Lines[i]
		if l.Jobs == nil {
			l.Jobs = []int64{}
		}
		if l.Character != 0 {
			if _, err := s.cast(r, l.Character); err != nil {
				return badRequest("unknown character; recast this line")
			}
		}
		if l.Target < 0 || l.Target > 120000 || l.Gap < -600000 || l.Gap > 600000 || l.Selected != 0 && !slices.Contains(l.Jobs, l.Selected) {
			return badRequest("invalid timing or take selection")
		}
		if len(l.Jobs) > 64 {
			return badRequest("at most 64 takes per line")
		}
		seen := map[int64]bool{}
		for _, id := range l.Jobs {
			if seen[id] {
				return badRequest("duplicate take")
			}
			seen[id] = true
			j, err := s.lib.Store.Job(r.Context(), id)
			if err != nil || j.Owner != currentUser(r).ID || !strings.HasPrefix(j.Kind, "qwen3tts.") {
				return badRequest("unknown take")
			}
			if id == l.Selected {
				var recorded struct{ Prompt string }
				if json.Unmarshal(j.Params, &recorded) != nil || recorded.Prompt != l.Prompt {
					return badRequest("choose a take with the same spoken words")
				}
			}
		}
	}
	return nil
}

func (s *Server) sceneAction(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(r, "id")
	if !ok {
		studioError(w, store.ErrNotFound)
		return
	}
	ctx, owner := r.Context(), currentUser(r).ID
	rows, err := s.lib.Store.Records(ctx, owner, "dialogue", id)
	if err != nil {
		studioError(w, err)
		return
	}
	var d dialogueScene
	if err = json.Unmarshal(rows[0], &d); err != nil {
		fail(w, err)
		return
	}
	if r.Method == "HEAD" {
		w.WriteHeader(200)
		return
	}
	if r.Method == "GET" {
		select {
		case exportSlots <- struct{}{}:
			defer func() { <-exportSlots }()
		default:
			writeError(w, 429, "another export is in progress")
			return
		}
		var clips []dialogueClip
		for _, l := range d.Lines {
			if l.Selected <= 0 {
				writeError(w, 400, "select a take for each line")
				return
			}
			items, _, err := s.lib.Store.Items(ctx, store.Filter{Owner: owner, JobID: l.Selected, Limit: 1})
			if err != nil {
				fail(w, err)
				return
			}
			if len(items) == 0 || items[0].Media != "audio" {
				writeError(w, 409, "selected audio is unavailable")
				return
			}
			clips = append(clips, dialogueClip{s.lib.MediaPath(items[0]), l.Prompt, l.Gap})
		}
		serveDialogueExport(w, r, clips, strings.HasSuffix(r.URL.Path, ".srt"))
		return
	}
	var req struct {
		Revision int64 `json:"revision"`
		Index    int   `json:"index"`
		Count    int   `json:"count"`
	}
	if !readJSON(w, r, &req) {
		return
	}
	if req.Revision != d.Revision {
		studioError(w, store.ErrRevision)
		return
	}
	if req.Index < 0 || req.Index >= len(d.Lines) {
		writeError(w, 400, "invalid line")
		return
	}
	l := &d.Lines[req.Index]
	c, err := s.cast(r, l.Character)
	if err != nil || strings.TrimSpace(l.Prompt) == "" {
		writeError(w, 400, "choose a character and enter spoken text")
		return
	}
	if strings.HasSuffix(r.URL.Path, "/suggest") {
		s.suggestDirection(w, r, d, req.Index, c)
		return
	}
	if len(l.Jobs)+req.Count > 64 {
		writeError(w, 400, "at most 64 takes per line")
		return
	}
	if req.Count < 1 || req.Count > 4 {
		writeError(w, 400, "choose 1 to 4 takes")
		return
	}
	k, ok := s.kinds.Kind("qwen3tts." + c.Mode)
	if !ok {
		writeError(w, 409, "Qwen3-TTS unavailable")
		return
	}
	p := map[string]string{"language": c.Language, "prompt": l.Prompt}
	var raw map[string][]json.RawMessage
	if c.Mode == "clone" {
		ref, _ := json.Marshal(map[string]int64{"item": c.Reference})
		raw = map[string][]json.RawMessage{"reference": {ref}}
		p["reference_text"] = c.Transcript
	} else {
		p["instruction"] = strings.TrimSpace(c.Instruction + " " + l.Instruction)
		if c.Mode == "custom" {
			p["speaker"] = c.Speaker
		}
	}
	inputs, err := s.parseInputs(ctx, k, raw)
	if err != nil {
		fail(w, err)
		return
	}
	params, _ := json.Marshal(p)
	batch, err := s.kinds.Prepare(k.ID, params, req.Count, randomSeed)
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	jobs := make([]store.Job, len(batch))
	for i, b := range batch {
		jobs[i] = store.Job{Kind: k.ID, Worker: k.Worker, Params: b, State: "queued", Owner: owner}
	}
	err = s.lib.Store.WriteRecord(ctx, owner, "dialogue", d.Record, jobs, inputs, func(key store.Record, ids []int64) ([]byte, error) {
		d.Record = key
		l.Jobs = append(l.Jobs, ids...)
		return encodeStudio(d)
	})
	if err != nil {
		studioError(w, err)
		return
	}
	if s.queue != nil {
		s.queue.Wake()
	}
	s.publish("job", l.Jobs[len(l.Jobs)-len(batch):]...)
	writeJSON(w, 201, d)
}

func (s *Server) suggestDirection(w http.ResponseWriter, r *http.Request, d dialogueScene, index int, c character) {
	if c.Mode == "clone" || s.settings == nil || s.enhancer == nil {
		writeError(w, 409, "use Custom Voice or Voice Design and configure the enhancer first")
		return
	}
	settings, err := s.settings.Load()
	if err != nil {
		fail(w, err)
		return
	}
	if settings.Model == "" || settings.BaseURL == "" {
		writeError(w, 409, "configure the enhancer first")
		return
	}
	script := []any{}
	for i, l := range d.Lines {
		actor, _ := s.cast(r, l.Character)
		script = append(script, map[string]any{"line": i + 1, "actor": actor.Name, "words": l.Prompt, "target_ms": l.Target})
	}
	context, _ := json.Marshal(map[string]any{"scene": d.Context, "script": script, "personality": c.Personality, "voice": c.Instruction, "line_to_direct": index + 1})
	result, err := s.enhancer.Enhance(r.Context(), enhancer.Request{Settings: settings, Rules: "direction", Context: context, Prompt: "Direct this line for the scene."})
	if err != nil {
		enhancerFailed(w, err)
		return
	}
	writeJSON(w, 200, map[string]string{"instruction": result.Prompt})
}
