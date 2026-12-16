// Package kinds holds the job kinds that the workers offer, from their manifests.
package kinds

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

const (
	DefaultMaxRuntimeS = 1800
	MaxCount           = 64
)

var media = []string{"image", "video", "audio", "mesh", "scene"}

// InputSpec describes one input slot of a kind.
type InputSpec struct {
	SourceKind string   `json:"source_kind,omitempty"`
	Field      string   `json:"field"`
	Media      []string `json:"media"`
	Min        int      `json:"min"`
	Max        int      `json:"max"`
	Roles      []string `json:"roles,omitempty"` // allowed values of the per-input "role"; empty: no roles
	Crop       string   `json:"crop,omitempty"`  // param holding the aspect ("16:9"); entries may carry a "crop" rect
	// Prompts lets the form draw boxes and points on an entry: "boxes" [{x, y, w, h}] and
	// "points" [{x, y, positive}], in pixels of the image or of the first video frame.
	Prompts bool `json:"prompts,omitempty"`
	// Draw lets the form draw on the first entry: a mask or an annotation (with the clean original in Source).
	// With On, the form draws the mask on the first entry of the slot On names and puts it into this slot.
	Draw *struct {
		Modes  []string `json:"modes"`
		Source string   `json:"source,omitempty"`
		On     string   `json:"on,omitempty"`
	} `json:"draw,omitempty"`
}

// Entry is what CheckInputs needs to know about one input entry.
type Entry struct {
	SourceKind string // empty for uploads
	Media      string
	Role       string // "" when the entry has no role
}

// Kind is one job kind, as the manifest declares it.
type Kind struct {
	ID          string          `json:"id"`
	Title       string          `json:"title"`
	Form        string          `json:"form"`
	Params      json.RawMessage `json:"params"`
	Inputs      []InputSpec     `json:"inputs"`
	Output      string          `json:"output"`
	MaxRuntimeS int             `json:"max_runtime_s"`
	Enhance     string          `json:"enhance,omitempty"` // prompt enhancer rule set, for example "h3"
	Worker      string          `json:"worker"`            // set from the manifest's worker name
}

type manifest struct {
	Worker string `json:"worker"`
	Kinds  []Kind `json:"kinds"`
}

// Registry is the set of all kinds, with compiled parameter schemas. It is safe for
// concurrent use; Replace updates one worker's kinds when its image changes.
type Registry struct {
	mu      sync.RWMutex
	kinds   map[string]Kind
	schemas map[string]*jsonschema.Schema
}

// Load reads the manifests, keyed by worker name.
func Load(manifests map[string][]byte) (*Registry, error) {
	r := &Registry{kinds: map[string]Kind{}, schemas: map[string]*jsonschema.Schema{}}
	for worker, raw := range manifests {
		if err := r.Replace(worker, raw); err != nil {
			return nil, err
		}
	}
	return r, nil
}

// Replace sets the kinds of one worker from its manifest. On error nothing changes.
func (r *Registry) Replace(worker string, raw []byte) error {
	var m manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return fmt.Errorf("manifest of %s: %w", worker, err)
	}
	if m.Worker != worker {
		return fmt.Errorf("manifest of %s names worker %q", worker, m.Worker)
	}
	kinds, schemas := map[string]Kind{}, map[string]*jsonschema.Schema{}
	for _, k := range m.Kinds {
		k, schema, err := check(worker, k)
		if err == nil {
			if _, dup := kinds[k.ID]; dup {
				err = fmt.Errorf("listed twice")
			}
		}
		if err != nil {
			return fmt.Errorf("manifest of %s: kind %s: %w", worker, k.ID, err)
		}
		kinds[k.ID], schemas[k.ID] = k, schema
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for id := range kinds {
		if other, ok := r.kinds[id]; ok && other.Worker != worker {
			return fmt.Errorf("manifest of %s: kind %s: already offered by %s", worker, id, other.Worker)
		}
	}
	for id, k := range r.kinds {
		if k.Worker == worker {
			delete(r.kinds, id)
			delete(r.schemas, id)
		}
	}
	maps.Copy(r.kinds, kinds)
	maps.Copy(r.schemas, schemas)
	return nil
}

// check validates one kind from a manifest and compiles its schema.
func check(worker string, k Kind) (Kind, *jsonschema.Schema, error) {
	if k.ID == "" {
		return k, nil, fmt.Errorf("missing id")
	}
	if k.Output != "lora" && k.Output != "score" && !slices.Contains(media, k.Output) {
		return k, nil, fmt.Errorf("output must be image, video, audio, mesh, scene, score or lora")
	}
	for _, in := range k.Inputs {
		if in.Field == "" || in.Min < 0 || in.Max < max(in.Min, 1) || len(in.Media) == 0 {
			return k, nil, fmt.Errorf("bad input slot %+v", in)
		}
		for _, m := range in.Media {
			if !slices.Contains(media, m) {
				return k, nil, fmt.Errorf("input %s: unknown media %q", in.Field, m)
			}
		}
	}
	if k.MaxRuntimeS <= 0 {
		k.MaxRuntimeS = DefaultMaxRuntimeS
	}
	k.Worker = worker
	schema, err := compile(k.ID, k.Params)
	return k, schema, err
}

func compile(id string, raw json.RawMessage) (*jsonschema.Schema, error) {
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("params schema: %w", err)
	}
	c := jsonschema.NewCompiler()
	url := "lab:///" + id + ".json"
	if err := c.AddResource(url, doc); err != nil {
		return nil, err
	}
	schema, err := c.Compile(url)
	if err != nil {
		return nil, fmt.Errorf("params schema: %w", err)
	}
	return schema, nil
}

func (r *Registry) Kind(id string) (Kind, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	k, ok := r.kinds[id]
	return k, ok
}

// All returns every kind, sorted by id.
func (r *Registry) All() []Kind {
	r.mu.RLock()
	all := slices.Collect(maps.Values(r.kinds))
	r.mu.RUnlock()
	slices.SortFunc(all, func(a, b Kind) int { return strings.Compare(a.ID, b.ID) })
	return all
}

// ValidateParams checks params against the kind's schema.
func (r *Registry) ValidateParams(id string, params json.RawMessage) error {
	r.mu.RLock()
	schema, ok := r.schemas[id]
	r.mu.RUnlock()
	if !ok {
		return fmt.Errorf("unknown kind %q", id)
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(params))
	if err != nil {
		return fmt.Errorf("params: %w", err)
	}
	if err := schema.Validate(doc); err != nil {
		return fmt.Errorf("params: %v", err)
	}
	return nil
}

// CheckInputs checks the inputs (field -> entries) against the slots: fields, counts, media and roles.
func CheckInputs(k Kind, inputs map[string][]Entry) error {
	for field := range inputs {
		if !slices.ContainsFunc(k.Inputs, func(in InputSpec) bool { return in.Field == field }) {
			return fmt.Errorf("%s has no input %q", k.ID, field)
		}
	}
	for _, spec := range k.Inputs {
		got := inputs[spec.Field]
		if len(got) < spec.Min || len(got) > spec.Max {
			return fmt.Errorf("input %s needs %d to %d entries, got %d", spec.Field, spec.Min, spec.Max, len(got))
		}
		for _, e := range got {
			if !slices.Contains(spec.Media, e.Media) {
				return fmt.Errorf("input %s accepts %s, not %s", spec.Field, strings.Join(spec.Media, ", "), e.Media)
			}
			if spec.SourceKind != "" && e.SourceKind != spec.SourceKind {
				return fmt.Errorf("input %s requires an output from %s", spec.Field, spec.SourceKind)
			}
			if e.Role != "" && !slices.Contains(spec.Roles, e.Role) {
				if len(spec.Roles) == 0 {
					return fmt.Errorf("input %s takes no roles", spec.Field)
				}
				return fmt.Errorf("input %s: role must be one of %s", spec.Field, strings.Join(spec.Roles, ", "))
			}
		}
	}
	return nil
}

// Prepare makes the params for count jobs: it fills in schema defaults, resolves seeds
// and checks each result against the schema. If the kind has a seed parameter, a seed
// of -1 becomes a random seed per job, and a fixed seed counts up per job.
func (r *Registry) Prepare(id string, params json.RawMessage, count int, random func() int64) ([]json.RawMessage, error) {
	r.mu.RLock()
	k, ok := r.kinds[id]
	schema := r.schemas[id]
	r.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown kind %q", id)
	}
	if count < 1 || count > MaxCount {
		return nil, fmt.Errorf("count must be 1 to %d", MaxCount)
	}
	if err := r.ValidateParams(id, params); err != nil {
		return nil, err
	}
	var values map[string]any
	decoder := json.NewDecoder(bytes.NewReader(params))
	decoder.UseNumber() // keep large integers exact
	if err := decoder.Decode(&values); err != nil || values == nil {
		return nil, fmt.Errorf("params must be an object")
	}
	properties, conditional := schemaProperties(k)
	provided := maps.Clone(values)
	for name, prop := range properties {
		if _, set := values[name]; !set && prop.Default != nil {
			values[name] = prop.Default
		}
	}
	// Conditional defaults are annotations, not enforced constants. Resolve
	// active allOf/if/then defaults only for omissions, after the base defaults
	// select a model. Use the compiled validator, not a second condition matcher.
	if conditional {
		for _, rule := range schema.AllOf {
			if rule.If == nil || rule.Then == nil || rule.If.Validate(values) != nil {
				continue
			}
			for name, prop := range rule.Then.Properties {
				_, explicit := provided[name]
				_, declared := properties[name]
				if !explicit && declared && prop.Default != nil {
					values[name] = *prop.Default
				}
			}
		}
	}
	_, seeded := properties["seed"]
	base := int64(-1)
	if n, ok := values["seed"].(json.Number); ok {
		if v, err := n.Int64(); err == nil {
			base = v
		}
	}
	out := make([]json.RawMessage, count)
	for i := range out {
		if seeded {
			if base < 0 {
				values["seed"] = random()
			} else {
				values["seed"] = base + int64(i)
			}
		}
		raw, err := json.Marshal(values)
		if err != nil {
			return nil, err
		}
		if err := r.ValidateParams(id, raw); err != nil {
			return nil, fmt.Errorf("job %d of %d: %w", i+1, count, err)
		}
		out[i] = raw
	}
	return out, nil
}

type property struct {
	Default any `json:"default"`
}

func schemaProperties(k Kind) (map[string]property, bool) {
	var schema struct {
		Properties          map[string]property `json:"properties"`
		ConditionalDefaults bool                `json:"x-conditional-defaults"`
	}
	json.Unmarshal(k.Params, &schema)
	return schema.Properties, schema.ConditionalDefaults
}
