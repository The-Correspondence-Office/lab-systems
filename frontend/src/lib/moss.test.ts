import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { carried, defaults, fieldsOf, merge, applyRules, optionsOf, fixedBy, choicesOf, sizePreset } from "./form";
import { targetsFor } from "./handoff";
import { generationSchema } from "./trained-loras";
import type { Kind } from "./types";

// Use the real worker schema: no duplicate frontend registration or hand-maintained fixture.
const workers = resolve("../workers");
const manifest = JSON.parse(execFileSync("python3", [resolve(workers, "moss/moss_worker.py"), "manifest"], {
  env: { ...process.env, PYTHONPATH: [resolve(workers, "sdk"), resolve(workers, "comfy")].join(":") },
  encoding: "utf8",
}));
const kind: Kind = { ...manifest.kinds[0], worker: "moss", available: true };


describe("MOSS manifest-backed form", () => {
  it("renders the generation controls with recommended defaults", () => {
    expect(kind.id).toBe("moss.t2i");
    expect(defaults(kind.params)).toEqual({ prompt: "", model: "auto", profile: "standard", loras: [], trained_loras: [], tileable: false, tile_axes: "xy", seam_percent: 12.5, repair_strength: 1, negative_prompt: "", width: 1024, height: 1024, steps: 50, cfg: 3, seed: -1 });
    const schema = generationSchema(kind, []);
    expect(schema.properties!.trained_loras.items!.properties!.id.oneOf).toEqual([]);
    expect(defaults(schema).trained_loras).toEqual([]);
    expect(fieldsOf(schema).map((f) => `${f.name}:${f.widget}`)).toEqual([
      "prompt:prompt", "model:select", "profile:select", "loras:choices", "trained_loras:choices", "tileable:check", "tile_axes:select", "seam_percent:number", "repair_strength:number", "negative_prompt:text", "size:size", "steps:number", "cfg:number", "seed:seed",
    ]);
  });

  it("offers all size labels through the generic size widget while keeping dimension constraints", () => {
    const sizes = kind.params["x-sizes"] ?? [];
    expect(sizes).toHaveLength(21);
    expect(sizes.map((p) => p.label)).toEqual([0.5, 1, 2].flatMap((mp) =>
      ["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"].map((aspect) => `${aspect} · ${mp} MP`)));
    const sizeField = fieldsOf(kind.params).find((f) => f.widget === "size");
    expect(sizeField).toMatchObject({ name: "size", schema: { minimum: 512, maximum: 2048, multipleOf: 16, default: 1024 } });
    expect(kind.params.properties!.height).toEqual(kind.params.properties!.width);
    expect(sizePreset(kind.params, defaults(kind.params))?.label).toBe("1:1 · 1 MP");
  });

  it("selects preset dimensions from metadata and reuses them without saving a synthetic size field", () => {
    const initial = { ...defaults(kind.params), prompt: "A poster", model: "kromoss-v1",
      profile: "dmd2-8step", steps: 8, cfg: 1, loras: [{ id: "lenovo", strength: 0.7 }] };
    for (const label of ["16:9 · 0.5 MP", "3:4 · 1 MP", "9:16 · 2 MP"]) {
      const preset = kind.params["x-sizes"]?.find((p) => p.label === label);
      expect(preset).toBeDefined();
      // The existing size control copies only these dimensions from the selected metadata.
      const selected = { ...initial, width: preset!.width, height: preset!.height };
      expect(applyRules(kind.params, selected, initial)).toEqual(selected);
      expect(sizePreset(kind.params, selected)).toEqual(preset);
      expect(applyRules(kind.params, merge(kind.params, selected))).toEqual(selected);
      expect(selected).not.toHaveProperty("size");
      expect(selected).not.toHaveProperty("label");
    }
  });

  it("keeps manual width and height editable and reusable after selecting a preset", () => {
    const preset = kind.params["x-sizes"]?.find((p) => p.label === "16:9 · 2 MP");
    expect(preset).toBeDefined();
    const selected = { ...defaults(kind.params), width: preset!.width, height: preset!.height };
    const manual = { ...selected, width: 1232, height: 912 };
    expect(sizePreset(kind.params, manual)).toBeUndefined();
    expect(fixedBy(kind.params, manual)).not.toHaveProperty("width");
    expect(fixedBy(kind.params, manual)).not.toHaveProperty("height");
    expect(applyRules(kind.params, manual, selected)).toEqual(manual);
    expect(merge(kind.params, manual)).toEqual(manual);
    expect(applyRules(kind.params, merge(kind.params, manual))).toEqual(manual);
  });

  it("carries prompt text, resets model settings and supports reuse including JSON layouts", () => {
    const prompt = '{"summary":{"caption":"A poster reading HELLO"},"items":[]}';
    const draft = carried({ prompt, negative_prompt: "blur", steps: 8, cfg: 1 }, undefined, kind.params);
    expect(merge(kind.params, draft)).toMatchObject({ prompt, negative_prompt: "blur", steps: 50, cfg: 3 });
    expect(merge(kind.params, { prompt, negative_prompt: "blur", width: 1536, height: 1024, steps: 60, cfg: 5, seed: 42 }))
      .toEqual({ prompt, model: "auto", profile: "standard", loras: [], trained_loras: [], tileable: false, tile_axes: "xy", seam_percent: 12.5, repair_strength: 1, negative_prompt: "blur", width: 1536, height: 1024, steps: 60, cfg: 5, seed: 42 });
  });

  it("switches profiles using manifest rules without frontend model-specific logic", () => {
    const schema = kind.params;
    expect(optionsOf(schema.properties!.profile).map((o) => o.value)).toEqual([
      "standard", "sft-4step", "sft-8step", "base-8step", "dmd2-8step",
    ]);
    const initial = defaults(schema);
    expect(initial).toMatchObject({ profile: "standard", steps: 50, cfg: 3, negative_prompt: "" });
    const four = applyRules(schema, { ...initial, profile: "sft-4step", negative_prompt: "blur" }, initial);
    expect(four).toMatchObject({ steps: 4, cfg: 1, negative_prompt: "" });
    const eight = applyRules(schema, { ...four, profile: "sft-8step" }, four);
    expect(eight).toMatchObject({ steps: 8, cfg: 1 });
    const base = applyRules(schema, { ...eight, profile: "base-8step" }, eight);
    expect(base).toMatchObject({ steps: 8, cfg: 1 });
    const dmd = applyRules(schema, { ...base, profile: "dmd2-8step" }, base);
    expect(dmd).toMatchObject({ steps: 8, cfg: 1 });
    expect(applyRules(schema, { ...dmd, profile: "standard" }, dmd)).toMatchObject({ steps: 50, cfg: 3 });
  });

  it("offers the requested checkpoints and style strengths through generic controls", () => {
    const props = kind.params.properties!;
    expect(optionsOf(props.model).map((o) => o.value)).toEqual(["auto", "base", "moody-moss-v1", "kromoss-v1"]);
    expect(choicesOf(props.loras).map(({ id, strength }) => ({ id, strength })))
      .toEqual([{ id: "lenovo", strength: 0.7 }, { id: "nicegirls", strength: 0.6 }, { id: "analog-2000s", strength: 0.7 }]);
    expect(props.loras).toMatchObject({ default: [], maxItems: 3 });
    expect(props.loras.items?.properties?.strength).toEqual({ type: "number", minimum: 0, maximum: 3 });
  });

  it("roundtrips checkpoint/profile switches without conflicting constants or inaccessible controls", () => {
    const schema = kind.params;
    let state = defaults(schema);
    const change = (name: string, value: unknown) => {
      // CreatePanel disables fixed selects: do not simulate edits the UI cannot make.
      expect(fixedBy(schema, state)).not.toHaveProperty(name);
      const next = applyRules(schema, { ...state, [name]: value }, state);
      expect(applyRules(schema, next, next)).toEqual(next); // The reactive effect must settle.
      // All active constants must agree, not merely the last one winning.
      for (const rule of schema.allOf ?? []) {
        const clause = rule.if;
        if (!clause || clause.required?.some((k) => !(k in next))) continue;
        if (!Object.entries(clause.properties ?? {}).every(([k, s]) => !(k in next)
          || ((s.const === undefined || s.const === next[k]) && (!s.enum || s.enum.includes(next[k]))))) continue;
        for (const [key, constraint] of Object.entries(rule.then?.properties ?? {})) {
          if (constraint.const !== undefined) expect(next[key]).toEqual(constraint.const);
          if (constraint.enum) expect(constraint.enum).toContain(next[key]);
        }
      }
      state = next;
    };
    change("model", "moody-moss-v1");
    expect(state).toMatchObject({ model: "moody-moss-v1", profile: "standard", steps: 25, cfg: 3 });
    expect(fixedBy(schema, state)).toMatchObject({ profile: "standard" });
    change("steps", 30); // Recommendations, not forced step counts.
    expect(state.steps).toBe(30);
    change("model", "auto");
    expect(state).toMatchObject({ profile: "standard", steps: 50, cfg: 3 });
    change("model", "kromoss-v1");
    change("profile", "dmd2-8step");
    expect(state).toMatchObject({ model: "kromoss-v1", steps: 8, cfg: 1, negative_prompt: "" });
    change("model", "moody-moss-v1");
    expect(state).toMatchObject({ model: "moody-moss-v1", profile: "standard", steps: 25, cfg: 3 });
    change("model", "kromoss-v1");
    expect(state).toMatchObject({ profile: "standard", steps: 50, cfg: 3 });
    for (const profile of ["sft-4step", "sft-8step", "base-8step"]) {
      change("profile", profile);
      expect(state).toMatchObject({ model: "auto", steps: profile === "sft-4step" ? 4 : 8, cfg: 1 });
      expect(fixedBy(schema, state)).toMatchObject({ model: "auto" });
      change("profile", "standard");
      expect(state).toMatchObject({ model: "auto", steps: 50, cfg: 3 });
      change("model", "kromoss-v1");
    }
    change("profile", "dmd2-8step");
    change("model", "auto");
    expect(state).toMatchObject({ model: "auto", profile: "dmd2-8step", steps: 8, cfg: 1 });
    change("profile", "standard");
    expect(state).toMatchObject({ model: "auto", steps: 50, cfg: 3 });
    change("model", "base");
    expect(state).toMatchObject({ model: "base", profile: "standard", steps: 50, cfg: 3 });
    expect(fixedBy(schema, state)).toMatchObject({ profile: "standard" });
    change("model", "auto");
    change("profile", "dmd2-8step");
    change("model", "base");
    expect(state).toMatchObject({ model: "base", profile: "standard", steps: 50, cfg: 3 });
  });

  it("reuses selected models, ordered styles and literal layout prompts", () => {
    const saved = { ...defaults(kind.params), prompt: '{"text":"HELLO\\nWORLD"}', model: "kromoss-v1",
      profile: "dmd2-8step", steps: 8, cfg: 1, loras: [{ id: "nicegirls", strength: 0.6 }, { id: "lenovo", strength: 0.7 }] };
    expect(applyRules(kind.params, merge(kind.params, saved))).toEqual(saved);
  });

  it("opts into MOSS-specific enhancement without image editing or reference inputs", () => {
    expect(kind.enhance).toBe("moss");
    expect(kind.inputs).toEqual([]);
    expect(targetsFor([kind], ["image"])).toEqual([]);
  });
});
