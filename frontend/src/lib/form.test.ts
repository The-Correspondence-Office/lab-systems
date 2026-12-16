import { describe, expect, it } from "vitest";
import { applyRules, aspectGroups, presetFor, carried, choicesOf, defaults, fieldsOf, labelOf, merge, optionsOf, shown, sizePreset, stepOf } from "./form";
import type { JsonSchema } from "./types";

const schema: JsonSchema = {
  type: "object", required: ["prompt"],
  properties: {
    prompt: { type: "string" },
    seed: { type: "integer", minimum: -1, default: -1 },
    steps: { type: "integer", minimum: 1, maximum: 50, default: 4 },
    turbo: { type: "boolean", default: true },
    quality: { type: "string", enum: ["draft", "native"], default: "draft" },
  },
};

describe("generic form", () => {
  it("lists fields with their widget, prompt first", () => {
    expect(fieldsOf(schema).map((f) => `${f.name}:${f.widget}`))
      .toEqual(["prompt:prompt", "seed:seed", "steps:number", "turbo:check", "quality:select"]);
  });

  it("starts from the defaults and keeps values that fit a new kind", () => {
    expect(defaults(schema)).toEqual({ prompt: "", seed: -1, steps: 4, turbo: true, quality: "draft" });
    const other: JsonSchema = { properties: { prompt: { type: "string" }, steps: { type: "integer", maximum: 8, default: 6 } } };
    expect(merge(other, { prompt: "cat", steps: 40, turbo: false })).toEqual({ prompt: "cat", steps: 6 });
    expect(merge(other, { prompt: "cat", steps: 5 })).toEqual({ prompt: "cat", steps: 5 });
  });
});

describe("schema rules", () => {
  const ruled: JsonSchema = {
    properties: { profile: { enum: ["standard", "turbo"] }, steps: { type: "integer" }, cfg: { type: "number" } },
    allOf: [{ if: { properties: { profile: { enum: ["turbo"] } }, required: ["profile"] }, then: { properties: { steps: { const: 6 }, cfg: { const: 1 } } } }],
  };

  it("sets the fixed values of a rule that applies", () => {
    expect(applyRules(ruled, { profile: "turbo", steps: 40, cfg: 4 })).toEqual({ profile: "turbo", steps: 6, cfg: 1 });
    expect(applyRules(ruled, { profile: "standard", steps: 40, cfg: 4 })).toEqual({ profile: "standard", steps: 40, cfg: 4 });
  });

  it("names the fields a rule fixes, so the form can lock them", () => {
    const fields = fieldsOf(ruled);
    expect(fields.map((f) => f.name)).toEqual(["profile", "steps", "cfg"]);
  });
});

describe("rule defaults and limits", () => {
  const h3: JsonSchema = {
    properties: { turbo: { type: "boolean" }, checkpoint: { enum: ["auto", "hybrid"] }, steps: { type: "integer" } },
    allOf: [
      { if: { properties: { turbo: { const: true } }, required: ["turbo"] }, then: { properties: { steps: { maximum: 8, default: 6 } } } },
      { if: { properties: { turbo: { const: false } }, required: ["turbo"] }, then: { properties: { steps: { default: 20 } } } },
      { if: { properties: { turbo: { const: true }, checkpoint: { const: "hybrid" } }, required: ["turbo", "checkpoint"] },
        then: { properties: { steps: { default: 8 } } } },
    ],
  };

  it("applies a rule's defaults when the rule starts to apply, and only then", () => {
    const turboOn = { turbo: true, checkpoint: "auto", steps: 6 };
    const off = applyRules(h3, { ...turboOn, turbo: false }, turboOn);
    expect(off.steps).toBe(20);
    expect(applyRules(h3, { ...off, steps: 25 }, off).steps).toBe(25); // the user's own value stays
    expect(applyRules(h3, { ...turboOn, checkpoint: "hybrid" }, turboOn).steps).toBe(8);
  });

  it("keeps values inside the limits of the rules that apply", () => {
    const standard = { turbo: false, checkpoint: "auto", steps: 25 };
    expect(applyRules(h3, { ...standard, turbo: true, steps: 25 }, { ...standard, steps: 25 }).steps).toBe(6);
    expect(applyRules(h3, { turbo: true, checkpoint: "auto", steps: 12 }).steps).toBe(8);
  });
});

describe("choice lists", () => {
  const loras: JsonSchema = {
    properties: {
      loras: { type: "array", maxItems: 2, items: { properties: {
        id: { oneOf: [{ const: "crt", title: "CRT", default: 0.8 }, { const: "purple", title: "Purple", default: 0.7 }] },
        strength: { type: "number", minimum: 0, maximum: 3 } } } },
    },
  };

  it("shows an array of {id, strength} as a choice list with labels and suggested strengths", () => {
    const [field] = fieldsOf(loras);
    expect(field.widget).toBe("choices");
    expect(choicesOf(field.schema)).toEqual([{ id: "crt", title: "CRT", strength: 0.8 }, { id: "purple", title: "Purple", strength: 0.7 }]);
  });
});

describe("switching kinds", () => {
  it("keeps the prompt texts, not the settings of the other model", () => {
    expect(carried({ prompt: "a fox", negative_prompt: "blur", steps: 8, cfg: 1, width: 1024 })).toEqual({ prompt: "a fox", negative_prompt: "blur" });
    expect(carried({ steps: 8 })).toEqual({});
  });

  it("starts a kind with a default prompt from that default and leaves the old default behind", () => {
    const upscale: JsonSchema = { properties: { prompt: { type: "string", default: "make it sharp" }, negative_prompt: { type: "string", default: "" } } };
    expect(carried({ prompt: "a fox", negative_prompt: "blur" }, schema, upscale)).toEqual({ negative_prompt: "blur" });
    expect(carried({ prompt: "make it sharp", negative_prompt: "" }, upscale, schema)).toEqual({});
    expect(carried({ prompt: "make it sharper" }, upscale, schema)).toEqual({ prompt: "make it sharper" });
  });
});

describe("size presets", () => {
  const sized: JsonSchema = { "x-sizes": [{ label: "1:1 · 1 MP", width: 1024, height: 1024 }, { label: "16:9 · 1 MP", width: 1344, height: 768 }],
    properties: { width: { type: "integer" }, height: { type: "integer" } } };

  it("names the preset that matches the size, else none", () => {
    expect(sizePreset(sized, { width: 1344, height: 768 })?.label).toBe("16:9 · 1 MP");
    expect(sizePreset(sized, { width: 1000, height: 768 })).toBeUndefined();
  });

  it("keeps the width and height defaults", () => {
    const withDefaults: JsonSchema = { ...sized, properties: { width: { type: "integer", default: 2048 }, height: { type: "integer", default: 1536 } } };
    expect(defaults(withDefaults)).toEqual({ width: 2048, height: 1536 });
    expect(merge(withDefaults, { width: 1024 })).toEqual({ width: 1024, height: 1536 });
  });

  it("lays width and height out as one size field", () => {
    expect(fieldsOf(sized).map((f) => `${f.name}:${f.widget}`)).toEqual(["size:size"]);
  });
});

describe("labels and option titles", () => {
  it("reads oneOf titles as select options, else the enum values", () => {
    const s: JsonSchema = { properties: { model: { type: "string", oneOf: [{ const: "a.safetensors", title: "Official" }], default: "a.safetensors" } } };
    const [f] = fieldsOf(s);
    expect(f.widget).toBe("select");
    expect(optionsOf(f.schema)).toEqual([{ value: "a.safetensors", title: "Official" }]);
    expect(optionsOf({ enum: ["draft", "native"] })).toEqual([{ value: "draft", title: "draft" }, { value: "native", title: "native" }]);
    expect(merge(s, { model: "a.safetensors" })).toEqual({ model: "a.safetensors" });
  });

  it("makes readable labels", () => {
    expect(labelOf("ref_image_size")).toBe("Ref image size");
    expect(labelOf("cfg")).toBe("CFG");
    expect(labelOf("sda")).toBe("SDA");
    expect(labelOf("lora_strength")).toBe("LoRA strength");
  });
});

describe("showing saved settings", () => {
  const schema: JsonSchema = { properties: {
    model: { oneOf: [{ const: "dark-beast-3", title: "Dark Beast 3.0" }] },
    loras: { type: "array", items: { properties: { id: { oneOf: [{ const: "crt", title: "CRT Vaporwave" }] }, strength: { type: "number" } } } },
    steps: { type: "integer" },
  } };

  it("uses option titles and readable lists", () => {
    expect(shown(schema, "model", "dark-beast-3")).toBe("Dark Beast 3.0");
    expect(shown(schema, "loras", [])).toBe("none");
    expect(shown(schema, "loras", [{ id: "crt", strength: 0.8 }])).toBe("CRT Vaporwave 0.8");
    expect(shown(schema, "steps", 8)).toBe("8");
    expect(shown(schema, "unknown", true)).toBe("yes");
  });

  it("names trained LoRAs from the catalog, or by a short ID", () => {
    const id = "e68ded4a092f427d5f07fadcc5884821";
    expect(shown(schema, "trained_loras", [{ id, strength: 1.2 }], { [id]: "Pixel style" })).toBe("Pixel style 1.2");
    expect(shown(schema, "trained_loras", [{ id, strength: 1.2 }])).toBe("e68ded4a 1.2");
  });
});

describe("number steps", () => {
  it("steps a decimal field by a tenth of its range, rounded down to a power of ten", () => {
    expect(stepOf({ type: "number", minimum: 0.05, maximum: 0.95 })).toBe(0.01);
    expect(stepOf({ type: "number", minimum: 0, maximum: 2 })).toBe(0.1);
    expect(stepOf({ type: "number", minimum: 4, maximum: 15 })).toBe(1);
    expect(stepOf({ type: "number" })).toBe("any");
    expect(stepOf({ type: "integer", minimum: 0, maximum: 1000 })).toBe(1);
    expect(stepOf({ type: "number", multipleOf: 0.25 })).toBe(0.25);
  });
});

describe("aspect groups", () => {
  const presets = [
    { label: "1:1 · 4 MP", width: 2048, height: 2048 }, { label: "16:9 · 4 MP", width: 2720, height: 1536 },
    { label: "1:1 · 1 MP", width: 1024, height: 1024 }, { label: "Wide", width: 1920, height: 800 },
  ];
  it("groups presets by aspect and keeps the tier on an aspect change", () => {
    const groups = aspectGroups(presets);
    expect(groups.map((g) => [g.aspect, g.presets.map((p) => p.tier)])).toEqual([
      ["1:1", ["4 MP", "1 MP"]], ["16:9", ["4 MP"]], ["Wide", ["1920 × 800"]],
    ]);
    expect(groups[1].ratio).toBeCloseTo(1.77, 2);
    expect(presetFor(groups[0], presets[1])).toBe(presets[0]);
    expect(presetFor(groups[1], presets[2])).toBe(presets[1]); // no 1 MP tier for 16:9: its first preset
  });
});
