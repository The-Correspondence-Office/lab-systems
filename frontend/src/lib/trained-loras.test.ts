import { describe, expect, it } from "vitest";
import { baseLabel, generationKindForLora, managedGeneration, selectionForLora, generationKinds, managedLoraSchema, trainedLoraError, incompatibleLoras, generationSchema } from "./trained-loras";
import { defaults, merge } from "./form";
import type { JsonSchema, Kind, TrainedLora } from "./types";
const loras = [{ id: "s", name: "Portrait", base: "sft", trigger: "person" },
  { id: "b", name: "Landscape", base: "base", trigger: "land" }] as TrainedLora[];
const values = { model: "auto", profile: "standard", trained_loras: [{ id: "s", strength: 0.8 }] };

describe("explicit managed LoRA generation", () => {
  it("excludes artifact kinds from generation, including restored last-kind choices", () => {
    const kinds = [{ id: "moss.t2i", output: "image" }, { id: "moss.train", output: "lora" }] as Kind[];
    expect(generationKinds(kinds).map((k) => k.id)).toEqual(["moss.t2i"]);
  });

  it("does not add undeclared worker parameters or change legacy generation defaults", () => {
    const kind: Kind = { id: "moss.t2i", title: "MOSS", form: "moss", inputs: [], output: "image", worker: "moss", available: true,
      reason: null, max_runtime_s: 3600, params: { properties: { prompt: { default: "" } } } };
    expect(generationSchema(kind, loras)).toBe(kind.params);
    expect(defaults(generationSchema(kind, loras))).toEqual({ prompt: "" });
  });

  it("adds a managed choice list only to MOSS, without touching styles or prompts", () => {
    const schema: JsonSchema = { properties: { prompt: { default: "" }, loras: { type: "array", default: [] }, trained_loras: managedLoraSchema([]) } };
    const k = { id: "moss.t2i", params: schema } as Kind;
    const extended = generationSchema(k, loras);
    expect(defaults(schema)).toEqual({ prompt: "", loras: [], trained_loras: [] });
    expect(defaults(extended)).toEqual({ prompt: "", loras: [], trained_loras: [] });
    const params = { prompt: '{"summary":{"caption":"hi"}}', loras: [{ id: "lenovo", strength: 0.7 }], trained_loras: values.trained_loras };
    expect(merge(extended, params)).toEqual(params);
    expect(generationSchema({ ...k, id: "other" }, loras)).toBe(schema);
    expect(managedLoraSchema(loras)).toMatchObject({ maxItems: 8, items: { properties: { strength: { minimum: 0, maximum: 3 } } } });
    expect(JSON.stringify(managedLoraSchema(loras))).toMatch(/SFT/);
    expect(JSON.stringify(managedLoraSchema(loras))).toMatch(/person/);
  });

  it.each([
    ["auto", "s", "b"],
    ["base", "b", "s"],
  ])("allows only matching %s / Standard LoRAs and retains cross-base selections", (model, matching, other) => {
    const selected = { model, profile: "standard", trained_loras: [{ id: matching, strength: 0.8 }] };
    expect(trainedLoraError("moss.t2i", selected, loras)).toBe("");
    expect(incompatibleLoras(selected, loras)).not.toHaveProperty(matching);
    expect(incompatibleLoras(selected, loras)).toHaveProperty(other);
    const crossBase = { ...selected, trained_loras: [{ id: other, strength: 0.8 }] };
    expect(trainedLoraError("moss.t2i", crossBase, loras)).not.toBe("");
    expect(selected.trained_loras).toEqual([{ id: matching, strength: 0.8 }]);
    expect(crossBase.trained_loras).toEqual([{ id: other, strength: 0.8 }]);
  });

  it("labels the explicit non-turbo Base checkpoint", () => {
    expect(baseLabel("base")).toBe("Base · Base / Standard");
    expect(JSON.stringify(managedLoraSchema(loras))).toContain("Base · Base / Standard");
  });

  it.each(["auto", "base", "moody-moss-v1", "kromoss-v1", "unknown"])("rejects unverified %s combinations without dropping selections", (model) => {
    for (const lora of loras) {
      for (const profile of ["standard", "sft-4step", "sft-8step", "base-8step", "dmd2-8step", "unknown"]) {
        if (profile === "standard" && ((model === "auto" && lora.base === "sft") || (model === "base" && lora.base === "base"))) continue;
        const selected = { model, profile, trained_loras: [{ id: lora.id, strength: 0.8 }] };
        expect(trainedLoraError("moss.t2i", selected, loras)).not.toBe("");
        expect(incompatibleLoras(selected, loras)).toHaveProperty(lora.id);
        expect(selected.trained_loras).toEqual([{ id: lora.id, strength: 0.8 }]);
      }
    }
    expect(trainedLoraError("other", values, loras)).not.toBe("");
  });

  it.each([NaN, Infinity, -0.1, 3.1])("rejects invalid strength %s", (strength) => {
    expect(trainedLoraError("moss.t2i", { ...values, trained_loras: [{ id: "s", strength }] }, loras)).not.toBe("");
  });

  it("rejects unmanaged IDs, duplicates, malformed and excessive selections", () => {
    for (const trained_loras of [[{ id: "path/to/file", strength: 1 }], [...values.trained_loras, ...values.trained_loras],
      Array(9).fill({ id: "s", strength: 1 }), "bad", [{ id: "s", strength: 1, path: "evil" }]]) {
      expect(trainedLoraError("moss.t2i", { ...values, trained_loras }, loras)).not.toBe("");
    }
  });
});

it("shows nicknames with immutable source provenance and legacy final-step fallback", async () => {
  const { loraLabel, selectionForLora } = await import("./trained-loras");
  const lora = { ...loras[0], nickname: "Early portrait", step: 250, job_id: 7, config: { steps: 1000 } } as TrainedLora;
  expect(loraLabel(lora)).toContain("Early portrait");
  expect(loraLabel(lora)).toContain("step 250");
  expect(loraLabel(lora)).toContain("run 7");
  expect(loraLabel({ ...lora, nickname: undefined, step: undefined })).toContain("Portrait · step 1000");
  expect(lora.name).toBe("Portrait");
  const before = { prompt: "keep", seed: 12, width: 1024, height: 768, steps: 30, cfg: 4, model: "base", profile: "base-8step", trained_loras: [{ id: "b", strength: 0.5 }] };
  expect(selectionForLora(before, lora, [lora, loras[1]]).error).toMatch(/incompatible/i);
  expect(before.trained_loras).toEqual([{ id: "b", strength: 0.5 }]);
  const next = selectionForLora({ ...before, trained_loras: [] }, lora, [lora]);
  expect(next.values).toMatchObject({ prompt: "keep", seed: 12, width: 1024, height: 768, steps: 30, cfg: 4, model: "auto", profile: "standard", trained_loras: [{ id: "s", strength: 1 }] });

});

it("routes Qwen, Z-Image and FLUX LoRAs to their own generation kinds only", () => {
    const [qwen, zimage, flux] = (["qwen2", "zimage", "flux3"] as const).map((base) => ({ id: base, name: base, base, trigger: "" }) as TrainedLora);
    expect([qwen, zimage, flux].map(generationKindForLora)).toEqual(["qwen.t2i", "zimage.t2i", "flux3.t2i"]);
    expect(["qwen.edit", "flux3.edit", "zimage.t2i"].every(managedGeneration)).toBe(true);
    expect(managedGeneration("h3.t2v")).toBe(false);
    const all = [qwen, zimage, flux];
    expect(Object.keys(incompatibleLoras({}, all, "flux3.edit"))).toEqual(["qwen2", "zimage"]);
    expect(selectionForLora({ prompt: "x" }, flux, all, "flux3.t2i")).toEqual({ values: { prompt: "x", trained_loras: [{ id: "flux3", strength: 1 }] }, error: "" });
    expect(trainedLoraError("qwen.t2i", { trained_loras: [{ id: "zimage", strength: 1 }] }, all)).toMatch(/incompatible/);
});
