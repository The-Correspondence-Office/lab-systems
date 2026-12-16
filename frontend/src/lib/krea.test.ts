import { expect, it } from "vitest";
import { kreaKind, kreaLora } from "../test/krea";
import { defaults, applyRules } from "./form";
import { baseLabel, generationSchema, incompatibleLoras, selectionForLora, trainedLoraError } from "./trained-loras";
import { validateConfig } from "./training-state";
import type { TrainedLora } from "./types";

const krea = kreaLora();
const moss = { ...krea, id: "moss", base: "sft" } as TrainedLora;
it("accepts only RAW Krea2 training, preserving MOSS config defaults", () => {
  expect(validateConfig(krea.config)).toEqual([]);
  expect(validateConfig({ ...krea.config, base: "sft" })).toEqual([]);
  for (const base of ["krea2-raw", "krea2-turbo", "dark-beast-3"]) expect(validateConfig({ ...krea.config, base } as never)).not.toEqual([]);
  expect(baseLabel("krea2")).toMatch(/Krea2.*trained on RAW/);
});
it.each(["krea2-raw", "krea2-turbo", "dark-beast-3"])("allows Krea2 managed adapters on %s but not in MOSS", (model) => {
  const values = { model, trained_loras: [{ id: krea.id, strength: 0.7 }] };
  expect(trainedLoraError("krea.t2i", values, [krea])).toBe("");
  expect(incompatibleLoras(values, [krea, moss], "krea.t2i")).not.toHaveProperty(krea.id);
  expect(incompatibleLoras(values, [krea, moss], "krea.t2i")).toHaveProperty(moss.id);
  expect(trainedLoraError("moss.t2i", values, [krea])).toMatch(/incompatible/);
  expect(trainedLoraError("krea.t2i", { ...values, trained_loras: [{ id: moss.id, strength: 1 }] }, [moss])).toMatch(/incompatible/);
});
it("keeps community defaults, filters family choices and applies official defaults only when the model changes", () => {
  const kind = kreaKind();
  const schema = generationSchema(kind, [krea, moss]);
  expect(defaults(schema)).toEqual(defaults(kind.params));
  expect(defaults(schema)).toMatchObject({ model: "dark-beast-3", steps: 8, cfg: 1 });
  expect(schema.properties!.trained_loras.items!.properties!.id.oneOf!.map((o) => o.const)).toEqual([krea.id]);
  const initial = defaults(schema);
  const raw = applyRules(schema, { ...initial, model: "krea2-raw" }, initial);
  expect(raw).toMatchObject({ steps: 52, cfg: 4.5 });
  expect(applyRules(schema, { ...raw, model: "krea2-turbo" }, raw)).toMatchObject({ steps: 8, cfg: 1 });
  expect(applyRules(schema, { ...raw, steps: 23, cfg: 2.4 })).toMatchObject({ steps: 23, cfg: 2.4 });
  const legacy = { ...kind, params: { properties: { model: { enum: ["dark-beast-3"], default: "dark-beast-3" } } } };
  expect(generationSchema(legacy, [krea])).toBe(legacy.params);
});
it.each(["krea2-raw", "krea2-turbo", "dark-beast-3"])("hands off Krea checkpoints from %s without changing explicit settings or adding MOSS profile", (model) => {
  const before = { model, prompt: "my prompt", seed: 17, steps: 29, cfg: 3.2, width: 1216, height: 832, trained_loras: [] };
  const result = selectionForLora(before, krea, [krea], "krea.t2i");
  expect(result.error).toBe("");
  expect(result.values).toEqual({ ...before, trained_loras: [{ id: krea.id, strength: 1 }] });
  expect(before.trained_loras).toEqual([]);
});
it("defaults cross-worker handoff to official Turbo and refuses existing cross-family managed adapters", () => {
  const before = { model: "auto", profile: "standard", prompt: "keep", steps: 31, cfg: 4, trained_loras: [] };
  expect(selectionForLora(before, krea, [krea], "moss.t2i").values).toMatchObject({ model: "krea2-turbo", prompt: "keep", steps: 31, cfg: 4 });
  const selected = { ...before, trained_loras: [{ id: moss.id, strength: 0.8 }] };
  expect(selectionForLora(selected, krea, [krea, moss], "moss.t2i").error).toMatch(/incompatible/);
  expect(selected.trained_loras).toEqual([{ id: moss.id, strength: 0.8 }]);
});

it("preserves the manifest's model rules without appending frontend defaults", () => {
  const kind = kreaKind();
  expect(generationSchema(kind, [krea]).allOf).toBe(kind.params.allOf);
});
