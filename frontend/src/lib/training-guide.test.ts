import { describe, expect, it } from "vitest";
import { PURPOSES, datasetChecks, presetConfig } from "./training-guide";
import { validateConfig } from "./training-state";
import type { TrainingConfig, TrainingDataset } from "./types";

const config: TrainingConfig = { name: "Kana", base: "krea2", trigger: "inaiê", steps: 1000, rank: 16,
  learning_rate: 0.0003, resolution: 768, save_every: 100, seed: 7, alpha: 8 };

const dataset = (captions: string[], patch: Partial<TrainingConfig> = {}, size = 1024): TrainingDataset => ({
  id: "d", name: "d", instructions: "", revision: 1, created: 1, config: { ...config, ...patch },
  images: captions.map((caption, i) => ({ id: `${i}`, name: `${i}.png`, caption, tags: [], width: size, height: size,
    size: 1, mime: "image/png", url: "", thumb: "" })),
});
const texts = (d: TrainingDataset) => datasetChecks(d).map((c) => c.text).join("\n");

describe("training presets", () => {
  it("derives steps from exposures per image and keeps name, base, trigger and seed", () => {
    const next = presetConfig(config, "character", 30);
    expect(next).toMatchObject({ name: "Kana", base: "krea2", trigger: "inaiê", seed: 7,
      steps: 1250, rank: 32, learning_rate: 0.0001, resolution: 1024, save_every: 250, caption_dropout: 0.05 });
    expect(next.alpha).toBeUndefined();
  });

  it("clamps steps for very small and very large datasets", () => {
    expect(presetConfig(config, "character", 3).steps).toBe(1000);
    expect(presetConfig({ ...config, base: "base" }, "style", 100).steps).toBe(2000);
  });

  it("fills evaluation prompts only when there are none, with the trigger in place", () => {
    const filled = presetConfig(config, "character", 30).preview_prompts!;
    expect(filled.length).toBe(4);
    expect(filled.every((p) => p.includes("inaiê"))).toBe(true);
    expect(presetConfig({ ...config, preview_prompts: ["mine"] }, "character", 30).preview_prompts).toEqual(["mine"]);
  });

  it("always produces a valid config", () => {
    for (const base of ["sft", "base", "krea2"] as const)
      for (const purpose of PURPOSES)
        for (const images of [0, 1, 30, 100])
          expect(validateConfig(presetConfig({ ...config, base, trigger: "" }, purpose.id, images))).toEqual([]);
  });
});

describe("dataset checks", () => {
  const varied = ["inaiê sits on a stone wall by the sea, wearing a yellow raincoat, overcast light",
    "inaiê laughs in a busy market at night, close-up, neon reflections",
    "inaiê walks through a snowy forest in a long wool coat, wide shot",
    "inaiê reads a book on a sofa, warm lamp light, side view",
    "inaiê rides a bicycle on a country road in summer, full body"];

  it("reports exposures per image", () => {
    expect(texts(dataset(varied, { steps: 250 }))).toMatch(/50 exposures per image/);
  });

  it("names a phrase that is in nearly every caption", () => {
    const repeated = varied.map((c) => c.replace("inaiê", "inaiê, a woman in a red beaded fringe skirt,"));
    expect(texts(dataset(repeated))).toMatch(/"a woman in a red beaded fringe skirt" is in 5 of 5 captions/);
    expect(texts(dataset(varied))).not.toMatch(/captions\. Words/);
    const long = "a dark-tanned woman with long black hair and brown eyes in a red beaded fringe skirt";
    expect(texts(dataset(varied.map((c) => c.replace("inaiê", `inaiê, ${long},`)))).match(/captions\. Words/g)).toHaveLength(1);
  });

  it("does not warn about a class word or a caption template around the trigger", () => {
    expect(texts(dataset(varied.map((c) => c.replace("inaiê", "inaiê, a woman,"))))).not.toMatch(/captions\. Words/);
    expect(texts(dataset(varied.map((c) => `a photo of ${c.replace("inaiê", "inaiê, a mug,")}`)))).not.toMatch(/captions\. Words/);
  });

  it("warns about all-caps triggers, tag lists, short captions and small images", () => {
    expect(texts(dataset(varied, { trigger: "OHWX" }))).toMatch(/capital letters/);
    expect(texts(dataset(varied, { trigger: "OHWX dog" }))).toMatch(/capital letters/);
    expect(texts(dataset(varied))).not.toMatch(/capital letters/);
    expect(texts(dataset(varied.map(() => "海辺の石垣に座っている女性、曇り空、黄色いレインコート")))).not.toMatch(/very short/);
    expect(texts(dataset(varied.map(() => "1girl, solo, black hair, smile, red skirt, outdoors")))).toMatch(/tag lists/);
    expect(texts(dataset(varied.map(() => "a woman")))).toMatch(/short/);
    expect(texts(dataset(varied, { resolution: 1024 }, 640))).toMatch(/5 images are smaller than 1024/);
  });

  it("gives a clean varied prose dataset no warnings", () => {
    expect(datasetChecks(dataset([...varied, ...varied, ...varied, ...varied])).filter((c) => c.level === "warn")).toEqual([]);
  });
});
