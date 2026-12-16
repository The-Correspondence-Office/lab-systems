import { describe, expect, it } from "vitest";
import { trainingCaptions, batches, candidateImages, initialEditor, isDirty, previewSize, proposedImages, reduceEditor, saveBody, uploadPlan, validateConfig, validateDataset } from "./training-state";
import type { TrainingDataset, TrainingProposal } from "./types";

const config = { name: "Portraits", base: "sft" as const, trigger: "person", steps: 1000, rank: 16 as const,
  learning_rate: 0.0001, resolution: 768 as const, save_every: 250, seed: 42 };
export const dataset = (): TrainingDataset => ({ id: "d", name: "Portraits", instructions: "Faithful", revision: 2,
  created: 1, config: { ...config }, images: ["a", "b"].map((id) => ({ id, name: `${id}.png`, caption: "old", tags: [],
    width: 768, height: 768, size: 10, mime: "image/png", url: `/image/${id}`, thumb: `/thumb/${id}` })) });
const opened = () => reduceEditor(initialEditor(), { type: "open", dataset: dataset() });
const started = () => reduceEditor(opened(), { type: "begin" });
const proposal = (): TrainingProposal => ({ revision: 2, images: [{ id: "a", caption: "new", tags: ["portrait"] },
  { id: "b", caption: "old", tags: [] }], config: { ...config, steps: 500 }, notes: "Short run", model: "vision", rules_sha256: "rules" });

describe("training editor reducer", () => {
  it("keeps proposals separate, applies only on request, and still requires Save", () => {
    const start = started();
    const received = reduceEditor(start, { type: "proposal", token: start.token, proposal: proposal() });
    expect(received.draft).toEqual(dataset());
    expect(received.proposal?.images[0].caption).toBe("new");
    const edited = reduceEditor(received, { type: "editProposal", proposal: { ...proposal(), config: { ...config, steps: 400 } } });
    const applied = reduceEditor(edited, { type: "apply" });
    expect(applied.draft?.images[0].caption).toBe("new");
    expect(applied.draft?.config.steps).toBe(400);
    expect(applied.saved).toEqual(dataset());
    expect(applied.proposal).toBeNull();
    expect(applied.pending).toBeNull(); // never queues/saves as a reducer side effect
  });

  it("takes or dismisses one proposed caption and keeps the rest of the proposal", () => {
    const start = started();
    const both = { ...proposal(), images: [proposal().images[0], { id: "b", caption: "other", tags: [] }] };
    const received = reduceEditor(start, { type: "proposal", token: start.token, proposal: both });
    expect(proposedImages(reduceEditor(start, { type: "proposal", token: start.token, proposal: proposal() }))).toEqual(["a"]); // "b" has no change
    expect(proposedImages(received)).toEqual(["a", "b"]);
    const used = reduceEditor(received, { type: "resolveImage", id: "a", accept: true });
    expect(used.draft!.images[0]).toMatchObject({ caption: "new", tags: ["portrait"] });
    expect(used.draft!.config).toEqual(dataset().config);
    expect(proposedImages(used)).toEqual(["b"]);
    // An edit that makes the proposed text equal to the draft does not close the decision.
    const edited = reduceEditor(used, { type: "editProposal", proposal: { ...used.proposal!, images: used.proposal!.images.map((i) => i.id === "b" ? { ...dataset().images[1] } : i) } });
    expect(proposedImages(edited)).toEqual(["b"]);
    const dismissed = reduceEditor(used, { type: "resolveImage", id: "b", accept: false });
    expect(dismissed.draft!.images[1]).toEqual(dataset().images[1]);
    expect(proposedImages(dismissed)).toEqual([]);
    expect(dismissed.proposal?.config).toEqual(proposal().config); // the settings still wait for Apply or Discard
    expect(isDirty(dismissed)).toBe(true);
  });

  it.each(["edit", "switch", "cancel", "new request"])("ignores stale proposals after %s", (reason) => {
    const start = started();
    const next = reason === "edit" ? reduceEditor(start, { type: "edit", draft: { ...dataset(), instructions: "changed" } })
      : reason === "switch" ? reduceEditor(start, { type: "open", dataset: { ...dataset(), id: "other" } })
      : reason === "cancel" ? reduceEditor(start, { type: "cancel" })
      : reduceEditor(start, { type: "begin" });
    expect(reduceEditor(next, { type: "proposal", token: start.token, proposal: proposal() })).toBe(next);
    expect(reduceEditor(next, { type: "stored", token: start.token, dataset: { ...dataset(), revision: 3 } })).toBe(next);
  });

  it("rejects mismatched revisions, image sets and dataset identities", () => {
    const start = started();
    for (const p of [{ ...proposal(), revision: 1 }, { ...proposal(), images: [] },
      { ...proposal(), images: [proposal().images[0], proposal().images[0]] }]) {
      expect(reduceEditor(start, { type: "proposal", token: start.token, proposal: p })).toBe(start);
    }
    expect(reduceEditor(start, { type: "stored", token: start.token, dataset: { ...dataset(), id: "other" } })).toBe(start);
    expect(reduceEditor(start, { type: "stored", token: start.token, dataset: { ...dataset(), revision: 1 } })).toBe(start);
  });

  it("saves the full revision/config/image edit set, never image metadata", () => {
    expect(saveBody(dataset())).toEqual({ revision: 2, name: "Portraits", instructions: "Faithful", config,
      images: [{ id: "a", caption: "old", tags: [] }, { id: "b", caption: "old", tags: [] }] });
    const start = started();
    const stored = { ...dataset(), revision: 3 };
    const state = reduceEditor(start, { type: "stored", token: start.token, dataset: stored });
    expect(state.saved).toEqual(stored);
    expect(state.draft).toEqual(stored);
    expect(state.pending).toBeNull();
  });

  it("normalizes blank/duplicate organizational tags only for the saved payload", () => {
    const d = dataset();
    d.images[0].tags = [" cat ", "", "cat", "portrait", "  "];
    expect(saveBody(d).images[0].tags).toEqual(["cat", "portrait"]);
    expect(d.images[0].tags).toEqual([" cat ", "", "cat", "portrait", "  "]);
  });

  it("overlays sidecars on the draft only, not the server's saved image captions", () => {
    const start = started();
    const saved = { ...dataset(), revision: 4 };
    const draft = { ...saved, images: saved.images.map((i) => ({ ...i, caption: "sidecar" })) };
    const state = reduceEditor(start, { type: "stored", token: start.token, dataset: saved, draft });
    expect(state.saved?.images[0].caption).toBe("old");
    expect(state.draft?.images[0].caption).toBe("sidecar");
  });
});

describe("caption candidates and uploads", () => {
  it("batches at most eight IDs, preserves order, and merges selected proposals into ALL candidate IDs", () => {
    expect(batches(Array.from({ length: 19 }, (_, i) => String(i))).map((b) => b.length)).toEqual([8, 8, 3]);
    expect(candidateImages(dataset().images, [{ id: "a", caption: "cat", tags: ["animal"] }], ["a"]))
      .toEqual([{ id: "a", caption: "cat", tags: ["animal"] }, { id: "b", caption: "old", tags: [] }]);
    expect(() => candidateImages(dataset().images, [], ["a"])).toThrow();
    expect(() => candidateImages(dataset().images, [{ id: "b", caption: "x", tags: [] }], ["a"])).toThrow();
    expect(() => candidateImages(dataset().images, [proposal().images[0], proposal().images[0]], ["a"])).toThrow();
  });

  it("pairs basename captions locally, reports unsupported/orphan/ambiguous files, and never unzips", () => {
    const file = (name: string, type = "") => new File(["data"], name, { type });
    const image = file("cat.PNG", "image/png");
    const txt = file("cat.txt", "text/plain");
    const plan = uploadPlan([image, txt, file("dogs.zip"), file("orphan.txt")]);
    expect(plan.uploads).toEqual([{ image, caption: txt }]);
    expect(plan.errors.join(" ")).toMatch(/dogs.zip/);
    expect(plan.errors.join(" ")).toMatch(/orphan.txt/);
    expect(uploadPlan([file("x.png"), file("x.webp"), file("x.txt")]).errors.join(" ")).toMatch(/ambiguous/i);
    expect(uploadPlan([file("same.png"), file("same.txt"), file("same.TXT")]).errors.join(" ")).toMatch(/ambiguous/i);
  });
});

describe("manual training validation", () => {
  it("accepts all exact config keys and Unicode character limits", () => {
    expect(validateDataset(dataset())).toEqual([]);
    const d = dataset();
    d.images[0].caption = "猫".repeat(2000);
    expect(validateDataset(d)).toEqual([]);
    d.images[0].caption += "猫";
    expect(validateDataset(d).join(" ")).toMatch(/caption/i);
  });

  it.each([
    ["steps", 0], ["steps", 20001], ["steps", 1.5], ["rank", 12], ["resolution", 640],
    ["learning_rate", NaN], ["learning_rate", Infinity], ["learning_rate", 0.01],
    ["save_every", 1001], ["seed", -1], ["seed", 2147483648], ["base", "moody"], ["trigger", "two\nlines"],
    ["path", "/tmp/train"],
  ])("rejects invalid %s=%s", (key, value) => {
    const d = dataset();
    Object.assign(d.config, { [key]: value });
    expect(validateDataset(d).length).toBeGreaterThan(0);
  });
});

describe("checkpoint preview configuration", () => {
  it("keeps legacy configs usable and accepts disabled/default inference settings", () => {
    for (const fields of [{}, { preview_prompts: [] }, { preview_steps: 0 },
      { preview_prompts: ["a familiar scene\nwith details\tand a new angle"], preview_steps: 1 },
      { preview_prompts: ["😀".repeat(2000)], preview_steps: 100 }]) {
      expect(validateConfig({ ...config, ...fields })).toEqual([]);
    }
  });

  it.each([
    { preview_prompts: [" "] }, { preview_prompts: ["ok", "\t\r\n"] },
    { preview_prompts: Array(5).fill("scene") }, { preview_prompts: ["😀".repeat(2001)] },
    { preview_prompts: ["bad\u0000text"] }, { preview_prompts: ["bad\u007ftext"] },
    { preview_prompts: ["bad\u0085text"] }, { preview_prompts: ["bad\ud800text"] },
    { preview_prompts: [2] }, { preview_prompts: "scene" }, { preview_prompts: null },
    { preview_steps: -1 }, { preview_steps: 101 }, { preview_steps: 1.5 }, { preview_steps: NaN },
    { preview_steps: null },
  ])("rejects invalid preview settings %j", (fields) => {
    expect(validateConfig({ ...config, ...fields } as never).join(" ")).toMatch(/preview/i);
  });

  it("bounds completed checkpoints only when previews are enabled, including the final partial interval", () => {
    expect(validateConfig({ ...config, steps: 1001, save_every: 10 })).toEqual([]);
    expect(validateConfig({ ...config, steps: 1001, save_every: 10, preview_prompts: [] })).toEqual([]);
    expect(validateConfig({ ...config, steps: 1000, save_every: 10, preview_prompts: ["scene"] })).toEqual([]);
    expect(validateConfig({ ...config, steps: 1001, save_every: 10, preview_prompts: ["scene"] }).join(" ")).toMatch(/100/);
  });

  it("saves preview settings unchanged with the revision for queue snapshots", () => {
    const d = dataset();
    d.config = { ...d.config, preview_prompts: ["private\nscene"], preview_steps: 30 };
    expect(saveBody(d).config).toEqual(d.config);
  });
});

describe("LoRA alpha", () => {
  it.each([{}, { alpha: 0 }, { alpha: 1 }, { alpha: 128 }])("accepts %j", (fields) => {
    expect(validateConfig({ ...config, ...fields })).toEqual([]);
  });
  it.each([{ alpha: -1 }, { alpha: 129 }, { alpha: 1.5 }, { alpha: NaN }, { alpha: null }])("rejects %j", (fields) => {
    expect(validateConfig({ ...config, ...fields } as never).join(" ")).toMatch(/alpha/i);
  });
});

describe("caption dropout", () => {
  it.each([{}, { caption_dropout: 0 }, { caption_dropout: 0.05 }, { caption_dropout: 0.3 }])("accepts %j", (fields) => {
    expect(validateConfig({ ...config, ...fields })).toEqual([]);
  });
  it.each([{ caption_dropout: -0.1 }, { caption_dropout: 0.31 }, { caption_dropout: NaN }, { caption_dropout: null }])("rejects %j", (fields) => {
    expect(validateConfig({ ...config, ...fields } as never).join(" ")).toMatch(/caption dropout/i);
  });
});

describe("preview fidelity", () => {
  const on = { ...config, preview_prompts: ["a"] };
  it.each([{ preview_cfg: 0 }, { preview_cfg: 10 }, { preview_strengths: [1, 1.4] }, { preview_strengths: [0.5, 1, 2] },
    { preview_aspect: "3:4" as const }, { preview_aspect: "" as const }, { preview_strengths: [1, 1.4], steps: 100, save_every: 2 }])("accepts %j", (fields) => {
    expect(validateConfig({ ...on, ...fields })).toEqual([]);
  });
  it.each([{ preview_cfg: 0.5 }, { preview_cfg: 11 }, { preview_strengths: [0] }, { preview_strengths: [1, 1] },
    { preview_strengths: [0.5, 1, 1.5, 2] }, { preview_aspect: "1:1" }, { preview_strengths: [1, 1.4], steps: 101, save_every: 1 }])("rejects %j", (fields) => {
    expect(validateConfig({ ...on, ...fields } as never).length).toBeGreaterThan(0);
  });
  it("sizes tiles like the backend and worker", () => {
    expect([["", 1024], ["3:4", 1024], ["9:16", 1024], ["2:3", 1024], ["16:9", 512]].map(([preview_aspect, resolution]) =>
      previewSize({ ...config, preview_aspect, resolution } as never))).toEqual([[1024, 1024], [880, 1184], [768, 1360], [832, 1248], [688, 384]]);
  });
});

it("alternates complete pairs only and uses a lone caption in any mode", () => {
  const d = dataset();
  d.caption_mode = "mixed";
  d.images = ["first", " ", "third", "last"].map((detailed_caption, i) => ({ ...d.images[0], id: String(i), caption: i === 3 ? "" : "short", detailed_caption }));
  expect(trainingCaptions(d).map(c => c.text)).toEqual(["short", "short", "third", "last"]);
  d.caption_mode = "detailed";
  expect(trainingCaptions(d).map(c => c.text)).toEqual(["first", "short", "third", "last"]);
  d.images[0].detailed_caption = "猫".repeat(2001);
  expect(validateDataset(d).join(" ")).toMatch(/detailed caption/i);
});

it("blocks switching masked datasets to unsupported trainers", () => {
  const d = dataset();
  Object.assign(d.images[0], { mask: { sha256: "abc", size: 15 } });
  expect(validateDataset(d)).toEqual([]);
  d.config.base = "flux3";
  expect(validateDataset(d).join()).toContain("MOSS");
});
