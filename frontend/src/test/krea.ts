import type { Kind, TrainedLora } from "../lib/types";

/** Focused fixture for the official Krea worker manifest. */
export const kreaKind = (): Kind => ({ id: "krea.t2i", title: "Krea 2", worker: "krea", form: "krea", output: "image", available: true,
  reason: null, max_runtime_s: 900, inputs: [], params: { properties: {
    prompt: { type: "string", default: "" },
    model: { enum: ["dark-beast-3", "redmix-3", "krea2-raw", "krea2-turbo"], default: "dark-beast-3" },
    steps: { type: "integer", minimum: 1, maximum: 100, default: 8 }, cfg: { type: "number", minimum: 0, maximum: 20, default: 1 },
    seed: { type: "integer", default: -1 }, width: { type: "integer", default: 1024 }, height: { type: "integer", default: 1024 },
    loras: { type: "array", default: [], items: { properties: { id: { oneOf: [{ const: "style", title: "Style" }] }, strength: { type: "number" } } } },
    sda: { type: "number", minimum: 0, maximum: 3, default: 0 },
    trained_loras: { type: "array", default: [], maxItems: 4, items: { properties: { id: { type: "string", oneOf: [] }, strength: { type: "number", minimum: 0, maximum: 3 } } } },
  }, allOf: [
    { if: { properties: { model: { const: "krea2-raw" } }, required: ["model"] }, then: { properties: { steps: { default: 52 }, cfg: { default: 4.5 } } } },
    { if: { properties: { model: { const: "krea2-turbo" } }, required: ["model"] }, then: { properties: { steps: { default: 8 }, cfg: { default: 1 } } } },
  ] } });
export const kreaLora = (): TrainedLora => ({ id: "krea-managed", name: "Krea study", nickname: "Early Krea", step: 250, job_id: 10,
  base: "krea2", config: { name: "Krea study", base: "krea2", trigger: "subject", steps: 1000, rank: 16, resolution: 768,
    learning_rate: 0.0001, seed: 42, save_every: 250 }, trigger: "subject", dataset: "k", size: 10, sha256: "hash", created: 1, url: "/adapter" });
