import type { TrainingConfig } from "./types";

/** Training always uses original checkpoints, never Turbo/community variants. */
export const TRAINING_MODELS = {
  sft: { label: "MOSS SFT", kind: "moss.train", generation: ["moss.t2i"], previewSteps: 50, previewCfg: 3 },
  base: { label: "MOSS Base", kind: "moss.train", generation: ["moss.t2i"], previewSteps: 50, previewCfg: 3 },
  krea2: { label: "Krea2 RAW", kind: "krea.train", generation: ["krea.t2i"], previewSteps: 52, previewCfg: 4.5 },
  qwen2: { label: "Qwen-Image 2.1", kind: "qwen.train", generation: ["qwen.t2i", "qwen.edit"], previewSteps: 40, previewCfg: 1 },
  zimage: { label: "Z-Image Turbo", kind: "zimage.train", generation: ["zimage.t2i"], previewSteps: 8, previewCfg: 1 },
  flux3: { label: "FLUX.3 Klein", kind: "flux3.train", generation: ["flux3.t2i", "flux3.edit"], previewSteps: 50, previewCfg: 3.5 },
} as const satisfies Record<TrainingConfig["base"], { label: string; kind: string; generation: readonly string[]; previewSteps: number; previewCfg: number }>;
export const isTrainingKind = (kind: string) => Object.values(TRAINING_MODELS).some((model) => model.kind === kind);
