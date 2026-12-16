// Shapes of the labd HTTP API (backend/internal/api).

export type Media = "image" | "video" | "audio" | "mesh" | "scene";
export type JobState = "queued" | "starting" | "running" | "done" | "failed" | "cancelled";

export interface Item {
  id: number;
  job_id: number | null;
  kind?: string;
  origin: "job" | "upload";
  media: Media;
  mime: string;
  size: number;
  width?: number;
  height?: number;
  duration?: number;
  favorite: boolean;
  created: number; // Unix milliseconds
  output: number;
  url: string;
  thumb: string | null;
}

export interface Input {
  field: string;
  position: number;
  item_id?: number;
  source_job?: number;
  source_output: number;
  data?: Record<string, unknown>;
}

export interface Progress {
  step: number;
  total: number;
  stage?: string;
}

export interface Job {
  id: number;
  kind: string;
  worker: string;
  params: Record<string, unknown>;
  state: JobState;
  created: number;
  started: number | null;
  finished: number | null;
  progress?: Progress;
  meta?: Record<string, unknown>;
  error?: string;
  inputs: Input[];
  /** Another user's job in the shared queue: only id, kind, state, times and progress are known. */
  other?: boolean;
}

export interface User {
  id: number;
  name: string;
  admin: boolean;
  disabled: boolean;
  created: number;
}

export interface ApiKey {
  id: number;
  name: string;
  /** The start of the key, to recognize it. */
  prefix: string;
  created: number;
  last_used?: number;
}

export interface InputSpec {
  field: string;
  media: Media[];
  source_kind?: string;
  min: number;
  max: number;
  roles?: string[]; // per-entry roles the worker understands, in order of the usual use
  crop?: string; // name of the param that holds the aspect ("16:9"); entries can then be cropped to it
  prompts?: boolean; // entries can carry boxes and points (segmentation), in source pixels
  draw?: { modes: ("mask" | "annotation")[]; source?: string; on?: string }; // drawing on the first entry (the edit target), or with on: a mask for this slot drawn on the first entry of slot on
}

export interface Kind {
  id: string;
  title: string;
  form: string;
  params: JsonSchema;
  inputs: InputSpec[];
  output: Media | "lora" | "score";
  max_runtime_s: number;
  worker: string;
  enhance?: string;
  prompt_guide?: string;
  available: boolean;
  reason: string | null;
}

export interface JsonSchema {
  type?: string;
  properties?: Record<string, JsonSchema>;
  required?: string[];
  default?: unknown;
  minimum?: number;
  maximum?: number;
  minLength?: number;
  maxLength?: number;
  enum?: unknown[];
  description?: string;
  items?: JsonSchema;
  const?: unknown;
  examples?: unknown[];
  "x-sizes"?: SizePreset[];
  title?: string;
  oneOf?: JsonSchema[];
  maxItems?: number;
  multipleOf?: number;
  allOf?: JsonSchema[];
  if?: JsonSchema;
  then?: JsonSchema;
}

export interface SizePreset {
  label: string;
  width: number;
  height: number;
}

export interface GalleryFilter {
  media?: Media;
  kind?: string;
  origin?: "job" | "upload";
  favorites?: boolean;
  q?: string; // results whose prompt contains this text
}

export interface EnhancerSettings {
  base_url: string;
  model: string;
  has_api_key: boolean;
  local_captions?: boolean;
}

/** The queue: paused ("free the GPU") or not, and the worker on the GPU (null: none). */
export interface SchedulerState {
  paused: boolean;
  worker: string | null;
}

export const ACTIVE: JobState[] = ["queued", "starting", "running"];

export interface TrainingConfig {
  name: string;
  base: "sft" | "base" | "krea2" | "qwen2" | "zimage" | "flux3";
  trigger: string;
  steps: number;
  rank: 4 | 8 | 16 | 32 | 64;
  /** LoRA alpha; omitted or 0 means alpha = rank. Effective scale is alpha / rank. */
  alpha?: number;
  /** Share of steps trained on the trigger alone (0–0.3); omitted means 0. */
  caption_dropout?: number;
  learning_rate: number;
  resolution: 512 | 768 | 1024;
  save_every: number;
  seed: number;
  preview_prompts?: string[];
  preview_steps?: number;
  /** 0 or omitted: model default (MOSS 3, Krea 2 RAW 4.5). */
  preview_cfg?: number;
  /** Checkpoint LoRA strengths, 1–3 values; omitted means [1]. */
  preview_strengths?: number[];
  /** Width:height of preview images; omitted or "" is square. */
  preview_aspect?: "" | "2:3" | "3:2" | "3:4" | "4:3" | "9:16" | "16:9";
}

export interface TrainingPreviewImage {
  prompt: string;
  seed: number;
  url: string;
  sha256: string;
  /** Present when the run sets preview_strengths; otherwise the set's strength applies. */
  lora_strength?: number;
}

export interface TrainingPreview {
  step: number;
  width: number;
  height: number;
  inference_steps: number;
  guidance_scale: number;
  lora_strength: number;
  images: TrainingPreviewImage[];
}

export interface TrainingImageEdit {
  detailed_caption?: string;
  id: string;
  caption: string;
  tags: string[];
}

export interface TrainingImage extends TrainingImageEdit {
  name: string;
  width: number;
  height: number;
  size: number;
  mime: string;
  url: string;
  thumb: string;
}

export type CaptionMode = "short" | "detailed" | "mixed";

export interface TrainingDataset {
  caption_mode?: CaptionMode;
  id: string;
  name: string;
  instructions: string;
  revision: number;
  created: number;
  config: TrainingConfig;
  images: TrainingImage[];
}

export interface TrainingUpdate {
  caption_mode?: CaptionMode;
  revision: number;
  name: string;
  instructions: string;
  config: TrainingConfig;
  images: TrainingImageEdit[];
}

export interface CaptionSuggestion {
  revision: number;
  images: TrainingImageEdit[];
  model: string;
  rules_sha256: string;
}

export interface ConfigSuggestion {
  revision: number;
  config: TrainingConfig;
  notes: string;
  model: string;
  rules_sha256: string;
}

/** Client-only candidate; never a dataset until explicitly applied and saved. */
export interface TrainingProposal extends ConfigSuggestion {
  captionsOnly?: boolean;
  images: TrainingImageEdit[];
  /** The images that wait for Use or Dismiss. Set when the proposal arrives, so edits to a proposed text keep it open. */
  waiting?: string[];
}

export interface TrainingCheckpoint {
  step: number;
  sha256: string;
  size: number;
  lora: TrainedLora | null;
}

export interface TrainedLora {
  nickname?: string;
  step?: number;
  id: string;
  job_id: number;
  name: string;
  base: TrainingConfig["base"];
  trigger: string;
  size: number;
  sha256: string;
  created: number;
  url: string;
  config: TrainingConfig;
  dataset: string;
}

export interface TrainedLoraSelection {
  id: string;
  strength: number;
}
