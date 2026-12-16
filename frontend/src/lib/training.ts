import type { Job, TrainingCheckpoint, CaptionSuggestion, ConfigSuggestion, TrainedLora, TrainingDataset, TrainingImageEdit, TrainingPreview, TrainingUpdate } from "./types";

type Call = <T>(method: string, path: string, body?: unknown, signal?: AbortSignal) => Promise<T>;
const root = "/api/training";
const datasetPath = (id: string) => `${root}/datasets/${encodeURIComponent(id)}`;

/** Training has its own endpoints, but uses the same transport/errors and GPU scheduler. */
export class TrainingApi {
  constructor(private call: Call) {}
  datasets = (signal?: AbortSignal) => this.call<{ datasets: TrainingDataset[] }>("GET", `${root}/datasets`, undefined, signal).then((r) => r.datasets);
  create = (name: string, signal?: AbortSignal) => this.call<TrainingDataset>("POST", `${root}/datasets`, { name }, signal);
  dataset = (id: string, signal?: AbortSignal) => this.call<TrainingDataset>("GET", datasetPath(id), undefined, signal);
  save = (id: string, body: TrainingUpdate, signal?: AbortSignal) => this.call<TrainingDataset>("PUT", datasetPath(id), body, signal);
  remove = (id: string, signal?: AbortSignal) => this.call("DELETE", datasetPath(id), undefined, signal);
  upload = (id: string, image: Blob, name: string, signal?: AbortSignal) =>
    this.call<TrainingDataset>("POST", `${datasetPath(id)}/images?${new URLSearchParams({ name })}`, image, signal);
  mask = (id: string, image: string, revision: number, png: Blob | null, signal?: AbortSignal) =>
    this.call<TrainingDataset>(png ? "PUT" : "DELETE", `${datasetPath(id)}/images/${encodeURIComponent(image)}/mask?revision=${revision}`, png ?? undefined, signal);
  removeImage = (id: string, image: string, revision: number, signal?: AbortSignal) =>
    this.call<TrainingDataset>("DELETE", `${datasetPath(id)}/images/${encodeURIComponent(image)}?revision=${revision}`, undefined, signal);
  train = (id: string, revision: number, signal?: AbortSignal) =>
    this.call<{ id: number }>("POST", `${datasetPath(id)}/train`, { revision }, signal).then((r) => r.id);
  /** Continues a run from its latest checkpoint; steps above the run's own continue a finished run further. */
  resume = (job: number, signal?: AbortSignal, steps?: number) =>
    this.call<{ id: number }>("POST", `${root}/runs/${job}/resume`, steps === undefined ? undefined : { steps }, signal).then((r) => r.id);
  runs = (before?: number, signal?: AbortSignal) =>
    this.call<{ runs: Job[]; next_before?: number }>("GET", `${root}/runs${before === undefined ? "" : `?before=${before}`}`, undefined, signal);
  checkpoints = (job: number, signal?: AbortSignal) =>
    this.call<{ checkpoints: TrainingCheckpoint[] }>("GET", `${root}/runs/${job}/checkpoints`, undefined, signal).then((r) => r.checkpoints);
  nameCheckpoint = (job: number, step: number, nickname: string, signal?: AbortSignal) =>
    this.call<TrainedLora>("PUT", `${root}/runs/${job}/checkpoints/${step}`, { nickname }, signal);
  previews = (job: number, signal?: AbortSignal) =>
    this.call<{ previews: TrainingPreview[] }>("GET", `${root}/runs/${job}/previews`, undefined, signal).then((r) => r.previews);
  loras = (signal?: AbortSignal) => this.call<{ loras: TrainedLora[] }>("GET", `${root}/loras`, undefined, signal).then((r) => r.loras);
  download = (id: string) => `${root}/loras/${encodeURIComponent(id)}/download`;
  suggest = (id: string, body: { revision: number; instructions: string; image_ids: string[]; provider?: "local" | "remote" }, signal?: AbortSignal) =>
    this.call<CaptionSuggestion>("POST", `${datasetPath(id)}/suggest`, body, signal);
  configure = (id: string, body: { revision: number; instructions: string; images: TrainingImageEdit[] }, signal?: AbortSignal) =>
    this.call<ConfigSuggestion>("POST", `${datasetPath(id)}/configure`, body, signal);
}
