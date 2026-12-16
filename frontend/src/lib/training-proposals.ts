import { batches, candidateImages, imageEdits, trainingCaptions, validateConfig } from "./training-state";
import type { TrainingApi } from "./training";
import type { TrainingConfig, TrainingDataset, TrainingProposal } from "./types";

/** Settings the LLM never sees or proposes. The backend keeps the same list in withHumanFields. */
const HUMAN_FIELDS = ["alpha", "caption_dropout", "preview_prompts", "preview_steps", "preview_cfg", "preview_strengths", "preview_aspect"] as const;

export interface ProposalProgress { phase: "captions" | "config"; completed: number; total: number }

/** Nonmutating pipeline: no PUT, gallery media or queue endpoint is reachable here. */
export async function proposeTraining(api: TrainingApi, dataset: TrainingDataset, ids: string[], signal: AbortSignal,
  progress: (p: ProposalProgress) => void, isCurrent: () => boolean, local = false): Promise<TrainingProposal> {
  const check = (revision = dataset.revision) => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new DOMException("The training draft changed.", "AbortError");
    if (revision !== dataset.revision) throw new Error("Dataset revision changed. Proposal discarded; reload before trying again.");
  };
  check();
  if (new Set(ids).size !== ids.length || ids.some((id) => !dataset.images.some((i) => i.id === id))) throw new Error("Select valid dataset images.");
  const groups = batches(ids);
  let source: { model: string; rules_sha256: string } | undefined;
  let images = imageEdits(dataset.images);
  if (groups.length) progress({ phase: "captions", completed: 0, total: groups.length });
  for (const [index, image_ids] of groups.entries()) {
    check();
    const answer = await api.suggest(dataset.id, { revision: dataset.revision, instructions: dataset.instructions, image_ids, ...(local && { provider: "local" }) }, signal);
    check(answer.revision);
    source = { model: answer.model, rules_sha256: answer.rules_sha256 };
    images = candidateImages(images, answer.images, image_ids);
    progress({ phase: "captions", completed: index + 1, total: groups.length });
  }
  check();
  if (local) {
    if (!source) throw new Error("Select images for local captions.");
    return { ...source, revision: dataset.revision, images, config: dataset.config, notes: "", captionsOnly: true };
  }
  progress({ phase: "config", completed: 0, total: 1 });
  const captions = trainingCaptions({ ...dataset, images: dataset.images.map((im, i) => ({ ...im, ...images[i] })) });
  const selected = images.map((im, i) => ({ ...im, caption: captions[i].text }));
  const answer = await api.configure(dataset.id, { revision: dataset.revision, instructions: dataset.instructions, images: selected }, signal);
  check(answer.revision);
  // Human-owned settings are not part of the LLM protocol: keep the saved ones, ignore any returned values.
  const training = Object.fromEntries(Object.entries(answer.config).filter(([k]) => !(HUMAN_FIELDS as readonly string[]).includes(k)));
  const kept = Object.fromEntries(HUMAN_FIELDS.filter((k) => dataset.config[k] !== undefined).map((k) => [k, structuredClone(dataset.config[k])]));
  const config = { ...training, ...kept } as TrainingConfig;
  const errors = validateConfig(config);
  if (errors.length) throw new Error(`Invalid config proposal: ${errors.join(" ")}`);
  if (answer.config.name !== dataset.config.name || answer.config.base !== dataset.config.base
    || (dataset.config.trigger && answer.config.trigger !== dataset.config.trigger)) throw new Error("Config proposal changed the selected name, base or explicit trigger.");
  return { ...answer, config, images };
}
