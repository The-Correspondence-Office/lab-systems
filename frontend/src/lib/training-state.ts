import { TRAINING_MODELS } from "./training-models";
import type { TrainingConfig, TrainingDataset, TrainingImageEdit, TrainingProposal, TrainingUpdate } from "./types";

export interface TrainingEditor {
  draft: TrainingDataset | null;
  saved: TrainingDataset | null;
  token: number;
  pending: { token: number; id: string; revision: number } | null;
  proposal: TrainingProposal | null;
}
export const initialEditor = (): TrainingEditor => ({ draft: null, saved: null, token: 0, pending: null, proposal: null });

type Action = { type: "open"; dataset: TrainingDataset | null }
  | { type: "edit"; draft: TrainingDataset }
  | { type: "begin" } | { type: "cancel" } | { type: "apply" }
  | { type: "stored"; token: number; dataset: TrainingDataset; draft?: TrainingDataset }
  | { type: "proposal"; token: number; proposal: TrainingProposal }
  | { type: "editProposal"; proposal: TrainingProposal }
  | { type: "resolveImage"; id: string; accept: boolean };

export const currentRequest = (s: TrainingEditor, token: number, revision = s.draft?.revision) =>
  !!s.pending && s.pending.token === token && s.token === token && s.pending.id === s.draft?.id && s.pending.revision === revision;
const sameIDs = (a: { id: string }[], b: { id: string }[]) => a.length === b.length
  && new Set(a.map((i) => i.id)).size === a.length && a.every((i) => b.some((j) => i.id === j.id));

/** Pure editor transitions. Tokens are invalidated by edits, switching, cancellation and newer requests. */
export function reduceEditor(s: TrainingEditor, a: Action): TrainingEditor {
  switch (a.type) {
    case "open": return { ...initialEditor(), token: s.token + 1, saved: a.dataset, draft: a.dataset };
    case "cancel": return { ...s, token: s.token + 1, pending: null, proposal: null };
    case "edit": return { ...s, token: s.token + 1, pending: null, proposal: null, draft: a.draft };
    case "begin": return { ...s, token: s.token + 1, proposal: null,
      pending: s.draft ? { token: s.token + 1, id: s.draft.id, revision: s.draft.revision } : null };
    case "stored":
      if (!currentRequest(s, a.token) || a.dataset.id !== s.draft?.id || a.dataset.revision < s.draft.revision) return s;
      return { ...s, pending: null, proposal: null, saved: a.dataset, draft: a.draft ?? a.dataset };
    case "proposal":
      if (!currentRequest(s, a.token, a.proposal.revision) || !sameIDs(a.proposal.images, s.draft!.images)) return s;
      return { ...s, pending: null, proposal: { ...a.proposal, waiting: changedImages(s.draft!, a.proposal) } };
    case "editProposal": return s.proposal ? { ...s, proposal: a.proposal } : s;
    case "resolveImage": {
      // One image leaves the proposal: the draft takes its text (accept) or the proposal takes the draft's (dismiss).
      const current = s.draft?.images.find((i) => i.id === a.id);
      const proposed = s.proposal?.images.find((i) => i.id === a.id);
      if (!s.draft || !s.proposal || !current || !proposed) return s;
      const { id, caption, tags } = a.accept ? proposed : current;
      const waiting = s.proposal.waiting?.filter((w) => w !== id);
      return { ...s,
        draft: a.accept ? { ...s.draft, images: s.draft.images.map((i) => i.id === id ? { ...i, caption, tags } : i) } : s.draft,
        proposal: s.proposal.captionsOnly && !waiting?.length ? null : { ...s.proposal, waiting,
          images: s.proposal.images.map((i) => i.id === id ? { id, caption, tags } : i) } };
    }
    case "apply": {
      if (!s.draft || !s.proposal || s.proposal.revision !== s.draft.revision || !sameIDs(s.proposal.images, s.draft.images)) return s;
      return { ...s, token: s.token + 1, pending: null, proposal: null, draft: { ...s.draft,
        config: { ...s.proposal.config }, images: s.draft.images.map((i) => ({ ...i, ...s.proposal!.images.find((p) => p.id === i.id)! })) } };
    }
  }
}

export const cleanTags = (tags: string[]) => [...new Set(tags.map((t) => t.trim()).filter(Boolean))];
// The assistant edits only the original short captions and tags.
const shortEdit = ({ id, caption, tags }: TrainingImageEdit) => ({ id, caption, tags: cleanTags(tags) });
export const imageEdits = (images: TrainingImageEdit[]): TrainingImageEdit[] => images.map(shortEdit);
export const saveBody = (d: TrainingDataset): TrainingUpdate => ({ revision: d.revision, name: d.name,
  instructions: d.instructions, config: { ...d.config }, caption_mode: d.caption_mode,
  images: d.images.map(i => ({ ...shortEdit(i), detailed_caption: i.detailed_caption })) });
/** The images whose proposed caption or tags differ from the draft. */
function changedImages(draft: TrainingDataset, proposal: TrainingProposal): string[] {
  const text = (i?: TrainingImageEdit) => JSON.stringify(i && [i.caption, cleanTags(i.tags)]);
  return draft.images.filter((i) => text(i) !== text(proposal.images.find((p) => p.id === i.id))).map((i) => i.id);
}
/** The images that wait for a decision on their proposed caption. */
export const proposedImages = (s: TrainingEditor): string[] => s.proposal?.waiting ?? [];
/** Match Store.Snapshot: single captions do not advance the alternation. */
export function trainingCaptions(d: TrainingDataset) {
  let nextDetailed = false;
  return d.images.map(({ caption, detailed_caption: detail }) => {
    if (!detail?.trim()) return { text: caption, detailed: false };
    if (!caption.trim()) return { text: detail, detailed: true };
    const detailed = d.caption_mode === "detailed" || (d.caption_mode === "mixed" && nextDetailed);
    nextDetailed = !nextDetailed;
    return { text: detailed ? detail : caption, detailed };
  });
}

export const missingCaption = (i: TrainingImageEdit) => !i.caption.trim() && !i.detailed_caption?.trim();
export const withoutCaption = (images: TrainingImageEdit[]) => images.filter(missingCaption).length;
export const isDirty = (s: TrainingEditor) => JSON.stringify(s.draft && saveBody(s.draft)) !== JSON.stringify(s.saved && saveBody(s.saved));
export const batches = (ids: string[]): string[][] => Array.from({ length: Math.ceil(ids.length / 8) }, (_, i) => ids.slice(i * 8, i * 8 + 8));

/** A response must cover exactly the requested batch, before merging into the complete candidate set. */
export function candidateImages(current: TrainingImageEdit[], proposed: TrainingImageEdit[], requested: string[]): TrainingImageEdit[] {
  if (!sameIDs(proposed, requested.map((id) => ({ id }))) || requested.some((id) => !current.some((i) => i.id === id))) {
    throw new Error("Caption proposal did not match the requested image IDs.");
  }
  return imageEdits(current.map((i) => proposed.find((p) => p.id === i.id) ?? i));
}

const length = (s: string) => Array.from(s).length;
export const CONFIG_NUMBERS = [
  { key: "steps", label: "Steps", min: 1, max: 20000, step: 1 },
  { key: "learning_rate", label: "Learning rate", min: 0.000001, max: 0.001, step: "any" },
  { key: "save_every", label: "Save every", min: 1, max: 1000, step: 1 },
  { key: "seed", label: "Seed", min: 0, max: 2147483647, step: 1 },
] as const;

export function validateConfig(c: TrainingConfig): string[] {
  const errors: string[] = [];
  const keys = ["name", "base", "trigger", "steps", "rank", "learning_rate", "resolution", "save_every", "seed", "alpha", "caption_dropout", "preview_prompts", "preview_steps", "preview_cfg", "preview_strengths", "preview_aspect"];
  if (Object.keys(c).some((k) => !keys.includes(k))) errors.push("Unknown config field.");
  if (typeof c.name !== "string" || !c.name.trim() || length(c.name) > 80) errors.push("Training name must be 1–80 characters.");
  if (!Object.hasOwn(TRAINING_MODELS, c.base)) errors.push("Choose a base model from the list.");
  if (typeof c.trigger !== "string" || length(c.trigger) > 80 || /[\r\n]/.test(c.trigger)) errors.push("Trigger must be a single line, up to 80 characters.");
  for (const f of CONFIG_NUMBERS) {
    const n = c[f.key];
    if (!Number.isFinite(n) || n < f.min || n > f.max || (f.step === 1 && !Number.isInteger(n))) errors.push(`${f.label} must be ${f.min}–${f.max}${f.step === 1 ? " (integer)" : ""}.`);
  }
  if (![4, 8, 16, 32, 64].includes(c.rank)) errors.push("Rank must be 4, 8, 16, 32 or 64.");
  if (c.alpha !== undefined && (!Number.isInteger(c.alpha) || c.alpha < 0 || c.alpha > 128)) {
    errors.push("Alpha must be 0 (same as rank) or 1–128 (integer).");
  }
  if (c.caption_dropout !== undefined && !(typeof c.caption_dropout === "number" && c.caption_dropout >= 0 && c.caption_dropout <= 0.3)) {
    errors.push("Caption dropout must be 0–0.3.");
  }
  if (![512, 768, 1024].includes(c.resolution)) errors.push("Resolution must be 512, 768 or 1024.");
  if (c.preview_prompts !== undefined) {
    if (!Array.isArray(c.preview_prompts) || c.preview_prompts.length > 4 || c.preview_prompts.some((p) =>
      typeof p !== "string" || !p.trim() || length(p) > 2000 || /[\p{Cs}\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]/u.test(p))) {
      errors.push("Preview prompts: use at most 4 nonblank prompts, each up to 2000 Unicode characters without invalid controls.");
    }
    if (Array.isArray(c.preview_prompts) && c.preview_prompts.length && Math.ceil(c.steps / c.save_every) * (c.preview_strengths?.length || 1) > 100) {
      errors.push("Previews allow at most 100 checkpoints × strengths. Increase Save every, reduce Steps or use fewer strengths.");
    }
  }
  if (c.preview_steps !== undefined && (!Number.isInteger(c.preview_steps) || c.preview_steps < 0 || c.preview_steps > 100)) {
    errors.push("Preview inference steps must be 0 (model default) or 1–100 (integer).");
  }
  if (c.preview_cfg !== undefined && !(c.preview_cfg === 0 || (c.preview_cfg >= 1 && c.preview_cfg <= 10))) {
    errors.push("Preview CFG must be 0 (model default) or 1–10.");
  }
  const strengths = c.preview_strengths;
  if (strengths !== undefined && (!Array.isArray(strengths) || strengths.length > 3
    || strengths.some((s, i) => typeof s !== "number" || !(s >= 0.1 && s <= 2) || strengths.indexOf(s) !== i))) {
    errors.push("Preview strengths: up to 3 different values of 0.1–2.");
  }
  if (c.preview_aspect !== undefined && c.preview_aspect !== "" && !Object.hasOwn(PREVIEW_ASPECTS, c.preview_aspect)) {
    errors.push("Preview aspect must be square or one of 2:3, 3:2, 3:4, 4:3, 9:16, 16:9.");
  }
  return errors;
}

/** Width:height ratios for preview tiles; "" is square. */
export const PREVIEW_ASPECTS = { "2:3": [2, 3], "3:2": [3, 2], "3:4": [3, 4], "4:3": [4, 3], "9:16": [9, 16], "16:9": [16, 9] } as const;
/** About resolution² pixels, sides multiples of 16. Same formula as the backend's PreviewSize and the worker. */
export function previewSize(c: TrainingConfig): [number, number] {
  const ratio = c.preview_aspect ? PREVIEW_ASPECTS[c.preview_aspect] : undefined;
  if (!ratio) return [c.resolution, c.resolution];
  const side = (r: number) => 16 * Math.floor(c.resolution * Math.sqrt(r) / 16 + 0.5);
  return [side(ratio[0] / ratio[1]), side(ratio[1] / ratio[0])];
}

export const hasSubjectMask = (image: TrainingDataset["images"][number]) => "mask" in image && !!image.mask;
export const supportsMasks = (base: string) => base === "sft" || base === "base";

export function validateDataset(d: TrainingDataset): string[] {
  const errors = validateConfig(d.config);
  if (!d.name.trim() || length(d.name) > 80) errors.push("Dataset name must be 1–80 characters.");
  if (length(d.instructions) > 4000) errors.push("Instructions are limited to 4000 characters.");
  if (!supportsMasks(d.config.base) && d.images.some(hasSubjectMask)) errors.push("Subject masks require MOSS SFT or Base. Remove the masks before changing trainers.");
  if (d.images.length > 100) errors.push("A dataset may contain at most 100 images.");
  for (const i of d.images) {
    if (length(i.detailed_caption ?? "") > 2000) errors.push(`${i.name}: detailed caption exceeds 2000 characters.`);
    if (length(i.caption) > 2000) errors.push(`${i.name}: caption exceeds 2000 characters.`);
    const tags = cleanTags(i.tags);
    if (tags.length > 32 || tags.some((t) => length(t) > 64)) errors.push(`${i.name}: use at most 32 tags, each up to 64 characters.`);
  }
  return errors;
}

/** No archive parsing or gallery handoff: sidecars are paired locally and only raw images are uploaded. */
export function uploadPlan(files: File[]): { uploads: { image: File; caption?: File }[]; errors: string[] } {
  const stem = (name: string) => name.replace(/\.[^.]+$/, "");
  const images = files.filter((f) => /\.(jpe?g|png|webp)$/i.test(f.name));
  const texts = files.filter((f) => /\.txt$/i.test(f.name));
  const errors = files.filter((f) => !images.includes(f) && !texts.includes(f)).map((f) => `${f.name}: unsupported file (no ZIP extraction).`);
  for (const t of texts) if (!images.some((i) => stem(i.name) === stem(t.name))) errors.push(`${t.name}: no matching image.`);
  const uploads = images.map((image) => {
    const captions = texts.filter((t) => stem(t.name) === stem(image.name));
    const ambiguous = captions.length > 1 || (captions.length > 0 && images.filter((i) => stem(i.name) === stem(image.name)).length > 1);
    if (ambiguous) errors.push(`${image.name}: ambiguous caption pairing; edit its caption manually.`);
    return { image, ...(!ambiguous && captions[0] ? { caption: captions[0] } : {}) };
  });
  return { uploads, errors };
}
