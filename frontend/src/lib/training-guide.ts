import { trainingCaptions } from "./training-state";
import type { TrainingConfig, TrainingDataset } from "./types";

/**
 * Researched starting points (Nov 2026). Sources and evidence levels: backend/internal/api/docs/training.md (served at /api/docs/training).
 * Steps come from exposures per image (steps ÷ images at batch 1), the number most reports agree on.
 */
export type Purpose = "character" | "style" | "object" | "concept";
type Family = "moss" | "krea2" | "qwen2" | "zimage" | "flux3";
interface Preset {
  exposures: number;
  minSteps: number;
  maxSteps: number;
  rank: TrainingConfig["rank"];
  learning_rate: number;
  caption_dropout: number;
  confidence: "medium" | "low";
}

/** `subject` stands in for an empty trigger in the evaluation prompts. */
export const PURPOSES: { id: Purpose; label: string; subject: string; prompts: string[]; advice: string[] }[] = [
  {
    id: "character", subject: "a young woman", label: "Character or person",
    prompts: ["{t}, close-up portrait, soft window light, plain background",
      "{t} riding a bicycle through a rainy city street at night, full body, wide shot",
      "{t} in a plain white t-shirt in front of a blank white wall, front view",
      "{t} standing next to an elderly man in a park, both smiling"],
    advice: ["20–60 images: close-ups, half body and some full body. Vary clothes, places and light.",
      "Prose captions. Put the trigger first, with a class word: \"inaiê, a woman …\". Describe what changes (pose, clothes, place, light). Do not describe the face or other fixed traits: what no caption names goes into the trigger.",
      "Prompt 3 is a blank surface: lettering on the shirt or wall means the trigger is read as text. Prompt 4 shows if her face leaks onto other people."],
  },
  {
    id: "style", subject: "an illustration", label: "Art style",
    prompts: ["{t}, a lighthouse on a rocky coast at sunset",
      "{t}, a bowl of noodles on a wooden table, top-down view",
      "{t}, portrait of an old fisherman",
      "{t}, a blank poster on a brick wall"],
    advice: ["30–100 images in one style with many different subjects. A style set with one recurring subject teaches that subject too.",
      "Captions describe only the content, never the style. A readable style phrase works as trigger (Krea's own style LoRAs use one).",
      "Styles show early and then burn: watch for signatures, fake titles and a brightness shift in later checkpoints. Prompt 4 checks for lettering."],
  },
  {
    id: "object", subject: "the product", label: "Object or product",
    prompts: ["{t} on a plain white studio background, product photo",
      "{t} on a kitchen counter in morning light",
      "{t} held in a hand outdoors, close-up",
      "{t} on an empty white shelf, nothing else in frame"],
    advice: ["15–40 images from many angles, in different places. One backdrop in every image becomes part of the LoRA.",
      "Short prose: \"a photo of {trigger}, a …, on a …\". Write visible text and logos out in quotes: unnamed marks have turned into gibberish lettering in reports.",
      "If the product shape is right but small details are wrong, add close-ups before you add steps."],
  },
  {
    id: "concept", subject: "a scene", label: "Concept or pose",
    prompts: ["{t}, a young woman in a park",
      "{t}, an old man in a kitchen",
      "{t}, a robot on the surface of the moon",
      "{t}, a person in a plain white t-shirt in front of a blank wall"],
    advice: ["30–60 images that share only the concept. Vary people, clothes, places and light.",
      "Describe everything except the concept in each caption, so the concept is the only thing left for the trigger.",
      "Little published evidence for concepts on these models. Treat this preset as a first guess and compare checkpoints."],
  },
];

const PRESETS: Record<Family, Record<Purpose, Preset>> = {
  // MOSS: Pedro Alonso (4090, ai-toolkit) ~40/img, rank 16 = 32; SepiaBlue style best ~16/img, worse past ~28;
  // anima_lora: caption dropout weakened styles.
  moss: {
    character: { exposures: 40, minSteps: 750, maxSteps: 3000, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "medium" },
    style: { exposures: 20, minSteps: 500, maxSteps: 2000, rank: 16, learning_rate: 1e-4, caption_dropout: 0, confidence: "medium" },
    object: { exposures: 30, minSteps: 750, maxSteps: 2000, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    // MOSS report: no reliable concept source; rank 16 like the other MOSS presets (general practice says 32).
    concept: { exposures: 30, minSteps: 750, maxSteps: 2500, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
  },
  // Krea 2: rkrra and modl ~40/img at rank 32; Krea's own LoRAs are rank 32. 1024/rank 32 fits our 4090 (jobs 4174, 4196).
  krea2: {
    character: { exposures: 40, minSteps: 1000, maxSteps: 2500, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "medium" },
    style: { exposures: 35, minSteps: 1000, maxSteps: 3000, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    object: { exposures: 30, minSteps: 750, maxSteps: 2000, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    concept: { exposures: 40, minSteps: 1000, maxSteps: 3000, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
  },
  // Qwen-Image 2.1: thin 2.1 data (sepiablue character ~65/img at rank 16); steps from the Qwen-Image 2512
  // guide (character 50–90 repeats, faces fry past ~100; style 25–60; product 30–70). Not verified on 2.1.
  // Civitai: concept best at 60/img, 100 overcooked; character 90/img (LoKr).
  qwen2: {
    character: { exposures: 60, minSteps: 1000, maxSteps: 3000, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    style: { exposures: 40, minSteps: 1000, maxSteps: 3000, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    object: { exposures: 50, minSteps: 1000, maxSteps: 2500, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    concept: { exposures: 50, minSteps: 1000, maxSteps: 3000, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
  },
  // Z-Image Turbo + adapter: guides agree on 1e-4, 2000–3000 steps for 15–30 images, then pick an earlier
  // checkpoint if 8-step previews drift; rank 8–16 character, 32 style (RunComfy preset). Civitai character
  // guides use 100–150/img; the one compared style run was best at ~42/img.
  zimage: {
    character: { exposures: 110, minSteps: 1500, maxSteps: 3000, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "medium" },
    style: { exposures: 50, minSteps: 1500, maxSteps: 3000, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    object: { exposures: 60, minSteps: 1000, maxSteps: 2500, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    concept: { exposures: 60, minSteps: 1500, maxSteps: 3000, rank: 16, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
  },
  // FLUX.3 Klein: BFL's LoRA guide (style, measured): rank 32, 1e-4, best step 2000 of 4000 for 65 images
  // (~30/img), copies training images at 4000. No FLUX.3 character data yet.
  flux3: {
    character: { exposures: 40, minSteps: 1000, maxSteps: 3000, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    style: { exposures: 30, minSteps: 1000, maxSteps: 3000, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "medium" },
    object: { exposures: 30, minSteps: 750, maxSteps: 2500, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
    concept: { exposures: 30, minSteps: 1000, maxSteps: 3000, rank: 32, learning_rate: 1e-4, caption_dropout: 0.05, confidence: "low" },
  },
};

const family = (base: TrainingConfig["base"]): Family => base === "sft" || base === "base" ? "moss" : base;
export const preset = (base: TrainingConfig["base"], purpose: Purpose) => PRESETS[family(base)][purpose];

/** The preset applied to a config. Name, base, trigger, seed and existing evaluation prompts stay. */
export function presetConfig(config: TrainingConfig, purpose: Purpose, images: number): TrainingConfig {
  const p = preset(config.base, purpose);
  const steps = Math.min(p.maxSteps, Math.max(p.minSteps, Math.round(p.exposures * (images || 30) / 250) * 250));
  const { subject, prompts: templates } = PURPOSES.find((x) => x.id === purpose)!;
  const prompts = config.preview_prompts?.length ? config.preview_prompts
    : templates.map((prompt) => prompt.replaceAll("{t}", config.trigger.trim() || subject));
  const { alpha: _, ...rest } = config;
  return { ...rest, steps, rank: p.rank, learning_rate: p.learning_rate, resolution: 1024, save_every: 250,
    caption_dropout: p.caption_dropout, preview_prompts: prompts };
}

export interface Check { level: "warn" | "info"; text: string }

const STOP = new Set("a an the and or of in on at to with by for from is are her his their its this that".split(" "));
const segmenter = new Intl.Segmenter(undefined, { granularity: "word" });
/** Lowercase words; Intl.Segmenter also splits CJK text without spaces. */
const words = (s: string) => [...segmenter.segment(s.toLowerCase())].filter((w) => w.isWordLike).map((w) => w.segment);
const isTagList = (caption: string) => {
  const parts = caption.split(/[,、，]/).map((p) => p.trim()).filter(Boolean);
  return parts.length >= 4 && parts.reduce((n, p) => n + words(p).length, 0) / parts.length <= 2.5;
};
const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Phrases with at least two content words that appear in at least 80% of captions, longest first.
 * The trigger splits a caption, so no phrase spans it; "a woman" after the trigger is a class word, not a warning.
 * Runs of frequent word pairs give the candidates, so the cost stays linear in caption length.
 */
function repeatedPhrases(captions: string[], trigger: string): [string, number][] {
  const split = trigger.trim() ? new RegExp(escape(trigger.trim()), "iu") : null;
  const docs = captions.map((c) => (split ? c.split(split) : [c]).map(words).filter((w) => w.length));
  const min = 0.8 * captions.length;
  const pairs = new Map<string, number>();
  for (const doc of docs) {
    const seen = new Set(doc.flatMap((seg) => seg.slice(1).map((w, i) => `${seg[i]} ${w}`)));
    for (const pair of seen) pairs.set(pair, (pairs.get(pair) ?? 0) + 1);
  }
  const candidates = new Set<string>();
  for (const seg of docs.flat()) {
    let start = -1;
    for (let i = 0; i < seg.length; i++) {
      const frequent = i + 1 < seg.length && (pairs.get(`${seg[i]} ${seg[i + 1]}`) ?? 0) >= min;
      if (frequent && start < 0) start = i;
      if (!frequent && start >= 0) { candidates.add(seg.slice(start, i + 1).join(" ")); start = -1; }
    }
  }
  const texts = docs.map((doc) => doc.map((seg) => ` ${seg.join(" ")} `));
  const found: [string, number][] = [];
  for (const phrase of [...candidates].sort((a, b) => b.split(" ").length - a.split(" ").length)) {
    if (phrase.split(" ").filter((w) => !STOP.has(w)).length < 2 || found.some(([f]) => ` ${f} `.includes(` ${phrase} `))) continue;
    const count = texts.filter((t) => t.some((seg) => seg.includes(` ${phrase} `))).length;
    if (count >= min && found.push([phrase, count]) >= 3) break;
  }
  return found;
}

/** Checks that need no GPU. They warn; they never block Queue. */
export function datasetChecks(dataset: TrainingDataset): Check[] {
  const { config, images } = dataset;
  const n = images.length;
  if (!n) return [];
  const checks: Check[] = [];
  const exposures = Math.round(config.steps / n);
  checks.push({ level: "info", text: `${exposures} exposures per image (${config.steps} steps ÷ ${n} images). `
    + "Reported good runs: about 30–50 for characters and objects, 15–40 for styles. Saved checkpoints let you pick an earlier step." });
  if (n < 15) checks.push({ level: "warn", text: `Only ${n} images. Small sets bind details that happen to repeat (a jacket, a background) to the trigger.` });
  if (config.trigger.split(/\s+/).some((w) => /\p{Lu}.*\p{Lu}/u.test(w) && !/\p{Ll}/u.test(w)))
    checks.push({ level: "warn", text: "The trigger has a word in capital letters. Capitals can make a model draw the word as text (seen on MOSS with \"OHWX\"). Use lowercase." });
  const captions = trainingCaptions(dataset).map((i) => i.text.trim()).filter(Boolean);
  if (captions.length >= 5) {
    for (const [phrase, count] of repeatedPhrases(captions, config.trigger))
      checks.push({ level: "warn", text: `"${phrase}" is in ${count} of ${captions.length} captions. Words in nearly every caption get tied to the trigger, so the LoRA may need them in the prompt too. Remove fixed traits from captions, or keep the phrase and always prompt with it.` });
  }
  const tags = captions.filter(isTagList).length;
  if (tags > captions.length / 2) checks.push({ level: "warn", text: `${tags} of ${captions.length} captions are tag lists. Both models were trained on prose: write sentences.` });
  else if (tags) checks.push({ level: "warn", text: `${tags} of ${captions.length} captions are tag lists and the rest are prose. Use one style for all captions.` });
  const lengths = captions.map((c) => words(c).length).sort((a, b) => a - b);
  if (lengths.length && lengths[Math.floor(lengths.length / 2)] < 6)
    checks.push({ level: "warn", text: "Most captions are very short. The LoRA learns everything a caption does not name, including backgrounds and light." });
  const small = images.filter((i) => i.width * i.height < 0.8 * config.resolution ** 2).length;
  if (small) checks.push({ level: "warn", text: `${small} ${small === 1 ? "image is" : "images are"} smaller than ${config.resolution}×${config.resolution} pixels. Smaller images train at their own size (never upscaled).` });
  return checks;
}
