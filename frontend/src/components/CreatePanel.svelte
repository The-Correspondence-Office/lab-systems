<script lang="ts">
  import DialogueGuide from "./DialogueGuide.svelte";
  import { tick, untrack } from "svelte";
  import { lab } from "../lib/lab.svelte";
  import { applyRules, aspectGroups, carried, fieldsOf, fixedBy, labelOf, merge, optionsOf, presetFor, shown, sizePreset, stepOf, type Field } from "../lib/form";
  import TaskChooser from "./TaskChooser.svelte";
  import PreviewLibrary from "./PreviewLibrary.svelte";
  import { modal } from "../lib/modal";
  import type { JobInput } from "../lib/api";
  import type { InputSpec, Item, Kind } from "../lib/types";
  import { parseAspect, type Rect } from "../lib/crop";
  import { validDimension, type Canvas } from "../lib/moss-layout";
  import MossBoxEditor from "./MossBoxEditor.svelte";
  import CropEditor from "./CropEditor.svelte";
  import ChoiceList from "./ChoiceList.svelte";
  import DrawEditor from "./DrawEditor.svelte";
  import PromptEditor from "./PromptEditor.svelte";
  import { promptSummary, withPrompts, type Point } from "../lib/prompts";
  import { drawBase, drawModeLabel, drawnMask, firstFrame, maskBase, withAnnotation, withDrawnMask, type DrawMode } from "../lib/draw";
  import { addInputs } from "../lib/handoff";
  import { managedGeneration, managedFor, generationKindForLora, loraLabel, selectionForLora, generationKinds, generationSchema, incompatibleLoras, trainedLoraError } from "../lib/trained-loras";

  // Keep job-defining settings visible; sampling and adapter controls are secondary.
  const primary = new Set(["prompt", "lyrics", "abc", "score", "melody_only", "model", "checkpoint", "profile", "size", "width", "height", "aspect", "duration", "loop", "quality", "scale", "megapixels"]);
  const uid = $props.id();
  let panel: HTMLElement;
  let advanced = $state<HTMLDetailsElement>();
  let attempted = $state(false);
  let announcement = $state("");
  let lastFixedSeed: number | undefined;

  let kindID = $state("");
  let values = $state<Record<string, unknown>>({});
  let inputs = $state<Record<string, JobInput[]>>({});
  let count = $state<number | undefined>(1);
  const countError = $derived(count !== undefined && Number.isInteger(count) && count >= 1 && count <= 64 ? undefined : "Enter a whole number from 1 to 64.");
  let busy = $state(false);
  let enhancing = $state(false);
  let undoPrompt = $state<string | null>(null);
  const suggestions = $state<Record<string, string>>({});
  let removed = $state<{ field: string; list: JobInput[]; source?: string; original?: JobInput[] } | null>(null);
  let mossDraft = $state<{ prompt: string; width: unknown; height: unknown } | null>(null);
  // Centered MOSS prompts do not carry their canvas dimensions.
  let layoutSizes = $state.raw(new Map<string, Canvas>());
  const layoutSize = $derived(kindID === "moss.t2i" ? layoutSizes.get(String(values.prompt ?? "")) : undefined);
  const layoutMismatch = $derived(layoutSize && (layoutSize.width !== values.width || layoutSize.height !== values.height));
  const thumbs = $state<Record<number, Item>>({}); // input items, for their thumbnails

  const kinds = $derived(generationKinds(lab.kinds));
  const kind = $derived(kinds.find((k) => k.id === kindID));
  const imageModel = $derived(kinds.find((k) => k.id === "zimage.t2i" && k.available && k.output === "image"));
  let fromText = $state(false);
  let description = $state("");
  const generateImage = $derived(fromText && kindID.startsWith("hunyuan3d."));
  let pickerField = $state<string>();
  const picker = $derived(kind?.inputs.find(s => s.field === pickerField));
  let customSize = $state(false);
  const schema = $derived(kind ? generationSchema(kind, lab.trainedLoras) : {});
  const fields = $derived(kind ? fieldsOf(schema) : []);
  const speech = $derived(kind?.form === "speech");
  const speechText = (name: string) => speech && (name === "instruction" || name === "voice_caption" || name === "reference_text");
  const isBasic = (f: Field) => primary.has(f.name) || speechText(f.name) || (speech && (f.name.startsWith("voice_") || ["speaker", "language"].includes(f.name)));
  const basicFields = $derived(fields.filter(isBasic));
  const advancedFields = $derived(fields.filter((f) => !isBasic(f)));
  // The closed Advanced section still says what it holds.
  const advancedSummary = $derived(advancedFields
    .filter((f) => ["number", "seed", "select", "check"].includes(f.widget) && values[f.name] !== undefined && values[f.name] !== "")
    .map((f) => `${labelOf(f.name)} ${f.widget === "seed" && values[f.name] === -1 ? "random" : shown(schema, f.name, values[f.name])}`).join(" · "));
  const shape = (ratio: number) => `width:${Math.round(ratio >= 1 ? 20 : 20 * ratio)}px;height:${Math.round(ratio >= 1 ? 20 / ratio : 20)}px`;
  const transcriptRequired = $derived(speech && (!!inputs.continuation?.length || (kindID === "omnivoice.tts" && !!inputs.reference?.length)));
  const missingParams = $derived.by(() => {
    const errors = new Map<string, string>();
    for (const name of schema.required ?? []) {
      const value = values[name];
      if (value == null || (typeof value === "string" && !value.trim()
        && !optionsOf(schema.properties?.[name] ?? {}).some((option) => option.value === value))) {
        errors.set(name, name === "prompt" ? (speech ? "Enter text to speak." : "Enter a prompt.") : `${labelOf(name)} is required.`);
      }
    }
    if (speech && String(values.reference_text ?? "").trim()) {
      if (!inputs.reference?.length && !inputs.continuation?.length) errors.set("reference_text", "Add a recording for this transcript.");
      if (kindID === "voxcpm.tts" && values.instruction) errors.set("instruction", "Use a transcript or an instruction, not both.");
    }
    if (kindID === "irodori.tts" && inputs.reference?.length) {
      if (values.reference_text && !inputs.continuation?.length && inputs.reference.length > 1)
        errors.set("reference_text", "Add a separate continuation clip for this transcript.");
      if (values.voice_caption && (!values.reference_text || inputs.continuation?.length))
        errors.set("voice_caption", "Use a voice caption or a voice recording, not both.");
    }
    if (transcriptRequired && !String(values.reference_text ?? "").trim()) {
      errors.set("reference_text", "Enter the words spoken in the reference audio.");
    }
    if (kindID === "fdanyone.views") {
      const pitches = String(values.layer_pitches ?? "").split(",").map(p => p.trim());
      const perLayer = values.views_per_layer;
      if (pitches.some(p => !/^[+-]?\d+$/.test(p) || Number(p) < -15 || Number(p) > 45)
        || new Set(pitches.map(Number)).size !== pitches.length) {
        errors.set("layer_pitches", "Enter distinct integers from -15 to 45, separated by commas.");
      } else if (typeof perLayer !== "number" || !Number.isInteger(perLayer) || perLayer < 4) {
        errors.set("views_per_layer", "Enter a whole number of at least 4 views per layer.");
      } else {
        const total = pitches.length * perLayer;
        if (total % 6 || total > 72) errors.set("views_per_layer", `${total} views total. Use a multiple of 6, up to 72.`);
      }
    }
    if (kindID === "ace.t2m") {
      if (inputs.reference?.length && values.score) errors.set("score", "Clear the ABC score or remove the audio reference.");
      const { minimum = 1, maximum = 600 } = schema.properties?.duration ?? {};
      const seconds = values.duration;
      if (typeof seconds !== "number" || !Number.isInteger(seconds) || seconds < minimum || seconds > maximum) {
        errors.set("duration", `Enter a whole number of seconds from ${minimum} to ${maximum}.`);
      }
    }
    if (speech || kindID === "ace.t2m") {
      for (const name of speech ? ["prompt", "instruction", "reference_text"] : ["prompt", "lyrics", "score"]) {
        const limit = schema.properties?.[name]?.maxLength;
        if (limit && String(values[name] ?? "").length > limit) errors.set(name, `Use at most ${limit} characters.`);
      }
    }
    const seed = schema.properties?.seed;
    if (fields.some((f) => f.widget === "seed") && seed && (seed.minimum ?? -1) <= -1 && (seed.maximum ?? -1) >= -1) {
      const value = values.seed;
      if (value !== -1 && (typeof value !== "number" || !Number.isInteger(value)
        || value < (seed.minimum === -1 ? 0 : seed.minimum ?? 0) || value > (seed.maximum ?? Infinity))) {
        errors.set("seed", "Enter a valid whole number or choose Random.");
      }
    }
    return errors;
  });
  const missingSlots = $derived.by(() => {
    const errors = new Map<string, string>();
    for (const slot of kind?.inputs ?? []) {
      if (generateImage && slot.field === "image") {
        if (!imageModel) errors.set("image", "Z-Image is no longer available. Use an image instead.");
        else if (!description.trim()) errors.set("image", "Describe the object to generate.");
        continue;
      }
      if (removed?.field === slot.field) {
        errors.set(slot.field, "Add a new target or undo removal.");
        continue;
      }
      if ((inputs[slot.field]?.length ?? 0) < slot.min) errors.set(slot.field, slot.min === 1 ? "Add at least 1 input." : `Add at least ${slot.min} inputs.`);
    }
    if (speech) for (const field of ["reference", "continuation"]) for (const ref of inputs[field] ?? []) {
      const item = ref.item ? thumbs[ref.item] : linkedThumbs[`${ref.job}:${ref.output ?? 0}`];
      if ((item?.duration ?? 0) > 30) errors.set(field, "Choose a shorter audio reference.");
    }
    return errors;
  });
  const managedError = $derived(kind ? trainedLoraError(kind.id, values, lab.trainedLoras, schema.properties?.trained_loras?.maxItems) : "");
  const unavailableLoras = $derived(incompatibleLoras(values, lab.trainedLoras, kindID));
  $effect(() => { if (managedGeneration(kind?.id ?? "")) untrack(() => lab.loadTrainedLoras()); });
  $effect(() => {
    if (managedGeneration(kind?.id ?? "") && schema.properties?.trained_loras && values.trained_loras === undefined) values = { ...values, trained_loras: [] };
  });
  // Schema rules like "turbo: 4 to 8 steps, 6 by default": values follow them; fixed fields cannot be edited.
  const fixed = $derived(kind ? fixedBy(schema, values) : {});
  let previous: Record<string, unknown> | undefined; // the values the rules last saw (not reactive)
  $effect(() => {
    if (!kind) return;
    const next = applyRules(schema, values, previous);
    previous = next;
    if (JSON.stringify(next) !== JSON.stringify(values)) values = next;
  });
  const canEnhance = $derived(!!kind?.enhance && !!lab.settings?.model && typeof values.prompt === "string");

  const kindKey = $derived(lab.user ? `lab.kind.${lab.user.id}` : "lab.kind");
  // Once kinds arrive: the kind used last, else an available kind that needs no input.
  $effect(() => {
    if (kindID || !kinds.length) return;
    let lastID: string | null = null;
    try { lastID = localStorage.getItem(kindKey); } catch { /* Storage is optional. */ }
    const last = kinds.find(k => k.id === lastID);
    const simple = kinds.find((k) => k.available && k.inputs.length === 0);
    choose((last ?? simple ?? kinds[0]).id);
  });

  // "Reuse settings" (with params: replaces everything) and "Use as input" (adds to the form) arrive as a draft.
  $effect(() => {
    const draft = lab.draft;
    if (!draft) return;
    untrack(() => {
      lab.draft = null;
      choose(draft.kind, draft.params);
      if (kindID !== draft.kind) return;
      if (draft.inputs?.image) fromText = false;
      if (draft.score) {
        inputs = {};
        values.score = draft.score;
        resetFeedback();
        void tick().then(() => document.getElementById(`${uid}-score`)?.focus());
        return;
      }
      if (draft.inputs && !draft.params) {
        // Add to the destination draft, even when another task was open.
        const before = inputs;
        inputs = addInputs(inputs, draft.inputs, kind?.inputs ?? []);
        restoreReferences();
        const added = Object.values(inputs).flat().length - Object.values(before).flat().length;
        lab.say(added > 0 ? `Added ${added === 1 ? "1 input" : `${added} inputs`}`
          : JSON.stringify(inputs) !== JSON.stringify(before) ? "Replaced the input"
          : "Nothing added: the slot is full or has it already");
      } else if (draft.inputs) inputs = draft.inputs;

      for (const list of Object.values(inputs)) for (const input of list) if (input.item) remember(input.item);
    });
  });

  $effect(() => {
    const lora = lab.loraHandoff;
    if (!lora) return;
    untrack(() => {
      lab.loraHandoff = null;
      const target = kinds.find((k) => k.id === (managedFor(lora, kindID) ? kindID : generationKindForLora(lora)));
      if (!target?.available || !target.params.properties?.trained_loras) {
        lab.say("The matching generation worker must be available and declare managed LoRA support. Nothing was changed.", true);
        return;
      }
      if (kindID === "krea.t2i" && kindID !== target.id && typeof values.sda === "number" && values.sda > 0) {
        lab.say("Set SDA to 0 in Create before switching models. No adapters were removed.", true);
        return;
      }
      if (kindID !== target.id && ((Array.isArray(values.loras) && values.loras.length)
        || (typeof values.lora === "string" && values.lora !== ""))) {
        lab.say("Resolve the current model's adapter selections in Create before switching models. No adapters were removed.", true);
        return;
      }
      const saved = drafts.get(target.id);
      const result = selectionForLora(saved?.values ?? values, lora, lab.trainedLoras, saved ? target.id : kindID, target.params.properties.trained_loras.maxItems);
      if (!result.values) { lab.say(result.error, true); return; }
      if (result.values.model !== undefined && !optionsOf(target.params.properties.model ?? {}).some((o) => o.value === result.values!.model)) {
        lab.say("The matching worker does not declare this checkpoint. Nothing was changed; refresh worker metadata.", true);
        return;
      }
      choose(target.id);
      previous = undefined;
      values = merge(generationSchema(target, lab.trainedLoras), result.values);
      void tick().then(() => { if (advanced && kindID === target.id) advanced.open = true; });
      const model = result.values.model === undefined ? "" : ` Model set to ${result.values.model}${lora.base === "krea2" ? "" : " / Standard"}.`;
      lab.say(`Selected ${loraLabel(lora)}.${model} Review the form, then Queue explicitly.`);
    });
  });

  // Only inactive drafts live here. A settings handoff explicitly replaces its destination.
  const currentDraft = () => ({ values, inputs, count, customSize, lastFixedSeed, fromText, description, undoPrompt, removed });
  const drafts = new Map<string, ReturnType<typeof currentDraft>>();
  function choose(id: string, params?: Record<string, unknown>) {
    if (kindID === id && !params) return;
    const next = kinds.find((k) => k.id === id);
    if (!next) return;
    if (kindID && kindID !== id) drafts.set(kindID, currentDraft());
    const saved = !params && drafts.get(id);
    drafts.delete(id);
    resetFeedback();
    if (saved) {
      ({ values, inputs, count, customSize, lastFixedSeed, fromText, description, undoPrompt, removed } = saved);
    } else {
      values = merge(generationSchema(next, lab.trainedLoras), params ?? carried(values, kind?.params, next.params));
      inputs = {};
      count = 1;
      fromText = false;
      customSize = false;
      description = "";
      undoPrompt = null;
      removed = null;
      delete suggestions[id];
    }
    pickerField = undefined;
    kindID = id;
    try { localStorage.setItem(kindKey, id); } catch { /* Keep this session usable. */ }
    previous = undefined;
    drawingOn = null;
  }

  function resetFeedback() {
    attempted = false;
    announcement = "";
    lastFixedSeed = undefined;
  }

  // A linked input shows the source job's output once that job is done.
  const linkedThumbs = $state<Record<string, Item>>({});
  const fetching = new Set<string>(); // not reactive: only stops double fetches
  $effect(() => {
    for (const list of Object.values(inputs)) {
      for (const input of list) {
        if (!input.job) continue;
        const key = `${input.job}:${input.output ?? 0}`;
        const done = lab.jobs.some((j) => j.id === input.job && j.state === "done");
        if (done && !linkedThumbs[key] && !fetching.has(key)) {
          fetching.add(key);
          lab.api.job(input.job).then((job) => {
            const out = job.outputs.find((o) => o.output === (input.output ?? 0));
            if (out) linkedThumbs[key] = out;
          }, () => fetching.delete(key)); // a failed fetch may try again on the next change
        }
      }
    }
  });

  async function remember(id: number) {
    if (thumbs[id]) return;
    const item = lab.items.find((i) => i.id === id) ?? (await lab.try(() => lab.api.item(id)));
    if (item) thumbs[id] = item;
  }

  function pick(slot: InputSpec, item: Item) {
    pickerField = undefined;
    const entries = inputs[slot.field] ?? [];
    if (entries.length >= slot.max || entries.some(entry => entry.item === item.id)) {
      lab.say("Nothing added: the slot is full or has it already");
      return;
    }
    thumbs[item.id] = item;
    inputs = addInputs(inputs, { [slot.field]: [{ item: item.id }] }, [slot]);
    restoreReferences();
  }

  async function add(field: string, files: FileList | File[] | null) {
    const destination = inputs;
    const items = await lab.upload(files ?? []);
    if (!items.length) return;
    if (destination !== inputs) {
      lab.say("Inputs changed during upload. The files are in Library → Uploads.", true);
      return;
    }
    for (const item of items) thumbs[item.id] = item;
    inputs = { ...inputs, [field]: [...(inputs[field] ?? []), ...items.map((i) => ({ item: i.id }))] };
    restoreReferences();
  }

  // Keep supporting images outside the ordered worker input until a new target arrives.
  function restoreReferences() {
    if (!removed) return;
    const { field, list } = removed;
    const added = inputs[field];
    if (!added?.length) return;
    const refs = list.slice(1).filter(entry => entry.role !== "mask");
    inputs = addInputs({ ...inputs, [field]: added.slice(0, 1) }, { [field]: [...refs, ...added.slice(1)] }, kind?.inputs ?? []);
    if (inputs[field].length < added.length + refs.length) lab.say("Some images did not fit or were duplicates. Check the inputs before queuing.", true);
    removed = null;
  }

  function undoRemoval() {
    if (!removed) return;
    const { field, list, source, original } = removed;
    inputs = { ...inputs, [field]: list };
    if (source && original) inputs[source] = original;
    removed = null;
  }

  function drop(field: string, index: number) {
    const list = inputs[field];
    const draw = kind?.inputs.find((slot) => slot.field === field)?.draw;
    if (index === 0 && draw && !draw.on) {
      const source = list[0].role === "annotated_target" ? draw.source : undefined;
      removed = { field, list, source, original: source ? inputs[source] : undefined };
      inputs = { ...inputs, [field]: [] };
      if (source) inputs[source] = [];
    } else inputs = { ...inputs, [field]: list.filter((_, i) => i !== index) };
  }

  function feedback(key: string, message?: string, note?: string) {
    const error = attempted && !!message;
    return {
      "aria-invalid": error,
      "aria-describedby": [note, error ? `${uid}-${key}-error` : undefined].filter(Boolean).join(" ") || undefined,
    };
  }

  async function submit() {
    if (!kind || busy || !kind.available || layoutMismatch) return;
    if (managedError) { lab.say(managedError, true); return; }
    announcement = "";
    if (countError || missingParams.size || missingSlots.size) {
      attempted = true;
      await tick();
      const invalid = '[aria-invalid="true"]';
      if (advanced?.querySelector(invalid)) advanced.open = true;
      const first = panel.querySelector<HTMLElement>(invalid);
      if (first && first !== document.activeElement) first.focus();
      else announcement = "Required input is missing. Check the errors in Create.";
      return;
    }
    attempted = false;
    busy = true;
    const clean = Object.fromEntries(Object.entries(inputs).filter(([, list]) => list.length));
    try {
      const request = { kind: kind.id, params: values, inputs: clean, count };
      if (generateImage) {
        if (!imageModel) return;
        // Keep the target fixed if the form changes during the first request.
        const target = $state.snapshot(request);
        const params = applyRules(imageModel.params, merge(imageModel.params, { prompt: description.trim() }));
        const ids = await lab.queue({ kind: imageModel.id, params, count: 1 });
        if (!ids?.length) return;
        const image = [{ job: ids[0], output: 0 }];
        if (!await lab.queue({ ...target, inputs: { ...target.inputs, image } })) {
          lab.say(`Image job ${ids[0]} was queued, but the 3D job was not. Reuse the image from the feed.`, true);
        }
      } else await lab.queue(request);
    } finally {
      busy = false;
    }
  }

  // Detect edits even if the user later restores the original text or task.
  let revision = 0;
  $effect(() => {
    JSON.stringify([kindID, values, inputs]);
    revision++;
  });

  function applySuggestion(text: string) {
    undoPrompt = String(values.prompt ?? "");
    values.prompt = text;
    delete suggestions[kindID];
  }

  async function enhance() {
    if (!kind || enhancing) return;
    enhancing = true;
    const id = kindID;
    const started = revision;
    const images = Object.entries(inputs).flatMap(([field, list]) => list
      .filter((input) => input.item && thumbs[input.item]?.media !== "audio")
      .map((input, i) => ({ item: input.item!, label: `${field.replaceAll("_", " ")} ${i + 1}`, role: String(input.role ?? field) })));
    const before = String(values.prompt ?? "");
    const result = await lab.try(() => lab.api.enhance({ kind: id, prompt: before, context: values, images }));
    if (result) {
      if (id === kindID && started === revision && values.prompt === before) applySuggestion(result.prompt);
      else suggestions[id] = result.prompt;
    }
    enhancing = false;
  }

  // The crop dialog: which entry, and the aspect from the param the slot names.
  let cropping = $state<{ field: string; index: number; aspect: number } | null>(null);
  const cropAspect = (slot: InputSpec) => (slot.crop ? parseAspect(values[slot.crop]) : null);

  // A crop belongs to an aspect: when the aspect changes, crops that no longer match are dropped
  // (the worker then crops to the center, and the button shows that no crop is set).
  $effect(() => {
    for (const slot of kind?.inputs ?? []) {
      const aspect = cropAspect(slot);
      const list = inputs[slot.field];
      const fits = (c: unknown) => { const r = c as Rect; return !!aspect && Math.abs(r.w / r.h - aspect) / aspect <= 0.02; };
      if (list?.some((e) => e.crop && !fits(e.crop))) {
        inputs[slot.field] = list.map(({ crop, ...rest }) => (crop && fits(crop) ? { ...rest, crop } : rest));
      }
    }
  });

  // Drawing controls are separate: only the mask editor opens an attached mask.
  type Drawing = { slot: InputSpec; mode: DrawMode; url: string; maskUrl?: string; base: JobInput; mask?: JobInput };
  let drawingOn = $state.raw<Drawing | null>(null);

  function drawingImage(input?: JobInput) {
    if (input?.item) return thumbs[input.item];
    if (input?.job) return linkedThumbs[`${input.job}:${input.output ?? 0}`];
  }

  // Images can be drawn on; a mask for another slot (draw.on) also on a video's first frame.
  function drawable(slot: InputSpec) {
    const media = slot.draw && drawingImage(maskBase(inputs, slot.field, slot.draw))?.media;
    return media === "image" || (!!slot.draw?.on && media === "video");
  }

  // A first-frame image is an object URL: release it when its editor closes.
  $effect(() => {
    const url = drawingOn?.url;
    return () => { if (url?.startsWith("blob:")) URL.revokeObjectURL(url); };
  });

  // The mask to continue. With draw.on a video mask (such as SAM 3's) is replaced by a drawn one;
  // a mask whose preview is still loading counts, so the button waits instead of overwriting it.
  function editableMask(slot: InputSpec) {
    const mask = drawnMask(inputs, slot.field, slot.draw ?? {});
    return slot.draw?.on && drawingImage(mask)?.media === "video" ? undefined : mask;
  }

  let loadingFrame = $state(false);

  async function openDrawing(slot: InputSpec, mode: DrawMode) {
    const base = mode === "mask" ? maskBase(inputs, slot.field, slot.draw ?? {}) : drawBase(inputs, slot.field, slot.draw?.source ?? "");
    const shown = drawingImage(base);
    let url = shown?.url;
    if (url && shown?.media === "video") { // a mask for a video is drawn on its first frame
      loadingFrame = true;
      try { url = await firstFrame(url); } catch (err) { lab.say(err instanceof Error ? err.message : String(err), true); return; }
      finally { loadingFrame = false; }
      if (maskBase(inputs, slot.field, slot.draw ?? {}) !== base || !kind?.inputs.includes(slot)) { // changed meanwhile
        URL.revokeObjectURL(url);
        return;
      }
    }
    const mask = mode === "mask" ? editableMask(slot) : undefined;
    const maskUrl = drawingImage(mask)?.url;
    if (base && url && (!mask || maskUrl)) drawingOn = { slot, mode, url, maskUrl, base, mask };
  }

  function canApplyDrawing(opened: Drawing) {
    if (drawingOn !== opened) return false;
    const { slot, mode, base, mask } = opened;
    const current = mode === "mask" ? maskBase(inputs, slot.field, slot.draw ?? {}) : drawBase(inputs, slot.field, slot.draw?.source ?? "");
    if (current !== base || (mode === "mask" && editableMask(slot) !== mask)) {
      lab.say("The edit input changed. Open the editor again to apply a drawing.", true);
    } else if (mode === "mask" && !mask && !slot.draw?.on && (inputs[slot.field]?.length ?? 0) >= slot.max) {
      lab.say("Remove a reference to add a mask.", true);
    } else return true;
    drawingOn = null;
    return false;
  }

  async function applyDrawing(opened: Drawing, png: Blob) {
    if (!canApplyDrawing(opened)) return;
    const { slot, mode } = opened;
    const [item] = await lab.upload([new File([png], `${mode}.png`, { type: "image/png" })], { announce: false });
    if (!item || !canApplyDrawing(opened)) return;
    const source = slot.draw?.source ?? "";
    thumbs[item.id] = item;
    inputs = mode === "mask" ? withDrawnMask(inputs, slot.field, item.id, slot.draw ?? {}) : withAnnotation(inputs, slot.field, item.id, source);
    lab.say(mode === "mask" ? "Mask attached" : "Annotation attached");
    drawingOn = null;
  }

  function applyLayout(prompt: string) {
    const draft = mossDraft;
    if (!draft || !validDimension(draft.width) || !validDimension(draft.height)) return;
    layoutSizes = new Map(layoutSizes).set(prompt, { width: draft.width, height: draft.height });
    if (draft.prompt !== prompt) {
      undoPrompt = draft.prompt;
      values = { ...values, prompt };
    }
    mossDraft = null;
  }

  let prompting = $state<{ field: string; index: number } | null>(null);

  function applyPrompts(boxes: Rect[], points: Point[]) {
    const { field, index } = prompting!;
    inputs[field][index] = withPrompts(inputs[field][index], boxes, points);
    prompting = null;
  }

  function applyCrop(rect: Rect) {
    const { field, index } = cropping!;
    inputs[field][index] = { ...inputs[field][index], crop: rect };
    cropping = null;
  }

  function onkey(e: KeyboardEvent) {
    if (e.target instanceof Element && e.target.closest("dialog")) return;
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !e.defaultPrevented) {
      e.preventDefault();
      if (!e.repeat) void submit();
    }
  }
</script>

{#snippet head()}
  <div class="sr-only" role="status">{announcement}</div>
  {#if kinds.length}
    <TaskChooser {kinds} {kindID} {choose} userID={lab.user?.id} />
  {/if}
  {#if kinds.length === 0}<p class="muted">No generation workers are configured yet.</p>
  {:else if kindID && !kind}<p class="bad">This job kind is gone (its worker changed). Choose another one.</p>
  {:else if kind && !kind.available}<p class="bad">{kind.title} cannot run now: {kind.reason ?? "its worker is not available"}.</p>{/if}
{/snippet}

<!-- svelte-ignore a11y_no_noninteractive_element_interactions (Ctrl+Enter anywhere in the form queues the job) -->
<section class="create" role="form" aria-label="Create" bind:this={panel} onkeydown={onkey}>
  {#if !kind}<div class="scroll">{@render head()}</div>{/if}
  {#if kind}
    {#snippet error(key: string, message?: string)}
      {#if attempted && message}<p id="{uid}-{key}-error" class="bad field-error">{message}</p>{/if}
    {/snippet}
    {#snippet renderField(f: Field)}
      {@const ace = kindID === "ace.t2m"}
      {@const score = ace && f.name === "score"}
      {@const multiline = score || (ace && f.name === "lyrics") || speechText(f.name)}
      {@const label = ace && f.name === "abc" ? "Generate ABC score" : ace && f.name === "duration" ? "Duration (seconds)" : labelOf(f.name)}
      {@const note = score ? "A supplied score overrides score generation. Use a score or an audio reference, not both." : ace && f.name === "lyrics" ? "Leave lyrics empty for an instrumental." : f.schema.description ?? ""}
      {@const noteID = note ? `${uid}-note-${f.name}` : undefined}
      {@const message = missingParams.get(f.name)}
      {@const attrs = feedback(`param-${f.name}`, message, noteID)}
      {#if note && !multiline}<span id={noteID} class="sr-only">{note}</span>{/if}
      {#if f.widget === "prompt"}
        <div class="field wide">
          <label class="field">
            <span>{speech ? "Spoken text" : ace ? "Prompt (music style)" : "Prompt"}{f.required ? " (required)" : ""}</span>
            <textarea maxlength={f.schema.maxLength} required={f.required} {...attrs} bind:value={values.prompt as string} placeholder={speech ? "Enter text to speak…" : "Describe what you want…"}></textarea>
          </label>
          {#if kind.id.startsWith("qwen3tts.") && kind.prompt_guide}
            {#key kind.id}<DialogueGuide path={kind.prompt_guide} bind:instruction={values.instruction as string} />{/key}
          {/if}
          {#if speech && schema.properties?.voice_1}
            <small class="muted">For dialogue, start each line with Speaker 1: through Speaker 4: and number speakers without gaps.</small>
          {/if}
          {@render error(`param-${f.name}`, message)}
        </div>
        {#if suggestions[kindID] !== undefined}
          <label class="field wide">Suggested prompt<textarea readonly value={suggestions[kindID]}></textarea></label>
          <div class="row wide">
            <button class="btn small" onclick={() => applySuggestion(suggestions[kindID])}>Apply suggestion</button>
            <button class="btn small" onclick={() => delete suggestions[kindID]}>Dismiss</button>
          </div>
        {/if}
        {#if canEnhance || undoPrompt !== null || kind.id === "moss.t2i"}
          <div class="row wide">
            {#if canEnhance}<button class="btn small" disabled={enhancing} onclick={enhance}>{enhancing ? "Enhancing…" : "Enhance prompt"}</button>{/if}
            {#if kind.id === "moss.t2i"}
              <button class="btn small" type="button" disabled={enhancing || busy} onclick={(e) => {
                e.currentTarget.focus();
                mossDraft = { prompt: String(values.prompt ?? ""), width: values.width, height: values.height };
              }}>Edit layout</button>
            {/if}
            {#if undoPrompt !== null}<button class="btn small" onclick={() => { values.prompt = undoPrompt; undoPrompt = null; }}>Undo</button>{/if}
          </div>
        {/if}
      {:else if multiline}
        {@const required = f.required || (f.name === "reference_text" && transcriptRequired)}
        <div class="field wide">
          <label for="{uid}-{f.name}">{score ? "ABC score" : label} ({required ? "required" : "optional"})</label>
          <textarea {required} class:short={speech} id="{uid}-{f.name}" spellcheck={score ? false : undefined} autocapitalize={score ? "none" : undefined}
            maxlength={f.schema.maxLength} {...attrs} bind:value={values[f.name] as string}></textarea>
          {#if note}<small id={noteID} class="muted">{note}</small>{/if}
        </div>
      {:else if f.name === "negative_prompt"}
        <label class="field wide"><span>Negative prompt</span>
          <textarea class="short" required={f.required} {...attrs} bind:value={values.negative_prompt as string} disabled={f.name in fixed}></textarea></label>
      {:else if f.widget === "choices"}
        <div class="wide" role="group" aria-label={label} tabindex="-1" {...attrs}><ChoiceList {label} schema={f.schema} bind:value={values[f.name] as { id: string; strength: number }[]}
          unavailable={f.name === "trained_loras" ? unavailableLoras : {}} />
          {#if f.name === "trained_loras"}
            <p class="muted">Managed IDs only · strength 0–3{#if f.schema.maxItems !== undefined} · max {f.schema.maxItems}{/if}. Triggers are added by the worker, not by this form.</p>
            <button class="btn small" onclick={() => lab.loadTrainedLoras()}>Refresh trained LoRAs</button>
            {#if lab.trainedLoraError}<p class="bad">{lab.trainedLoraError}</p>{/if}
            {#if !lab.trainedLoras.length}<p class="muted">No managed trained LoRAs. Train a dataset in the Training tab.</p>{/if}
          {/if}
        </div>
      {:else if f.widget === "size"}
        {@const preset = sizePreset(kind.params, values)}
        {@const aspects = aspectGroups(kind.params["x-sizes"] ?? [])}
        {@const current = aspects.find((g) => g.presets.some((p) => p.preset === preset))}
        <div class="field wide">
          <span>Size · <span class="num">{values.width} × {values.height}</span></span>
          <div class="shapes" role="group" aria-label="Aspect">
            {#each aspects as g (g.aspect)}
              <button class:on={g === current && !customSize} aria-pressed={g === current && !customSize} onclick={() => { const p = presetFor(g, preset); values = { ...values, width: p.width, height: p.height }; customSize = false; }}>
                <span class="box"><i style={shape(g.ratio)}></i></span>{g.aspect}
              </button>
            {/each}
            <button class:on={customSize || !preset} aria-pressed={customSize || !preset} disabled={!preset} onclick={() => (customSize = !customSize)}><span class="box"><i class="free" style={shape(1.3)}></i></span>Custom</button>
          </div>
          {#if current && current.presets.length > 1}
            <div class="seg" role="group" aria-label="Resolution">
              {#each current.presets as p (p.tier)}
                <button aria-pressed={p.preset === preset} onclick={() => (values = { ...values, width: p.preset.width, height: p.preset.height })}>{p.tier}</button>
              {/each}
            </div>
          {/if}
          {#if customSize || !preset}
            <div class="size">
              <input type="number" aria-label="width" required={schema.required?.includes("width")} {...feedback("param-width", missingParams.get("width"))} bind:value={values.width} min={f.schema.minimum} max={f.schema.maximum} step={f.schema.multipleOf ?? 1} />
              <span class="muted">×</span>
              <input type="number" aria-label="height" required={schema.required?.includes("height")} {...feedback("param-height", missingParams.get("height"))} bind:value={values.height} min={f.schema.minimum} max={f.schema.maximum} step={f.schema.multipleOf ?? 1} />
            </div>
          {/if}
          {@render error("param-width", missingParams.get("width"))}
          {@render error("param-height", missingParams.get("height"))}
        </div>
      {:else if f.widget === "check"}
        <label class="check" title={note}><input type="checkbox" {...attrs} bind:checked={values[f.name] as boolean} /> {label}</label>
      {:else if f.widget === "select" && f.name === "aspect" && optionsOf(f.schema).every((o) => parseAspect(o.value))}
        <div class="field wide" title={note}>
          <span>{label}</span>
          <div class="shapes" role="group" aria-label={label} tabindex="-1" {...attrs}>
            {#each optionsOf(f.schema) as o (o.value)}
              <button class:on={values[f.name] === o.value} aria-pressed={values[f.name] === o.value} disabled={f.name in fixed}
                onclick={() => (values = { ...values, [f.name]: o.value })}><span class="box"><i style={shape(parseAspect(o.value)!)}></i></span>{o.title}</button>
            {/each}
          </div>
        </div>
      {:else if f.widget === "select"}
        <label class="field" title={note}><span>{label}{note ? " ⓘ" : ""}</span>
          <select required={f.required} {...attrs} bind:value={values[f.name]} disabled={f.name in fixed}>{#each optionsOf(f.schema) as o}<option value={o.value}>{o.title}</option>{/each}</select>
        </label>
      {:else if f.widget === "number" || f.widget === "seed"}
        {@const supportsRandom = f.widget === "seed" && (f.schema.minimum ?? -1) <= -1 && (f.schema.maximum ?? -1) >= -1}
        {@const randomSeed = supportsRandom && values[f.name] === -1}
        <div class="field" title={note}>
          {#if randomSeed}<span class="label">{label}{note ? " ⓘ" : ""}</span>
          {:else}<label class="label" for="field-{f.name}">{label}{note ? " ⓘ" : ""}</label>{/if}
          {#if supportsRandom}
            <div class="seg" role="group" aria-label="Seed mode">
              <button aria-pressed={randomSeed} disabled={f.name in fixed} onclick={() => {
                const seed = values[f.name];
                lastFixedSeed = typeof seed === "number" && seed !== -1 ? seed : lastFixedSeed;
                values[f.name] = -1;
              }}>Random</button>
              <button aria-pressed={!randomSeed} disabled={f.name in fixed}
                onclick={() => { if (randomSeed) values[f.name] = lastFixedSeed ?? Math.max(0, f.schema.minimum ?? 0); }}>Fixed</button>
            </div>
          {/if}
          {#if !randomSeed}
            <input id="field-{f.name}" type="number" required={f.required} {...attrs} bind:value={values[f.name]}
              min={supportsRandom && f.schema.minimum === -1 ? 0 : f.schema.minimum} max={f.schema.maximum}
              step={stepOf(f.schema)} disabled={f.name in fixed} />
          {/if}
          {#if f.schema.examples && !(f.name in fixed)}
            <div class="examples">
              {#each f.schema.examples as example}
                <button class="chip" class:on={values[f.name] === example} aria-pressed={values[f.name] === example} onclick={() => (values = { ...values, [f.name]: example })}>{example}</button>
              {/each}
            </div>
          {/if}
        </div>
      {:else}
        <label class="field" title={note}><span>{label}</span><input required={f.required} {...attrs} bind:value={values[f.name]} disabled={f.name in fixed} /></label>
      {/if}
      {@render error(`param-${f.name}`, f.widget === "prompt" ? undefined : message)}
    {/snippet}

    <div class="scroll">
    {@render head()}
    {#if kindID === "ace.t2m"}
      <p>Powered by <a class="btn small" href="https://acemusic.ai" target="_blank" rel="noopener noreferrer">ACE Music</a></p>
    {/if}
    {#if basicFields.length}
      <div class="fields">
        {#each basicFields as f (f.name)}{@render renderField(f)}{/each}
      </div>
    {/if}

    {#if managedGeneration(kind.id) && !schema.properties?.trained_loras}
      <div class="field">
        <span>Managed trained LoRAs</span>
        <p class="muted">This worker does not yet declare trained_loras support. Existing generation settings are unchanged.</p>
        {#each lab.trainedLoras as lora (lora.id)}
          <span>{loraLabel(lora)} · trigger: {lora.trigger || "none"}</span>
        {/each}
        <button class="btn small" onclick={() => lab.loadTrainedLoras()}>Refresh trained LoRAs</button>
        {#if lab.trainedLoraError}<p class="bad">{lab.trainedLoraError}</p>{/if}
      </div>
    {/if}

    {#if kindID.startsWith("hunyuan3d.") && (imageModel || fromText)}
      <div class="chips" role="group" aria-label="Image source">
        <button class="chip" class:on={!fromText} aria-pressed={!fromText} onclick={() => fromText = false}>Use image</button>
        <button class="chip" class:on={fromText} aria-pressed={fromText} onclick={() => fromText = true}>Text to 3D</button>
      </div>
      {#if fromText}
        <label class="field">Reference image description
          <textarea required bind:value={description} maxlength={imageModel?.params.properties?.prompt?.maxLength}
            placeholder="A clay vase on a plain background…" {...feedback("slot-image", missingSlots.get("image"))}></textarea>
        </label>
        <small class="muted">Queue one Z-Image reference first. All 3D results will use that image.</small>
        {@render error("slot-image", missingSlots.get("image"))}
      {/if}
    {/if}
    {#each kind.inputs.filter((s) => !generateImage || s.field !== "image") as slot (slot.field)}
      {@const label = labelOf(slot.field)}
      {@const slotInfo = `${uid}-slot-${slot.field}-info`}
      {@const message = missingSlots.get(slot.field)}
      <div class="field">
        <span id={slotInfo}>{label} · {slot.media.map(m => m === "mesh" ? "GLB" : m).join(", ")} · {slot.min === slot.max ? slot.min : `${slot.min}–${slot.max}`}</span>
        {#if removed?.field === slot.field}
          <div class="row">
            <span>Target removed. Add a new target to reuse references.</span>
            <button class="btn small" onclick={undoRemoval}>Undo removal</button>
          </div>
        {/if}
        {#if speech && slot.field === "reference"}
          <small class="muted">Use up to 30 seconds of reference audio.{schema.properties?.voice_1 ? " Each clip replaces a preset in speaker order." : ""}</small>
        {:else if speech && slot.field === "continuation"}
          <small class="muted">Add the preceding speech and enter its words in Reference text. Use Reference for a separate voice sample.</small>
        {:else if kind.form === "ace" && slot.field === "reference"}
          <small class="muted">Audio transcription: SheetSage2 · non-commercial use only.</small>
        {/if}
        <!-- svelte-ignore a11y_no_static_element_interactions (dropping files is an extra way to use the upload control) -->
        <div class="slot" ondragover={(e) => e.preventDefault()}
          ondrop={(e) => {
            e.preventDefault();
            if (slot.source_kind) return;
            // Only what the slot takes: its media types, up to its free places.
            const files = Array.from(e.dataTransfer?.files ?? []).filter((file) => slot.media.some((m) => m === "mesh" ? /\.glb$/i.test(file.name) || file.type === "model/gltf-binary" : file.type.startsWith(`${m}/`)));
            add(slot.field, files.slice(0, Math.max(0, slot.max - (inputs[slot.field]?.length ?? 0))));
          }}>
          {#each inputs[slot.field] ?? [] as input, i}
            <div class="thumb">
              {#if input.item && thumbs[input.item]?.thumb}<img src={thumbs[input.item].thumb} alt="" />
              {:else if input.job && linkedThumbs[`${input.job}:${input.output ?? 0}`]?.thumb}
                <img src={linkedThumbs[`${input.job}:${input.output ?? 0}`].thumb} alt="" title="Output of job {input.job}" />
              {:else if slot.media.includes("mesh") && (input.item || linkedThumbs[`${input.job}:${input.output ?? 0}`])}
                <span class="muted">GLB #{input.item ?? input.job}</span>
              {:else if input.job}
                {@const source = lab.jobs.find((j) => j.id === input.job)}
                <span class:bad={source?.state === "failed" || source?.state === "cancelled"} class:muted={!source || source.state !== "failed"}>
                  {source?.state === "failed" || source?.state === "cancelled" ? `job ${input.job} ${source.state}` : `waiting for job ${input.job}`}
                </span>
              {:else}<span class="muted">{speech && slot.max > 1 ? `Voice ${i+1}` : slot.media.includes("audio") ? "♪" : `#${input.item}`}</span>{/if}
              <button class="icon remove" title="Remove" aria-label={i === 0 && slot.draw && !slot.draw.on ? "Remove target and its mask" : "Remove"} onclick={() => drop(slot.field, i)}>✕</button>
              {#if cropAspect(slot) && input.item && thumbs[input.item]?.media === "image"}
                <button class="icon corner" class:on={!!input.crop} title={input.crop ? "Change the crop" : "Crop"}
                  onclick={() => (cropping = { field: slot.field, index: i, aspect: cropAspect(slot)! })}>⛶</button>
              {/if}
              {#if slot.prompts && input.item && ["image", "video"].includes(thumbs[input.item]?.media)}
                {@const summary = promptSummary(input)}
                <button class="icon corner" class:second={!!slot.crop} class:on={!!summary} aria-label="Boxes and points" title={summary ? `Boxes and points: ${summary}` : "Boxes and points"}
                  onclick={() => (prompting = { field: slot.field, index: i })}>⌖</button>
              {/if}
              {#if slot.roles}
                <select class="role" aria-label="Role" value={input.role ?? ""}
                  onchange={(e) => { const role = e.currentTarget.value; inputs[slot.field][i] = { ...input, role: role || undefined }; }}>
                  <option value="">auto</option>
                  {#each slot.roles as role}<option value={role}>{role.replaceAll("_", " ")}</option>{/each}
                </select>
              {/if}
            </div>
          {/each}
          {#if (inputs[slot.field]?.length ?? 0) < slot.max}
            {#if slot.source_kind}
              <button class="btn small" {...feedback(`slot-${slot.field}`, message, slotInfo)} aria-haspopup="dialog" onclick={() => pickerField = slot.field}>Pick {lab.kind(slot.source_kind)?.title ?? slot.source_kind} from Library</button>
              <small class="muted">Open a result and choose {kind.title} under Use as input.</small>
            {:else}
              <label class="thumb add" title="Upload, or use “Use as input” in the gallery">
                <span aria-hidden="true">+</span><input type="file" class="sr-only" aria-label={`Upload ${label.toLowerCase()}`}
                  {...feedback(`slot-${slot.field}`, message, slotInfo)} multiple={slot.max > 1} accept={slot.media.map((m) => m === "mesh" ? ".glb,model/gltf-binary" : `${m}/*`).join(",")}
                  onchange={async (e) => { const input = e.currentTarget; await add(slot.field, input.files); input.value = ""; }} />
              </label>
              <button class="btn small ghost" aria-haspopup="dialog" onclick={() => pickerField = slot.field}>Pick from Library</button>
            {/if}
          {/if}
        </div>
        {#if slot.draw && drawable(slot)}
          {@const mask = editableMask(slot)}
          <div class="draw-actions">
            {#each slot.draw.modes as mode (mode)}
              {#if mode === "mask"}
                {@const full = !mask && !slot.draw.on && (inputs[slot.field]?.length ?? 0) >= slot.max}
                <button type="button" class="btn small" aria-haspopup="dialog" disabled={full || loadingFrame || (!!mask && !drawingImage(mask))}
                  onclick={() => openDrawing(slot, mode)}>{loadingFrame ? "Loading frame…" : drawModeLabel(mode, !!mask)}</button>
                {#if full}<span class="muted">Remove a reference to add a mask.</span>{/if}
              {:else if slot.draw.source}
                <button type="button" class="btn small" aria-haspopup="dialog" onclick={() => openDrawing(slot, mode)}>{drawModeLabel(mode)}</button>
              {/if}
            {/each}
          </div>
        {/if}
        {@render error(`slot-${slot.field}`, message)}
      </div>
    {/each}

    {#if advancedFields.length}
      <details bind:this={advanced}>
        <summary><span>Advanced</span><span class="muted ellipsis">{advancedSummary}</span></summary>
        <div class="fields">
          {#each advancedFields as f (f.name)}{@render renderField(f)}{/each}
        </div>
      </details>
    {/if}
    {#if managedError}<p class="bad" role="alert">{managedError}</p>{/if}
    {#if layoutMismatch && layoutSize}
      {@const size = layoutSize}
      <div class="row">
        <p class="bad" role="alert">This layout was applied at {size.width} × {size.height}. Restore that size or review and apply the layout at the new size.</p>
        <button class="btn small" type="button" onclick={() => (values = { ...values, ...size })}>Restore layout size</button>
      </div>
    {/if}

    </div>
    <div class="submit">
      <div class="count" role="group" aria-label="Count">
        <button aria-label="One fewer" disabled={!count || count <= 1} onclick={() => (count = Math.max(1, Math.floor(count ?? 1) - 1))}>−</button>
        <input type="number" aria-label="Count" min="1" max="64" required {...feedback("count", countError)} bind:value={count} />
        <button aria-label="One more" disabled={!!count && count >= 64} onclick={() => (count = Math.min(64, Math.floor(count ?? 0) + 1))}>+</button>
      </div>
      <button class="btn primary" disabled={busy || !kind.available || !!managedError || layoutMismatch} onclick={submit} aria-keyshortcuts="Control+Enter Meta+Enter" title="Ctrl/⌘+Enter">
        {count !== undefined && count > 1 ? `Queue ${count}` : "Queue"}
      </button>
      {@render error("count", countError)}
    </div>
  {/if}
</section>

{#if mossDraft}
  <MossBoxEditor {...mossDraft}
    stale={kindID !== "moss.t2i" || mossDraft.prompt !== String(values.prompt ?? "") || mossDraft.width !== values.width || mossDraft.height !== values.height}
    onapply={applyLayout}
    onclose={() => (mossDraft = null)} />
{/if}

{#if drawingOn}
  {#key drawingOn}
    {@const opened = drawingOn}
    <DrawEditor url={opened.url} mode={opened.mode} maskUrl={opened.maskUrl}
      onapply={(png) => applyDrawing(opened, png)} onclose={() => { if (drawingOn === opened) drawingOn = null; }} />
  {/key}
{/if}

{#if picker && kind}
  {@const slot = picker}
  <dialog class="panel" use:modal aria-label="Choose {labelOf(slot.field)} from Library" onclose={() => pickerField = undefined}>
    <div class="picker-head">
      <strong>Library · {labelOf(slot.field)}</strong>
      <button class="btn small" onclick={() => pickerField = undefined}>Close</button>
    </div>
    <PreviewLibrary api={lab.api} {slot} select={item => pick(slot, item)} />
  </dialog>
{/if}

{#if prompting}
  {@const entry = inputs[prompting.field][prompting.index]}
  <PromptEditor url={thumbs[entry.item!].url} video={thumbs[entry.item!].media === "video"}
    boxes={entry.boxes as Rect[] | undefined} points={entry.points as Point[] | undefined}
    onapply={applyPrompts} onclose={() => (prompting = null)} />
{/if}

{#if cropping}
  {@const entry = inputs[cropping.field][cropping.index]}
  <CropEditor url={thumbs[entry.item!].url} aspect={cropping.aspect} initial={entry.crop as Rect | undefined}
    onapply={applyCrop} onclose={() => (cropping = null)} />
{/if}

<style>
  /* A rail: the fields scroll, Count and Queue stay in view. */
  .create { display: flex; flex-direction: column; height: 100%; min-height: 0; background: var(--panel); }
  .scroll { flex: 1; min-height: 0; overflow-y: auto; display: grid; grid-template-columns: minmax(0, 1fr); gap: 14px; align-content: start; padding: 16px; }
  /* Short fields two per row; texts, lists, sizes and inputs use the full width. */
  .fields { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 10px 12px; align-items: start; }
  .wide { grid-column: 1 / -1; }
  dialog { width: min(94vw, 860px); max-height: 84dvh; color: inherit; }
  dialog::backdrop { background: #000a; }
  .picker-head { display: flex; justify-content: space-between; align-items: center; }
  details { border: 1px solid var(--line); border-radius: 8px; }
  summary { cursor: pointer; padding: 10px 12px; display: flex; gap: 10px; align-items: baseline; }
  summary .muted { flex: 1; font-size: 0.8rem; }
  details > .fields { padding: 0 12px 12px; }
  .shapes { display: flex; flex-wrap: wrap; gap: 6px; }
  .shapes button { flex: 1 0 52px; display: grid; justify-items: center; gap: 4px; padding: 7px 2px 5px; border: 1px solid var(--line); border-radius: 8px; background: var(--field); color: var(--muted); font-size: 0.76rem; }
  .shapes button.on { border-color: var(--accent); background: var(--accent-soft); color: var(--text); }
  .shapes .box { height: 22px; display: grid; place-items: center; }
  .shapes i { display: block; border: 1.5px solid currentColor; border-radius: 2px; }
  .shapes i.free { border-style: dashed; }
  .seg { justify-self: start; }
  .field-error { margin: 0; font-size: 0.85rem; }
  .fields > .field-error { grid-column: 1 / -1; }
  .field [aria-invalid="true"] { border-color: var(--bad); }
  .add input { width: 1px; border: 0; }
  .label { color: var(--muted); font-size: 0.78rem; }
  .check { align-self: end; padding-bottom: 8px; }
  .short { min-height: 54px; }
  .size { display: flex; align-items: center; gap: 6px; }
  .size input { width: 96px; }
  .examples { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
  .examples .chip { padding: 1px 7px; font-size: 0.72rem; }
  .row { display: flex; gap: 8px; margin-top: -4px; }
  .slot { display: flex; flex-wrap: wrap; gap: 8px; }
  .thumb { position: relative; width: 76px; height: 76px; display: grid; place-items: center; border: 1px solid var(--line); border-radius: 8px; background: var(--field); overflow: hidden; font-size: 0.7rem; text-align: center; }
  .thumb img { width: 100%; height: 100%; object-fit: cover; }
  .thumb.add { cursor: pointer; font-size: 1.4rem; color: var(--muted); }
  .thumb.add:focus-within { outline: 2px solid var(--accent); outline-offset: 2px; }
  .remove { position: absolute; top: 2px; right: 2px; padding: 0 4px; border-radius: 6px; background: rgb(0 0 0 / 0.6); }
  .corner { position: absolute; top: 2px; left: 2px; padding: 0 4px; border-radius: 6px; background: rgb(0 0 0 / 0.6); }
  .corner.second { left: 26px; }
  .draw-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .corner.on { color: var(--accent); }
  .role { position: absolute; left: 2px; right: 2px; bottom: 2px; padding: 1px; border: 0; border-radius: 5px; background: rgb(0 0 0 / 0.7); font-size: 0.65rem; }
  .submit { display: flex; flex-wrap: wrap; gap: 10px; padding: 12px 16px; border-top: 1px solid var(--line); background: var(--panel); }
  .count { display: flex; border: 1px solid var(--line); border-radius: 8px; background: var(--field); }
  .count button { width: 30px; border: 0; background: none; color: var(--muted); font-size: 1.1rem; }
  .count input { width: 44px; padding: 0; border: 0; background: none; text-align: center; appearance: textfield; }
  .count input::-webkit-inner-spin-button { appearance: none; }
  .count [aria-invalid="true"] { outline: 1px solid var(--bad); }
  .submit .primary { flex: 1; padding: 10px; }
  .submit :global(.field-error) { flex-basis: 100%; }
  @media (max-width: 900px) {
    .create { height: auto; }
    .scroll { overflow: visible; }
    .submit { position: sticky; bottom: 0; }
  }
</style>
