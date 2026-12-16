// Mask and annotation drawing: the geometry and the slot changes, for edit targets and for mask slots
// that draw on another slot (draw.on).
import type { JobInput } from "./api";

export interface Point {
  x: number;
  y: number;
}

/** A point on the shown (scaled) image, in pixels of the image itself. */
export function toImage(p: Point, shown: { w: number; h: number }, natural: { w: number; h: number }): Point {
  return { x: (p.x * natural.w) / shown.w, y: (p.y * natural.h) / shown.h };
}

export type DrawMode = "mask" | "annotation";

export function drawModeLabel(mode: DrawMode, hasMask = false): string {
  return mode === "annotation" ? "Draw annotation" : hasMask ? "Edit mask" : "Create mask";
}

type Inputs = Record<string, JobInput[]>;

const annotated = (inputs: Inputs, field: string, sourceField: string) =>
  inputs[field]?.[0]?.role === "annotated_target" && !!inputs[sourceField]?.length;

const references = (list: JobInput[]) =>
  list.filter((e) => e.role !== "mask").map((e) => ({ ...e, role: "reference" }));

/** The target first, then the new mask, then the references (the order the worker expects). A mask on
 *  an annotated target goes with the clean original: the worker takes one control at a time. */
export function withMask(inputs: Inputs, field: string, maskItem: number, sourceField: string): Inputs {
  const [target, ...rest] = inputs[field] ?? [];
  const clean = annotated(inputs, field, sourceField) ? inputs[sourceField][0] : target;
  const out = { ...inputs, [field]: [{ ...clean, role: "edit_target" }, { item: maskItem, role: "mask" }, ...references(rest)] };
  if (sourceField in inputs) out[sourceField] = [];
  return out;
}

/** Only an explicit mask role counts; the second entry can be a normal reference. */
export function existingMask(inputs: Inputs, field: string): JobInput | undefined {
  return inputs[field]?.slice(1).find((entry) => entry.role === "mask");
}

/** The entry to draw on: the clean original once the target carries an annotation, else the target. */
export function drawBase(inputs: Inputs, field: string, sourceField: string): JobInput | undefined {
  const target = inputs[field]?.[0];
  if (target?.role === "mask") return undefined;
  return annotated(inputs, field, sourceField) ? inputs[sourceField][0] : target;
}

/** The annotated image becomes the target; the clean original goes to (or stays in) the source slot. */
export function withAnnotation(inputs: Inputs, field: string, annotatedItem: number, sourceField: string): Inputs {
  const [target, ...rest] = inputs[field] ?? [];
  const { role: _role, crop: _crop, ...original } = target;
  const source = annotated(inputs, field, sourceField) ? inputs[sourceField] : [original];
  return { ...inputs, [field]: [{ item: annotatedItem, role: "annotated_target" }, ...references(rest)], [sourceField]: source };
}

// A saved mask's grayscale level is its coverage. Use that coverage as alpha in a tinted preview.
export function tintMask(pixels: Uint8ClampedArray, [red, green, blue]: readonly [number, number, number]) {
  for (let i = 0; i < pixels.length; i += 4) {
    const gray = 0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2];
    pixels[i + 3] = Math.round(gray * pixels[i + 3] / 255);
    pixels[i] = red;
    pixels[i + 1] = green;
    pixels[i + 2] = blue;
  }
}

type DrawSpec = { source?: string; on?: string };

/** The entry to draw a mask on: the first entry of draw.on, else the edit target. */
export function maskBase(inputs: Inputs, field: string, draw: DrawSpec): JobInput | undefined {
  return draw.on ? inputs[draw.on]?.[0] : drawBase(inputs, field, draw.source ?? "");
}

/** The mask drawn earlier: the slot's own entry with draw.on, else the edit target's mask entry. */
export function drawnMask(inputs: Inputs, field: string, draw: DrawSpec): JobInput | undefined {
  return draw.on ? inputs[field]?.[0] : existingMask(inputs, field);
}

export function withDrawnMask(inputs: Inputs, field: string, maskItem: number, draw: DrawSpec): Inputs {
  return draw.on ? { ...inputs, [field]: [{ item: maskItem }] } : withMask(inputs, field, maskItem, draw.source ?? "");
}

/** The first frame of a video as an image URL (an object URL; revoke it when done). */
export async function firstFrame(url: string, timeoutMs = 15000): Promise<string> {
  const video = document.createElement("video");
  Object.assign(video, { muted: true, playsInline: true, preload: "auto", crossOrigin: "anonymous" });
  // Seeking also makes Safari decode a frame; loadeddata alone may never come there.
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("the video's first frame did not load")), timeoutMs);
    video.onerror = () => { clearTimeout(timer); reject(new Error("the video cannot be shown")); };
    video.onseeked = () => { clearTimeout(timer); resolve(); };
    video.onloadedmetadata = () => { video.currentTime = 0.001; };
    video.src = url;
  });
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d")!.drawImage(video, 0, 0);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("the first frame cannot be read");
  return URL.createObjectURL(blob);
}
