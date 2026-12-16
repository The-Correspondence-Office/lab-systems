// Boxes and click points for segmentation (SAM 3), stored on an input entry in source pixels.
import type { Rect } from "./crop";

export interface Point {
  x: number;
  y: number;
  positive: boolean;
}

const MIN_BOX = 4; // px: a shorter drag is a click, not a box

/** A pointer position (client px) as a pixel of the source, given where the source is shown. */
export function toPixel(p: { x: number; y: number }, shown: { left: number; top: number; width: number; height: number },
  natural: { w: number; h: number }): { x: number; y: number } {
  const clamp = (v: number, max: number) => Math.min(Math.max(Math.floor(v), 0), max - 1);
  return { x: clamp(((p.x - shown.left) / shown.width) * natural.w, natural.w), y: clamp(((p.y - shown.top) / shown.height) * natural.h, natural.h) };
}

export function boxBetween(a: { x: number; y: number }, b: { x: number; y: number }): Rect | null {
  const box = { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(a.x - b.x), h: Math.abs(a.y - b.y) };
  return box.w >= MIN_BOX && box.h >= MIN_BOX ? box : null;
}

export function withPrompts<T extends Record<string, unknown>>(entry: T, boxes: Rect[], points: Point[]) {
  const { boxes: _b, points: _p, ...rest } = entry;
  return { ...rest, ...(boxes.length ? { boxes } : {}), ...(points.length ? { points } : {}) };
}

export function promptSummary(entry: Record<string, unknown>): string {
  const count = (key: string, one: string) => {
    const n = Array.isArray(entry[key]) ? (entry[key] as unknown[]).length : 0;
    return n ? `${n} ${one}${n === 1 ? "" : one.endsWith("x") ? "es" : "s"}` : "";
  };
  return [count("boxes", "box"), count("points", "point")].filter(Boolean).join(" · ");
}
