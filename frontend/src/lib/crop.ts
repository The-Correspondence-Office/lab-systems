// Crop geometry for start frames: a rect of a fixed aspect, in source pixels.

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** "16:9" -> 1.777…; anything else (for example "free") -> null. */
export function parseAspect(value: unknown): number | null {
  const m = typeof value === "string" ? /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(value) : null;
  return m ? Number(m[1]) / Number(m[2]) : null;
}

/**
 * The crop of the given aspect: at zoom 1 the largest rect that fits, smaller by the zoom factor.
 * center is where the crop's middle should be, as a fraction of the image; the rect stays inside.
 */
export function cropRect(width: number, height: number, aspect: number, zoom: number, center: { x: number; y: number }): Rect {
  let w = Math.min(width, height * aspect);
  let h = w / aspect;
  w = Math.round(w / Math.max(zoom, 1));
  h = Math.round(h / Math.max(zoom, 1));
  const clamp = (v: number, size: number, limit: number) => Math.round(Math.min(Math.max(v - size / 2, 0), limit - size));
  return { x: clamp(center.x * width, w, width), y: clamp(center.y * height, h, height), w, h };
}
