import { describe, expect, it } from "vitest";
import { cropRect, parseAspect } from "./crop";

describe("crop geometry", () => {
  it("parses aspects", () => {
    expect(parseAspect("16:9")).toBeCloseTo(16 / 9);
    expect(parseAspect("1:1")).toBe(1);
    expect(parseAspect("free")).toBeNull();
  });

  it("fits the largest rect of the aspect at zoom 1, centered", () => {
    expect(cropRect(1920, 1080, 1, 1, { x: 0.5, y: 0.5 })).toEqual({ x: 420, y: 0, w: 1080, h: 1080 });
    expect(cropRect(1000, 1000, 16 / 9, 1, { x: 0.5, y: 0.5 })).toEqual({ x: 0, y: 219, w: 1000, h: 563 });
  });

  it("zooms around the center and clamps inside the image", () => {
    expect(cropRect(1920, 1080, 1, 2, { x: 0.5, y: 0.5 })).toEqual({ x: 690, y: 270, w: 540, h: 540 });
    expect(cropRect(1920, 1080, 1, 2, { x: 0, y: 0 })).toEqual({ x: 0, y: 0, w: 540, h: 540 });
    expect(cropRect(1920, 1080, 1, 2, { x: 1, y: 1 })).toEqual({ x: 1380, y: 540, w: 540, h: 540 });
  });
});
