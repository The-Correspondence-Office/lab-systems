import { describe, expect, it } from "vitest";
import { boxBetween, promptSummary, toPixel, withPrompts } from "./prompts";

const shown = { left: 10, top: 20, width: 200, height: 100 };
const natural = { w: 400, h: 200 };

describe("segmentation prompts", () => {
  it("maps a pointer position to source pixels inside the image", () => {
    expect(toPixel({ x: 110, y: 70 }, shown, natural)).toEqual({ x: 200, y: 100 });
    expect(toPixel({ x: 0, y: 500 }, shown, natural)).toEqual({ x: 0, y: 199 });
  });

  it("makes a box from two corners in any order, and none from a click", () => {
    expect(boxBetween({ x: 50, y: 80 }, { x: 10, y: 20 })).toEqual({ x: 10, y: 20, w: 40, h: 60 });
    expect(boxBetween({ x: 10, y: 20 }, { x: 12, y: 60 })).toBeNull();
  });

  it("stores boxes and points on the entry and drops empty lists", () => {
    const entry = { item: 3, crop: { x: 0, y: 0, w: 1, h: 1 }, boxes: [{ x: 1, y: 1, w: 9, h: 9 }] };
    const points = [{ x: 4, y: 5, positive: false }];
    expect(withPrompts(entry, [], points)).toEqual({ item: 3, crop: entry.crop, points });
    expect(promptSummary(withPrompts(entry, entry.boxes, [...points, ...points]))).toBe("1 box · 2 points");
    expect(promptSummary({ item: 3 })).toBe("");
  });
});
