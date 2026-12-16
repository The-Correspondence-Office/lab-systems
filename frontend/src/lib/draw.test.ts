import { describe, expect, it } from "vitest";
import { drawBase, drawnMask, existingMask, maskBase, tintMask, toImage, withAnnotation, withDrawnMask, withMask } from "./draw";

describe("drawing helpers", () => {
  it("maps a point on the shown image to image pixels", () => {
    expect(toImage({ x: 50, y: 25 }, { w: 100, h: 50 }, { w: 2000, h: 1000 })).toEqual({ x: 1000, y: 500 });
  });

  it("puts a mask second, after the target, and names the roles", () => {
    const inputs = { images: [{ item: 1 }, { item: 2, role: "reference" }] };
    expect(withMask(inputs, "images", 9, "annotation_source")).toEqual({ images: [{ item: 1, role: "edit_target" }, { item: 9, role: "mask" }, { item: 2, role: "reference" }] });
    // A new mask replaces the old one.
    expect(withMask(withMask(inputs, "images", 9, "annotation_source"), "images", 10, "annotation_source").images.map((i) => i.item)).toEqual([1, 10, 2]);
  });

  it("finds a saved mask by role, not by position", () => {
    const images = [{ item: 1 }, { item: 2, role: "reference" }, { job: 3, output: 1, role: "mask" }];
    expect(existingMask({ images }, "images")).toEqual(images[2]);
    expect(existingMask({ images: images.slice(0, 2) }, "images")).toBeUndefined();
  });

  it("makes black transparent and preserves white and gray mask coverage", () => {
    const pixels = new Uint8ClampedArray([0, 0, 0, 255, 255, 255, 255, 255, 128, 128, 128, 255, 255, 255, 255, 64]);
    tintMask(pixels, [100, 50, 20]);
    expect([...pixels]).toEqual([100, 50, 20, 0, 100, 50, 20, 255, 100, 50, 20, 128, 100, 50, 20, 64]);
  });

  it("replaces the target with the annotated image and keeps the original as the source", () => {
    const inputs = { images: [{ item: 1 }, { item: 2 }] };
    expect(withAnnotation(inputs, "images", 7, "annotation_source")).toEqual({
      images: [{ item: 7, role: "annotated_target" }, { item: 2, role: "reference" }],
      annotation_source: [{ item: 1 }],
    });
  });

  it("draws again on the clean original, not over the old marks", () => {
    const annotated = withAnnotation({ images: [{ item: 1 }] }, "images", 7, "annotation_source");
    expect(drawBase(annotated, "images", "annotation_source")).toEqual({ item: 1 });
    expect(withAnnotation(annotated, "images", 8, "annotation_source")).toEqual({
      images: [{ item: 8, role: "annotated_target" }], annotation_source: [{ item: 1 }],
    });
    expect(drawBase({ images: [{ item: 3 }] }, "images", "annotation_source")).toEqual({ item: 3 });
  });

  it("a mask after an annotation goes back to the clean original (one control at a time)", () => {
    const annotated = withAnnotation({ images: [{ item: 1 }, { item: 2 }] }, "images", 7, "annotation_source");
    expect(withMask(annotated, "images", 9, "annotation_source")).toEqual({
      images: [{ item: 1, role: "edit_target" }, { item: 9, role: "mask" }, { item: 2, role: "reference" }],
      annotation_source: [],
    });
  });

  it("drops a mask when the target gets an annotation (the worker allows only one of them)", () => {
    const masked = withMask({ images: [{ item: 1 }] }, "images", 9, "annotation_source");
    expect(withAnnotation(masked, "images", 7, "annotation_source").images).toEqual([{ item: 7, role: "annotated_target" }]);
  });

  it("draws a mask for another slot on that slot's first entry and replaces the mask", () => {
    const draw = { modes: ["mask" as const], on: "source" };
    const inputs = { source: [{ item: 5 }], mask: [{ job: 7, output: 0 }] };
    expect(maskBase(inputs, "mask", draw)).toEqual({ item: 5 });
    expect(drawnMask(inputs, "mask", draw)).toEqual({ job: 7, output: 0 });
    expect(withDrawnMask(inputs, "mask", 9, draw)).toEqual({ source: [{ item: 5 }], mask: [{ item: 9 }] });
  });

  it("keeps the edit-target behavior without on", () => {
    const draw = { modes: ["mask" as const], source: "annotation_source" };
    const inputs = { images: [{ item: 1 }, { item: 2, role: "mask" }] };
    expect(maskBase(inputs, "images", draw)).toEqual({ item: 1 });
    expect(drawnMask(inputs, "images", draw)).toEqual({ item: 2, role: "mask" });
    expect(withDrawnMask(inputs, "images", 9, draw)).toEqual(withMask(inputs, "images", 9, "annotation_source"));
  });
});
