import { describe, expect, it } from "vitest";
import { addInputs, materialDraft, linkedDraft, reuseDraft, targetsFor } from "./handoff";
import type { Kind } from "./types";

const kind = (id: string, inputs: Kind["inputs"], available = true): Kind => ({
  id, title: id, form: "mock", params: {}, inputs, output: "image", max_runtime_s: 1, worker: "w", available, reason: null,
});

describe("hand-off targets", () => {
  const kinds = [
    kind("h3.i2v", [{ field: "start_image", media: ["image"], min: 1, max: 1 }]),
    kind("h3.ref2va", [{ field: "refs", media: ["image", "video", "audio"], min: 0, max: 3 }]),
    kind("krea.t2i", []),
    kind("qwen.edit", [{ field: "image", media: ["image"], min: 1, max: 3 }], false),
  ];

  it("lists slots that accept every selected item", () => {
    expect(targetsFor(kinds, ["image"]).map((t) => `${t.kind.id}.${t.field}`))
      .toEqual(["h3.i2v.start_image", "h3.ref2va.refs", "qwen.edit.image"]);
    expect(targetsFor(kinds, ["image", "image"]).map((t) => t.kind.id)).toEqual(["h3.ref2va", "qwen.edit"]);
    expect(targetsFor(kinds, ["image", "audio"]).map((t) => t.kind.id)).toEqual(["h3.ref2va"]);
    expect(targetsFor(kinds, [])).toEqual([]);
  });

  it("keeps unavailable kinds, marked", () => {
    const edit = targetsFor(kinds, ["image"]).find((t) => t.kind.id === "qwen.edit");
    expect(edit?.kind.available).toBe(false);
  });
});

describe("linked hand-off from queued jobs", () => {
  it("puts output 0 of each job into the slot, up to its limit", () => {
    const refs = { kind: { id: "h3.ref2va" } as Kind, field: "images" };
    expect(linkedDraft(refs, [4, 5])).toEqual({ kind: "h3.ref2va", inputs: { images: [{ job: 4, output: 0 }, { job: 5, output: 0 }] } });
  });
});

describe("adding inputs to a filled form", () => {
  const slots = [
    { field: "images", media: ["image"], min: 0, max: 3 },
    { field: "start_image", media: ["image"], min: 1, max: 1 },
  ] as Kind["inputs"];

  it("appends to a slot, skips duplicates and keeps the limit", () => {
    const current = { images: [{ item: 1 }] };
    expect(addInputs(current, { images: [{ item: 2 }] }, slots)).toEqual({ images: [{ item: 1 }, { item: 2 }] });
    expect(addInputs(current, { images: [{ item: 1 }, { item: 2 }] }, slots).images).toEqual([{ item: 1 }, { item: 2 }]);
    expect(addInputs({ images: [{ item: 1 }, { item: 2 }, { item: 3 }] }, { images: [{ item: 4 }] }, slots).images.map((i) => i.item))
      .toEqual([1, 2, 3]);
    expect(addInputs({ images: [{ job: 5, output: 0 }] }, { images: [{ job: 5, output: 0 }] }, slots).images).toHaveLength(1);
  });

  it("replaces the entry of a one-entry slot", () => {
    expect(addInputs({ start_image: [{ item: 1 }] }, { start_image: [{ item: 2 }] }, slots)).toEqual({ start_image: [{ item: 2 }] });
  });
});

describe("reuseDraft", () => {
  it("repeats a job with its params and its inputs in slot order", () => {
    const draft = reuseDraft({ id: 5, kind: "qwen.edit", worker: "w", params: { prompt: "p" }, state: "done", created: 1, started: 2, finished: 3,
      inputs: [
        { field: "images", position: 1, source_job: 4, source_output: 1 },
        { field: "images", position: 0, item_id: 9, source_output: 0, data: { role: "target" } },
      ] });
    expect(draft).toEqual({ kind: "qwen.edit", params: { prompt: "p" },
      inputs: { images: [{ item: 9, role: "target" }, { job: 4, output: 1 }] } });
  });
});

it("only offers reconstruction for one 4DAnyone views result", () => {
  const kinds = [kind("fdanyone.reconstruct", [{ field: "views", source_kind: "fdanyone.views", media: ["scene"], min: 1, max: 1 }])];
  const views = { media: "scene", kind: "fdanyone.views" } as const;
  expect(targetsFor(kinds, [views])).toEqual([{ kind: kinds[0], field: "views" }]);
  expect(targetsFor(kinds, [views, views])).toEqual([]);
  for (const source of ["worldmirror.video", "fdanyone.reconstruct", undefined]) {
    expect(targetsFor(kinds, [{ media: "scene", kind: source }])).toEqual([]);
  }
});

it("selects Tatami maps by output number, even if the height map is gone", () => {
  const maps = [4, 3, 1, 0].map(output => ({ id: output + 10, output }));
  expect(materialDraft(maps)?.inputs).toEqual({
    basecolor: [{ item: 10 }], normal: [{ item: 11 }], roughness: [{ item: 13 }], ao: [{ item: 14 }],
  });
  expect(materialDraft(maps.slice(1))).toBeUndefined();
});
