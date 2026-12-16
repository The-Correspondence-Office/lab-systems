// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { mount, unmount } from "svelte";
import { lab } from "../lib/lab.svelte";
import type { Item } from "../lib/types";
import ResultInput from "./ResultInput.svelte";

const image = { id: 3, output: 1, media: "image", thumb: "/thumbs/3", url: "/media/3" } as Item;
afterEach(() => vi.restoreAllMocks());

it("shows the selected output and prompt of a linked job", async () => {
  vi.spyOn(lab.api, "job").mockResolvedValue({ id: 4, kind: "zimage.t2i", state: "done", worker: "zimage", created: 0, started: 0, finished: 1, inputs: [], outputs: [image], params: { prompt: "silver robot" } });
  const app = mount(ResultInput, { target: document.body, props: { input: { field: "image", source_job: 4, source_output: 1, position: 0 } } });
  try {
    await vi.waitFor(() => expect(document.body.textContent).toContain("silver robot"));
    expect(document.querySelector("img")?.getAttribute("src")).toBe(image.thumb);
  } finally { await unmount(app); }
});

it("shows a saved input with its reference role", async () => {
  vi.spyOn(lab.api, "item").mockResolvedValue(image);
  const app = mount(ResultInput, { target: document.body, props: { input: { field: "reference", data: { role: "style" }, item_id: 3, position: 0, source_output: 0 } } });
  try {
    await vi.waitFor(() => expect(document.querySelector("img")).not.toBeNull());
    expect(document.body.textContent).toContain("style");
  } finally { await unmount(app); }
});

it("plays a video reference in the panel", async () => {
  vi.spyOn(lab.api, "item").mockResolvedValue({ ...image, media: "video" });
  const app = mount(ResultInput, { target: document.body, props: { input: { field: "video", item_id: 3, position: 0, source_output: 0 } } });
  try {
    await vi.waitFor(() => expect(document.querySelector("video[controls]")?.getAttribute("src")).toBe(image.url));
  } finally { await unmount(app); }
});
