// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import Library from "./Library.svelte";
import { lab } from "../lib/lab.svelte";
import type { Item } from "../lib/types";

let app: ReturnType<typeof mount>;
const image: Item = { id: 1, job_id: null, origin: "upload", media: "image", mime: "image/png", size: 10, favorite: false, created: 0, output: 0, url: "/image", thumb: null };
const button = (text: string) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === text)!;
beforeEach(() => { lab.items = []; lab.kinds = []; lab.loaded = true; lab.open = null; lab.draft = null; lab.filter = { origin: "job", media: "video" }; });
afterEach(async () => { await unmount(app); document.body.replaceChildren(); vi.restoreAllMocks(); });

it("takes the user from a successful upload to unfiltered Uploads", async () => {
  vi.spyOn(lab, "upload").mockResolvedValue([image]);
  const filter = vi.spyOn(lab, "setFilter").mockResolvedValue(undefined);
  app = mount(Library, { target: document.body }); flushSync();
  expect(button("Videos").getAttribute("aria-pressed")).toBe("true");
  const input = document.querySelector<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(input, "files", { value: [new File(["image"], "image.png"), new File(["image"], "second.png")] });
  input.dispatchEvent(new Event("change", { bubbles: true }));
  await vi.waitFor(() => expect(document.querySelector("[role=status]")).not.toBeNull(), { interval: 2, timeout: 100 }); flushSync();
  expect(document.querySelector('[role="status"]')?.textContent).toContain("Uploaded 1 file. 1 file could not be uploaded.");
  flushSync(() => button("View uploads").click());
  expect(filter).toHaveBeenCalledExactlyOnceWith({ origin: "upload" });
});

it("puts deletion behind Cleanup and confirms it in place", () => {
  lab.filter = { origin: "job" }; lab.items = [{ ...image, origin: "job" }];
  const prune = vi.spyOn(lab, "prune").mockResolvedValue(undefined);
  app = mount(Library, { target: document.body }); flushSync();
  const cleanup = document.querySelector("details")!;
  expect(cleanup.open).toBe(false);
  expect(cleanup.querySelector("summary")?.textContent).toBe("Cleanup");
  cleanup.open = true;
  flushSync(() => button("Delete all but favorites").click());
  expect(cleanup.querySelector('[role="alert"]')!.textContent).toContain("pages not loaded");
  expect(cleanup.textContent).toContain("unselected takes");
  expect(prune).not.toHaveBeenCalled();
  flushSync(() => button("Keep them").click());
  flushSync(() => button("Delete all but favorites").click());
  flushSync(() => button("Delete them").click());
  expect(prune).toHaveBeenCalledOnce();
});

it("selects on the tile, then uses, favorites or deletes the selection after a confirmation", async () => {
  lab.filter = { origin: "job" };
  lab.items = [{ ...image, id: 2, origin: "job" }, { ...image, id: 1, origin: "job", favorite: true }];
  lab.kinds = [{ id: "qwen.edit", title: "Qwen · edit", form: "qwen", params: {}, output: "image", max_runtime_s: 1, worker: "w", available: true, reason: null,
    inputs: [{ field: "images", media: ["image"], min: 1, max: 4 }] }];
  const remove = vi.spyOn(lab, "remove").mockResolvedValue(true);
  const favorite = vi.spyOn(lab, "favorite").mockResolvedValue(undefined);
  app = mount(Library, { target: document.body }); flushSync();
  const pick = (id: number) => flushSync(() => document.querySelector<HTMLButtonElement>(`[aria-label="Select image ${id}"]`)!.click());
  expect(document.querySelector('[role="toolbar"]')).toBeNull();
  pick(2);
  flushSync(() => document.querySelector<HTMLButtonElement>('[aria-label="image 1, favorite"]')!.click()); // a click on a tile now selects
  expect(lab.open).toBeNull();
  expect(document.querySelector('[role="toolbar"]')!.textContent).toContain("2 selected");
  flushSync(() => button("Favorite").click());
  await vi.waitFor(() => { flushSync(); expect(document.querySelector('[role="toolbar"]')).toBeNull(); });
  expect(favorite.mock.calls.map(([i]) => i.id)).toEqual([2]); // not the one that is a favorite already
  pick(2); pick(1);
  flushSync(() => button("Delete").click());
  expect(document.querySelector('[role="toolbar"]')!.textContent).toContain("character references");
  expect(remove).not.toHaveBeenCalled();
  flushSync(() => button("Delete").click());
  await vi.waitFor(() => expect(remove).toHaveBeenCalledTimes(2));
  pick(1);
  flushSync(() => button("Qwen · edit · images").click());
  expect(lab.draft).toEqual({ kind: "qwen.edit", inputs: { images: [{ item: 1 }] } });
});

it("filters by model and searches prompts after a pause in typing", () => {
  vi.useFakeTimers();
  lab.filter = { origin: "job" };
  lab.kinds = [{ id: "krea.t2i", title: "Krea 2 · text to image", form: "krea", params: {}, inputs: [], output: "image", max_runtime_s: 1, worker: "w", available: true, reason: null }];
  const filter = vi.spyOn(lab, "setFilter").mockImplementation(async (f) => { lab.filter = f; });
  app = mount(Library, { target: document.body }); flushSync();
  const model = document.querySelector<HTMLSelectElement>('select[aria-label="Model"]')!;
  flushSync(() => { model.value = "krea.t2i"; model.dispatchEvent(new Event("change", { bubbles: true })); });
  expect(filter).toHaveBeenLastCalledWith({ origin: "job", kind: "krea.t2i" });
  const search = document.querySelector<HTMLInputElement>('input[type="search"]')!;
  flushSync(() => { search.value = " fox "; search.dispatchEvent(new Event("input", { bubbles: true })); });
  expect(filter).toHaveBeenCalledTimes(1);
  vi.advanceTimersByTime(300);
  expect(filter).toHaveBeenLastCalledWith({ origin: "job", kind: "krea.t2i", q: "fox" });
  vi.useRealTimers();
});

it("does not offer Cleanup until the selected results have loaded", async () => {
  lab.filter = { origin: "upload" }; lab.items = [image];
  let arrive!: (page: { items: Item[]; next: null }) => void;
  vi.spyOn(lab.api, "items").mockReturnValue(new Promise((resolve) => { arrive = resolve; }));
  app = mount(Library, { target: document.body }); flushSync();
  flushSync(() => button("Results").click());
  expect(document.querySelector("details")).toBeNull();
  arrive({ items: [{ ...image, origin: "job" }], next: null });
  await vi.waitFor(() => expect(document.querySelector("summary")?.textContent).toBe("Cleanup"));
});

it("keeps the search clear when Create changes the filter during a search", async () => {
  let finish!: () => void;
  const pending = new Promise<void>(resolve => { finish = resolve; });
  const filter = vi.spyOn(lab, "setFilter").mockImplementation(f => { lab.filter = f; return pending; });
  app = mount(Library, { target: document.body }); flushSync();
  const search = document.querySelector<HTMLInputElement>('input[type="search"]')!;
  vi.useFakeTimers();
  flushSync(() => { search.value = " fox "; search.dispatchEvent(new Event("input", { bubbles: true })); });
  await vi.advanceTimersByTimeAsync(300);
  vi.useRealTimers();
  flushSync(() => { lab.filter = { origin: "job", kind: "fdanyone.views" }; });
  expect(filter).toHaveBeenCalledOnce();
  finish();
  await new Promise(resolve => setTimeout(resolve, 0)); flushSync();
  expect(search.value).toBe("");
});
