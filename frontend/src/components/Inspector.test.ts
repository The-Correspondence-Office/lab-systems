// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { mount, unmount } from "svelte";
import { lab } from "../lib/lab.svelte";
import type { Item, Job } from "../lib/types";
import Inspector from "./Inspector.svelte";

const item: Item = { id: 7, job_id: 6, kind: "edit", origin: "job", media: "image", mime: "image/png", size: 10, favorite: false, created: 0, output: 0, url: "/7", thumb: null };
const job: Job = { id: 6, kind: "edit", worker: "w", state: "done", created: 0, started: null, finished: null,
  params: { prompt: "add stars", seed: 12345 }, inputs: [{ field: "images", position: 0, source_job: 2, source_output: 1 }] };
const button = (text: string) => [...document.querySelectorAll("button")].find(b => b.textContent.includes(text));
let app: ReturnType<typeof mount>;
afterEach(async () => { await unmount(app); vi.restoreAllMocks(); lab.kinds = []; });

it("shows the result settings and inspects the exact source output with its prompt", async () => {
  const source = { ...item, id: 3, output: 1, job_id: 2, url: "/3" };
  vi.spyOn(lab.api, "item").mockResolvedValue({ ...item, job });
  vi.spyOn(lab.api, "job").mockResolvedValue({ ...job, id: 2, params: { prompt: "night sky" }, outputs: [source] });
  const inspect = vi.fn();
  app = mount(Inspector, { target: document.body, props: { item, inspect } });
  await vi.waitFor(() => expect(document.body.textContent).toContain("night sky"));
  expect(document.body.textContent).toContain("add stars");
  expect(document.body.textContent).toContain("12345");
  button("Inspect source")!.click();
  expect(inspect).toHaveBeenCalledWith(source);
});

it("can reuse the original job even if its source preview fails", async () => {
  vi.spyOn(lab.api, "item").mockResolvedValue({ ...item, job });
  vi.spyOn(lab.api, "job").mockRejectedValue(new Error());
  const compose = vi.spyOn(lab, "compose").mockImplementation(() => {});
  app = mount(Inspector, { target: document.body, props: { item, inspect: vi.fn() } });
  await vi.waitFor(() => expect(document.body.textContent).toContain("Input unavailable"));
  button("Reuse settings")!.click();
  expect(compose).toHaveBeenCalledWith({ kind: "edit", params: job.params, inputs: { images: [{ job: 2, output: 1 }] } });
});

it("offers compatible input actions but no reuse for uploads", () => {
  lab.kinds = [{ id: "edit", title: "Edit", form: "edit", params: {}, output: "image", worker: "w", max_runtime_s: 10, available: true, reason: null,
    inputs: [{ field: "images", media: ["image"], min: 1, max: 2 }] }];
  const compose = vi.spyOn(lab, "compose").mockImplementation(() => {});
  app = mount(Inspector, { target: document.body, props: { item: { ...item, origin: "upload", job_id: null, kind: undefined }, inspect: vi.fn() } });
  expect(button("Reuse settings")).toBeUndefined();
  button("Edit · images")!.click();
  expect(compose).toHaveBeenCalledWith({ kind: "edit", inputs: { images: [{ item: 7 }] } });
});
