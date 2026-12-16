// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import Feed from "./Feed.svelte";
import { lab } from "../lib/lab.svelte";
import type { Item, Job, Kind } from "../lib/types";

let app: ReturnType<typeof mount>;
const job = (id: number, state: Job["state"], extra: Partial<Job> = {}): Job => ({ id, kind: "krea.t2i", worker: "krea", params: { prompt: "a lighthouse", width: 1600, height: 900 },
  state, created: 1, started: state === "queued" ? null : 2, finished: null, inputs: [], ...extra });
const item = (id: number, job_id: number): Item => ({ id, job_id, origin: "job", media: "image", mime: "image/png", size: 1, width: 1600, height: 900,
  favorite: false, created: 1, output: 0, url: `/media/${id}`, thumb: `/thumbs/${id}` });
const kind = (id: string, inputs: Kind["inputs"] = []): Kind => ({ id, title: id === "krea.t2i" ? "Krea 2 · text to image" : "Qwen · edit", form: id.split(".")[0],
  params: {}, inputs, output: "image", max_runtime_s: 1, worker: "w", available: true, reason: null });
const button = (name: string) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === name)!;
const show = () => { app = mount(Feed, { target: document.body }); flushSync(); };

beforeEach(() => {
  lab.kinds = [kind("krea.t2i"), kind("qwen.edit", [{ field: "images", media: ["image"], min: 1, max: 2 }])];
  lab.jobs = []; lab.recent = []; lab.draft = null; lab.open = null; lab.scheduler = { paused: false, worker: null };
});
afterEach(async () => { await unmount(app); document.body.replaceChildren(); vi.restoreAllMocks(); });

it("shows a running batch as one row: results, the running step and the waiting places", () => {
  lab.jobs = [job(2, "running", { progress: { step: 5, total: 20 } }), job(3, "queued"), job(1, "done", { finished: 9 })];
  lab.recent = [item(10, 1)];
  const cancel = vi.spyOn(lab, "cancel").mockResolvedValue(undefined);
  show();
  const rows = document.querySelectorAll("article");
  expect(rows).toHaveLength(1);
  expect(rows[0].querySelector(".head")!.textContent).toContain("Krea 2 · text to image");
  expect(rows[0].querySelector(".head")!.textContent).toContain("a lighthouse");
  expect(rows[0].querySelector(".state")!.textContent).toContain("2 of 3 · Step 5/20");
  expect([...rows[0].querySelectorAll(".tiles > *")].map((t) => t.textContent!.trim().replace(/\s+/g, " "))).toEqual(["☆", "Step 5/20", "Queued"]);
  flushSync(() => rows[0].querySelector<HTMLButtonElement>('[aria-label="image 10"]')!.click());
  expect(lab.open?.id).toBe(10);
  flushSync(() => button("Cancel").click());
  expect(cancel).not.toHaveBeenCalled();
  const warning = document.querySelector('[role="alert"]')!;
  expect(warning.textContent).toMatch(/2 job.*Step 5\/20.*cannot resume/is);
  expect(document.activeElement?.textContent).toBe("Keep running");
  flushSync(() => button("Keep running").click());
  expect(cancel).not.toHaveBeenCalled();
  flushSync(() => button("Cancel").click());
  flushSync(() => button("Confirm cancellation").click());
  expect(cancel.mock.calls.map(([j]) => j.id)).toEqual([2, 3]);
});

it("links the output of a waiting batch into another job kind", () => {
  lab.jobs = [job(2, "queued"), job(3, "queued"), job(4, "queued")];
  show();
  flushSync(() => button("Use output").click());
  flushSync(() => button("Qwen · edit · images").click());
  expect(lab.draft).toEqual({ kind: "qwen.edit", inputs: { images: [{ job: 2, output: 0 }, { job: 3, output: 0 }] } });
  expect(lab.screen).toBe("create");
});

it("shows the full error of a failed job and runs it again", () => {
  const failed = job(7, "failed", { finished: 3, error: "The full error includes the checkpoint path and instructions for recovery." });
  lab.jobs = [failed, job(6, "done", { finished: 3 })];
  lab.recent = [item(10, 6)];
  const retry = vi.spyOn(lab, "retryAll").mockResolvedValue(undefined);
  show();
  expect(document.querySelector(".error")!.textContent).toBe(failed.error);
  flushSync(() => button("Run again").click());
  expect(retry).toHaveBeenCalledExactlyOnceWith([failed]); // one request, and not the job that is done
  flushSync(() => button("Reuse settings").click());
  expect(lab.draft).toEqual({ kind: "krea.t2i", params: failed.params, inputs: {} });
});

it("leaves training jobs and finished jobs without results out", () => {
  lab.jobs = [job(1, "done"), job(2, "running", { kind: "moss.train", created: 2 })];
  show();
  expect(document.querySelectorAll("article")).toHaveLength(0);
  expect(document.body.textContent).toContain("Results show here");
});

it("removes a single waiting job immediately but confirms a waiting batch", () => {
  lab.jobs = [job(1, "queued")];
  const cancel = vi.spyOn(lab, "cancel").mockResolvedValue(undefined);
  show();
  flushSync(() => button("Cancel").click());
  expect(cancel).toHaveBeenCalledOnce();
  flushSync(() => { lab.jobs = [job(2, "queued"), job(3, "queued")]; });
  flushSync(() => button("Cancel").click());
  expect(cancel).toHaveBeenCalledOnce();
  expect(document.querySelector('[role="alert"]')!.textContent).toContain("2 jobs");
});
