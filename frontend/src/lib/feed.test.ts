import { expect, it } from "vitest";
import { batches, outputsByJob, visible } from "./feed";
import type { Item, Job } from "./types";

const job = (id: number, state: Job["state"], created = 1, kind = "krea.t2i"): Job =>
  ({ id, kind, worker: "w", params: {}, state, created, started: null, finished: null, inputs: [] });
const item = (id: number, job_id: number | null, output = 0): Item =>
  ({ id, job_id, origin: "job", media: "image", mime: "image/png", size: 1, favorite: false, created: 1, output, url: "", thumb: null });

it("groups jobs queued together and keeps the list order of each batch's first job", () => {
  // labd order: running, queued, then finished newest first.
  const list = [job(6, "running", 2), job(7, "queued", 2), job(9, "queued", 3, "qwen.edit"), job(5, "done", 2), job(3, "failed", 1), job(2, "cancelled", 1)];
  const out = batches(list);
  expect(out.map((b) => [b.kind, b.state, b.jobs.map((j) => j.id)])).toEqual([
    ["krea.t2i", "running", [5, 6, 7]],
    ["qwen.edit", "queued", [9]],
    ["krea.t2i", "failed", [2, 3]],
  ]);
});

it("names a batch done when a job finished, and cancelled only when nothing else happened", () => {
  expect(batches([job(1, "done"), job(2, "cancelled")])[0].state).toBe("done");
  expect(batches([job(1, "cancelled")])[0].state).toBe("cancelled");
});

it("hides done batches without results, but not active, failed or cancelled ones", () => {
  const outputs = outputsByJob([item(11, 1, 1), item(10, 1, 0), item(12, null)]);
  expect(outputs.get(1)!.map((i) => i.id)).toEqual([10, 11]);
  const [done, empty, cancelled, failed, queued] = [[job(1, "done")], [job(2, "done")], [job(3, "cancelled")], [job(4, "failed")], [job(5, "queued")]]
    .map((jobs) => batches(jobs)[0]);
  expect([done, empty, cancelled, failed, queued].map((b) => visible(b, outputs))).toEqual([true, false, true, true, true]);
});
