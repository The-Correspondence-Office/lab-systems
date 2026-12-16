import { describe, expect, it } from "vitest";
import { describeGPU, describeJob, duration } from "./progress";
import type { Job } from "./types";

const job = (extra: Partial<Job>): Job => ({
  id: 1, kind: "mock.image", worker: "mock", params: {}, state: "queued", created: 0, started: null, finished: null, inputs: [], ...extra,
});

describe("job status", () => {
  it("formats durations", () => {
    expect(duration(4_000)).toBe("4 s");
    expect(duration(95_000)).toBe("1 min 35 s");
    expect(duration(3_600_000)).toBe("60 min");
  });

  it("describes each state", () => {
    expect(describeJob(job({}), 0)).toEqual({ label: "Queued", percent: null });
    expect(describeJob(job({ state: "starting", started: 0 }), 5_000)).toEqual({ label: "Starting the worker · 5 s", percent: null });
    expect(describeJob(job({ state: "running", started: 0, progress: { step: 5, total: 20, stage: "sampling" } }), 10_000))
      .toEqual({ label: "Sampling 5/20 · about 30 s left", percent: 25 });
    expect(describeJob(job({ state: "running", started: 0 }), 10_000)).toEqual({ label: "Running · 10 s", percent: null });
    expect(describeJob(job({ state: "done", started: 0, finished: 61_000 }), 0)).toEqual({ label: "Done in 1 min 1 s", percent: 100 });
    expect(describeJob(job({ state: "failed", error: "boom" }), 0)).toEqual({ label: "Failed: boom", percent: null });
    expect(describeJob(job({ state: "cancelled" }), 0)).toEqual({ label: "Cancelled", percent: null });
  });
});

describe("describeGPU", () => {
  it("says what holds the GPU", () => {
    expect(describeGPU({ paused: false, worker: null })).toBe("GPU free");
    expect(describeGPU({ paused: false, worker: "h3" })).toBe("h3 on the GPU");
    expect(describeGPU({ paused: true, worker: "h3" })).toBe("Freeing the GPU");
    expect(describeGPU({ paused: true, worker: null })).toBe("GPU free");
  });
});
