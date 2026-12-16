// The Create feed: jobs that were queued together are one batch (one row of results).
import type { Item, Job } from "./types";

export type BatchState = "running" | "queued" | "done" | "failed" | "cancelled";

export interface Batch {
  key: string;
  kind: string;
  jobs: Job[]; // oldest first, so tiles keep their place while the batch runs
  state: BatchState;
}

function stateOf(jobs: Job[]): BatchState {
  const has = (...states: Job["state"][]) => jobs.some((j) => states.includes(j.state));
  return has("running", "starting") ? "running" : has("queued") ? "queued" : has("done") ? "done" : has("failed") ? "failed" : "cancelled";
}

/** Groups jobs by kind and creation time ("count 4" is one batch). Batches keep the order of their first job in the list. */
export function batches(jobs: Job[]): Batch[] {
  const groups = new Map<string, Job[]>();
  for (const job of jobs) {
    const key = `${job.kind}:${job.created}`;
    groups.set(key, [...(groups.get(key) ?? []), job]);
  }
  return [...groups].map(([key, list]) => {
    const sorted = [...list].sort((a, b) => a.id - b.id);
    return { key, kind: sorted[0].kind, jobs: sorted, state: stateOf(sorted) };
  });
}

/** The outputs of each job, in output order. */
export function outputsByJob(items: Item[]): Map<number, Item[]> {
  const out = new Map<number, Item[]>();
  for (const item of items) {
    if (item.job_id === null) continue;
    out.set(item.job_id, [...(out.get(item.job_id) ?? []), item]);
  }
  for (const list of out.values()) list.sort((a, b) => a.output - b.output);
  return out;
}

/** A batch is shown while it has something to show or to repeat: a result, an error or cancelled settings. */
export function visible(batch: Batch, outputs: Map<number, Item[]>): boolean {
  return batch.state === "running" || batch.state === "queued" || batch.state === "failed" || batch.state === "cancelled" || batch.kind === "ace.transcribe" || batch.jobs.some((j) => outputs.has(j.id));
}
