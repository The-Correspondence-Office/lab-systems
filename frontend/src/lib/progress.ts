// Human-readable job and GPU status for the queue panel.
import type { Job, SchedulerState } from "./types";

export function duration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  return s % 60 === 0 || m >= 60 ? `${m} min` : `${m} min ${s % 60} s`;
}

export interface Status {
  label: string;
  percent: number | null;
}

export function describeJob(job: Job, now: number): Status {
  const elapsed = now - (job.started ?? now);
  switch (job.state) {
    case "queued":
      return { label: "Queued", percent: null };
    case "starting":
      return { label: `Starting the worker · ${duration(elapsed)}`, percent: null };
    case "running": {
      const p = job.progress;
      if (!p || p.total <= 0) return { label: `Running · ${duration(elapsed)}`, percent: null };
      const stage = p.stage ? p.stage[0].toUpperCase() + p.stage.slice(1) : "Step";
      // The first step includes model loading, so this estimate improves as steps pass.
      const left = p.step > 0 ? ` · about ${duration((elapsed / p.step) * (p.total - p.step))} left` : "";
      return { label: `${stage} ${p.step}/${p.total}${left}`, percent: Math.round((p.step / p.total) * 100) };
    }
    case "done":
      return { label: `Done in ${duration((job.finished ?? now) - (job.started ?? now))}`, percent: 100 };
    case "failed":
      return { label: `Failed: ${job.error ?? "unknown error"}`, percent: null };
    default:
      return { label: "Cancelled", percent: null };
  }
}

/** The state class of a job's dot: good, bad, live or none (waiting, cancelled). */
export const jobDot = (state: Job["state"]) =>
  state === "done" ? "good" : state === "failed" ? "bad" : state === "running" || state === "starting" ? "live" : "";

/** One line about the GPU for the queue panel (the panel says itself that the queue is paused). */
export function describeGPU(s: SchedulerState): string {
  if (!s.worker) return "GPU free";
  return s.paused ? "Freeing the GPU" : `${s.worker} on the GPU`;
}
