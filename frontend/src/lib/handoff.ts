// "Use as input": which job kinds can take the selected items, and in which slot.
import type { JobInput } from "./api";
import type { InputSpec, Job, Kind, Media } from "./types";

export interface Target {
  kind: Kind;
  field: string;
}

export function targetsFor(kinds: Kind[], sources: (Media | { media: Media; kind?: string })[]): Target[] {
  if (!sources.length) return [];
  const items = sources.map(s => typeof s === "string" ? { media: s } : s);
  return kinds.flatMap((kind) => kind.inputs
    .filter((slot) => items.length <= slot.max && items.every(item => slot.media.includes(item.media)
      && (!slot.source_kind || item.kind === slot.source_kind)))
    .map((slot) => ({ kind, field: slot.field })));
}

/** The form prefill for "use the output of these queued jobs": each job's first output, linked. */
export function linkedDraft(target: Target, jobIDs: number[]) {
  return { kind: target.kind.id, inputs: { [target.field]: jobIDs.map((job) => ({ job, output: 0 })) } };
}

const same = (a: JobInput, b: JobInput) =>
  a.item !== undefined ? a.item === b.item : a.job === b.job && (a.output ?? 0) === (b.output ?? 0);

/** "Use as input" into a form that has entries already: append (no duplicates, up to the slot's
 *  limit); a one-entry slot gets the new entry instead. */
export function addInputs(current: Record<string, JobInput[]>, add: Record<string, JobInput[]>, slots: InputSpec[]) {
  const out = { ...current };
  for (const [field, entries] of Object.entries(add)) {
    const max = slots.find((s) => s.field === field)?.max ?? entries.length;
    if (max === 1) {
      out[field] = entries.slice(-1);
      continue;
    }
    const list = [...(current[field] ?? [])];
    for (const e of entries) if (list.length < max && !list.some((x) => same(x, e))) list.push(e);
    out[field] = list;
  }
  return out;
}

/** "Reuse settings": the form prefill that repeats a job, with its params and inputs. */
export function reuseDraft(job: Job) {
  const inputs: Record<string, JobInput[]> = {};
  for (const input of [...job.inputs].sort((a, b) => a.position - b.position)) {
    const source = input.item_id ? { item: input.item_id } : input.source_job ? { job: input.source_job, output: input.source_output } : null;
    if (source) (inputs[input.field] ??= []).push({ ...source, ...input.data });
  }
  return { kind: job.kind, params: job.params, inputs };
}

/** glTF uses the Tatami maps except height. Keep the mesh slot free. */
export function materialDraft(outputs: { id: number; output: number }[]) {
  const inputs: Record<string, JobInput[]> = {};
  for (const [field, index] of Object.entries({ basecolor: 0, normal: 1, roughness: 3, ao: 4 })) {
    const map = outputs.find(o => o.output === index);
    if (!map) return;
    inputs[field] = [{ item: map.id }];
  }
  return { kind: "meshwork.texture", inputs };
}
