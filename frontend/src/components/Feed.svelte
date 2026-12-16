<script lang="ts">
  // The results next to the Create form: one row per batch, newest work first.
  import { lab } from "../lib/lab.svelte";
  import { batches, outputsByJob, visible, type Batch } from "../lib/feed";
  import { describeJob } from "../lib/progress";
  import { linkedDraft, reuseDraft, targetsFor, type Target } from "../lib/handoff";
  import { isTrainingKind } from "../lib/training-models";
  import { parseAspect } from "../lib/crop";
  import { ACTIVE, type Item, type Job } from "../lib/types";
  import { requestCancel, cancelWarning } from "./QueuePill.svelte";
  import Tile from "./Tile.svelte";

  let { inspect }: { inspect?: (item: Item) => void } = $props();
  let cancelIds = $state<number[]>([]);
  function dismissCancel() { cancelIds = []; }
  const outputs = $derived(outputsByJob(lab.recent));
  const rows = $derived(batches(lab.jobs.filter((j) => !isTrainingKind(j.kind))).filter((b) => visible(b, outputs)));

  // The lightbox steps through the results in the order of the tiles.
  const shown = $derived(rows.flatMap((b) => b.jobs.flatMap((j) => outputs.get(j.id) ?? [])));

  const title = (b: Batch) => lab.kind(b.kind)?.title ?? b.kind;
  const prompt = (b: Batch) => (typeof b.jobs[0].params.prompt === "string" ? b.jobs[0].params.prompt : "");
  const isActive = (b: Batch) => b.state === "running" || b.state === "queued";
  const activeJobs = (b: Batch) => b.jobs.filter((j) => ACTIVE.includes(j.state));

  function status(b: Batch): string {
    const running = b.jobs.find((j) => j.state === "running" || j.state === "starting");
    if (running) {
      const label = describeJob(running, lab.now).label;
      return b.jobs.length > 1 ? `${b.jobs.indexOf(running) + 1} of ${b.jobs.length} · ${label}` : label;
    }
    if (b.state === "queued") return lab.scheduler.paused ? "Paused" : "Queued";
    if (b.state === "failed") return "Failed";
    return describeJob([...b.jobs].reverse().find((j) => j.state === b.state) ?? b.jobs[0], lab.now).label;
  }

  /** The shape of a result that does not exist yet, from the job's size or aspect. */
  function ratio(job: Job): number {
    const { width, height, aspect } = job.params;
    const r = typeof width === "number" && typeof height === "number" && height > 0 ? width / height : (parseAspect(aspect) ?? 1);
    return Math.min(2.4, Math.max(0.5, r));
  }

  // "Use output as input" for jobs that are not done yet: the next job waits for this one (a linked input).
  let menuFor = $state<string | null>(null);
  function targets(b: Batch): Target[] {
    const kind = lab.kind(b.kind);
    return kind && kind.output !== "lora" && kind.output !== "score" ? targetsFor(lab.kinds, [{ media: kind.output, kind: kind.id }]) : [];
  }
  function useOutput(b: Batch, t: Target) {
    const max = t.kind.inputs.find((s) => s.field === t.field)?.max ?? 1;
    lab.compose(linkedDraft(t, activeJobs(b).slice(0, max).map((j) => j.id)));
    menuFor = null;
  }
  // With failed jobs in the batch, only those run again. The copies are one new batch.
  function again(b: Batch) {
    const failed = b.jobs.filter((j) => j.state === "failed");
    lab.retryAll(failed.length ? failed : b.jobs);
  }
</script>

<section class="feed" aria-label="Results">
  {#each rows as b (b.key)}
    {@const error = b.jobs.find((j) => j.state === "failed")?.error}
    <article class="batch">
      <div class="head">
        <strong>{title(b)}</strong>
        <span class="muted ellipsis grow" title={prompt(b)}>{prompt(b)}</span>
        <span class="state small num" class:bad={b.state === "failed"}>
          {#if isActive(b)}<span class="dot" class:live={b.state === "running"}></span>{/if}{status(b)}
        </span>
        {#if isActive(b)}
          {#if targets(b).length}
            <button class="btn small ghost" aria-expanded={menuFor === b.key} onclick={() => (menuFor = menuFor === b.key ? null : b.key)}>Use output</button>
          {/if}
          <button class="btn small ghost" onclick={() => (cancelIds = requestCancel(activeJobs(b)[0]))}>Cancel</button>
        {:else}
          <button class="btn small ghost" onclick={() => lab.compose(reuseDraft(b.jobs[0]))}>Reuse settings</button>
          <button class="btn small ghost" onclick={() => again(b)}>Run again</button>
        {/if}
      </div>
      {#if cancelIds.length}
        {@render cancelWarning(activeJobs(b).filter(j => cancelIds.includes(j.id)), dismissCancel)}
      {/if}
      {#if menuFor === b.key && isActive(b)}
        <div class="menu">
          <span class="muted small">The new job waits for this output:</span>
          {#each targets(b) as t}
            <button class="btn small" disabled={!t.kind.available} title={t.kind.reason ?? ""} onclick={() => useOutput(b, t)}>{t.kind.title} · {t.field.replaceAll("_", " ")}</button>
          {/each}
        </div>
      {/if}
      {#if error}<p class="error">{error}</p>{/if}
      <div class="tiles">
        {#each b.jobs as job (job.id)}
          {#if job.kind === "ace.transcribe" && job.state === "done"}
            {@const score = job.meta?.score}
            {#if typeof score === "string" && score}
              <div class="field score">
                <div class="menu">
                  <label for="score-{job.id}">ABC score · SheetSage2 · non-commercial</label>
                  {#if lab.kind("ace.t2m")}
                    <button class="btn small" onclick={() => lab.compose({ kind: "ace.t2m", score })}>Edit in ACE Music</button>
                  {/if}
                </div>
                <textarea id="score-{job.id}" readonly rows="5" value={score}></textarea>
              </div>
            {:else}<span class="muted">No score returned.</span>{/if}
          {/if}
          {#each outputs.get(job.id) ?? [] as item (item.id)}
            <Tile {item} onopen={inspect ?? ((i) => lab.show(i, shown))} />
          {:else}
            {#if job.state === "running" || job.state === "starting"}
              {@const s = describeJob(job, lab.now)}
              <div class="pending running" style:--ar={ratio(job)}>
                <span class="num">{s.label.split(" · ")[0]}</span>
                {#if s.percent !== null}<div class="bar"><div style:width="{s.percent}%"></div></div>{/if}
              </div>
            {:else if job.state === "queued"}
              <div class="pending" style:--ar={ratio(job)}>Queued</div>
            {/if}
          {/each}
        {/each}
      </div>
    </article>
  {:else}
    <p class="muted empty">Results show here, next to the form. Queue a job to start.</p>
  {/each}
  {#if rows.length}
    <p class="muted small more">Older results are in the <button class="link" onclick={() => (lab.screen = "library")}>Library</button>.</p>
  {/if}
</section>

<style>
  .feed { display: grid; gap: 22px; align-content: start; padding: 18px 20px 60px; min-width: 0; }
  .batch { display: grid; gap: 9px; min-width: 0; }
  .head { flex-wrap: wrap; display: flex; align-items: center; gap: 10px; min-width: 0; }
  .head strong { overflow-wrap: anywhere; }
  .state { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; color: var(--muted); }
  .state.bad { color: var(--bad); }
  .small { font-size: 0.82rem; }
  .tiles { display: flex; flex-wrap: wrap; gap: 8px; --h: 132px; }
  /* The newest batch is large: the latest result is what the user waits for. */
  .batch:first-child .tiles { --h: min(240px, 30vh); }
  .score { width: 100%; min-width: 0; }
  .tiles:empty { display: none; }
  .pending { flex: none; display: grid; place-content: center; gap: 8px; height: var(--h); width: calc(var(--ar) * var(--h)); max-width: 100%; border: 1px dashed var(--line-strong); border-radius: 8px; background: var(--panel); color: var(--muted); font-size: 0.8rem; text-align: center; }
  .pending.running { border-style: solid; border-color: var(--accent); color: var(--text); }
  .pending .bar { width: 64px; }
  .menu { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
  .error { margin: 0; padding: 8px 12px; border: 1px solid rgba(255, 125, 142, 0.35); border-radius: 8px; color: var(--bad); font-size: 0.86rem; white-space: pre-wrap; overflow-wrap: anywhere; }
  .empty { padding: 40px 0; text-align: center; }
  .more { margin: 0; }
  .link { padding: 0; border: 0; background: none; color: var(--accent); text-decoration: underline; }
  @media (max-width: 700px) {
    .head { flex-wrap: wrap; }
    .head .grow { flex-basis: 100%; order: 5; }
  }
</style>
