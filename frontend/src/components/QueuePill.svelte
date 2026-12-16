<script module lang="ts">
  // The queue, in the header of every screen: what the GPU does now, and the list of waiting jobs.
  import { lab } from "../lib/lab.svelte";
  import { describeGPU, describeJob } from "../lib/progress";
  import { isTrainingKind } from "../lib/training-models";
  import { ACTIVE, type Job } from "../lib/types";
  import { batches } from "../lib/feed";

  // Feed and Queue use the same batch boundaries. Never group anonymized jobs.
  export function requestCancel(job: Job): number[] {
    if (job.other) return lab.user?.admin ? [job.id] : [];
    const batch = batches(lab.jobs).find(b => b.jobs.some(j => j.id === job.id));
    if (!batch) return [];
    if (batch.jobs.length === 1 && job.state === "queued") {
      lab.cancel(job);
      return [];
    }
    return batch.jobs.filter(j => ACTIVE.includes(j.state)).map(j => j.id);
  }
  function focusKeep(button: HTMLButtonElement) { button.focus(); }
  export { cancelWarning };
</script>

{#snippet cancelWarning(jobs: Job[], dismiss: () => void)}
  {@const current = jobs.find(j => j.state !== "queued") ?? jobs[0]}
  {#if current}
    <div class="confirm" role="alert">
      <p>Cancel {jobs.length} {jobs.length === 1 ? "job" : "jobs"}{current.other ? " for another user" : ""} · {lab.kind(current.kind)?.title ?? current.kind}?
        {describeJob(current, lab.now).label}.
        {isTrainingKind(current.kind)
          ? "Training stops. The owner can resume manually only from a saved checkpoint."
          : "Cancelled jobs cannot resume. You must start them again from the beginning."}</p>
      <div class="row">
        <button class="btn small" use:focusKeep onclick={dismiss}>Keep running</button>
        <button class="btn small danger" onclick={() => {
          jobs.forEach(j => lab.cancel(j));
          dismiss();
        }}>Confirm cancellation</button>
      </div>
    </div>
  {/if}
{/snippet}

<script lang="ts">
  let cancelIds = $state<number[]>([]);
  function dismissCancel() { cancelIds = []; }

  let open = $state(false);
  let confirming = $state<number>();
  let root: HTMLElement;
  let pill: HTMLButtonElement;

  // The GPU is shared: other users' jobs show only their kind and progress. Users control their own jobs; admins all.
  const active = $derived(lab.activeJobs);
  const admin = $derived(!!lab.user?.admin);
  const running = $derived(active.find((j) => j.state !== "queued"));
  const queued = $derived(active.filter((j) => j.state === "queued"));
  const status = $derived(running ? describeJob(running, lab.now) : null);

  const title = (job: Job) => lab.kind(job.kind)?.title ?? job.kind;
  const mayControl = (job: Job | undefined) => !!job && (admin || !job.other);
  const cancelling = $derived(active.filter(j => cancelIds.includes(j.id) && mayControl(j)));
  const prompt = (job: Job) => (typeof job.params.prompt === "string" ? job.params.prompt : String(job.params.name ?? ""));
  const earlier = (job: Job) => queued[queued.findIndex((j) => j.id === job.id) - 1];

  function close() {
    dismissCancel();
    open = false;
    confirming = undefined;
  }
  function freeGPU() {
    if (running && confirming !== running.id) { confirming = running.id; return; }
    confirming = undefined;
    lab.setPaused(true);
  }
</script>

<svelte:document
  onclick={(e) => { if (open && !e.composedPath().includes(root)) close(); }}
  onkeydown={(e) => { if (open && e.key === "Escape") { close(); pill.focus(); } }} />

<div class="queue" bind:this={root}>
  <button class="pill" bind:this={pill} aria-expanded={open} aria-controls="queue-list" onclick={() => (open ? close() : (open = true))}>
    {#if !lab.connected}
      <span class="dot bad"></span><span>Reconnecting…</span>
    {:else if lab.scheduler.paused}
      <span class="dot warn"></span><span>Paused</span>
      {#if active.length}<span class="muted num">{active.length} waiting</span>{/if}
    {:else if running && status}
      <span class="dot live"></span>
      <span class="ellipsis">{title(running)} · {status.label}</span>
      {#if status.percent !== null}<span class="bar"><span style:width="{status.percent}%"></span></span>{/if}
      {#if queued.length}<span class="muted num">+{queued.length} queued</span>{/if}
    {:else if queued.length}
      <span class="dot"></span><span class="num">{queued.length} queued</span>
    {:else}
      <span class="dot good"></span><span>Idle</span>
    {/if}
  </button>

  {#if open}
    <section class="list" id="queue-list" aria-label="Queue">
      <div class="row">
        <h2 class="grow">Queue</h2>
        <span class="muted small">{describeGPU(lab.scheduler)}</span>
      </div>
      {#if active.length === 0}
        <p class="muted">{lab.scheduler.paused ? "Nothing is waiting." : "Nothing is waiting. New jobs start at once."}</p>
      {:else}
        <ul>
          {#each active as job (job.id)}
            {@const state = describeJob(job, lab.now)}
            <li>
              <div class="row">
                <strong class="ellipsis">{job.other ? `Another user · ${title(job)}` : title(job)}</strong>
                <span class="grow"></span>
                {#if job.state === "queued" && earlier(job) && mayControl(job) && (admin || !earlier(job).other)}
                  <button class="btn small" onclick={() => lab.move(job, earlier(job).id)}>Move up</button>
                {/if}
                {#if mayControl(job)}<button class="btn small" onclick={() => { confirming = undefined; cancelIds = requestCancel(job); }}>Cancel</button>{/if}
              </div>
              {#if !job.other && prompt(job)}<div class="muted small ellipsis">{prompt(job)}</div>{/if}
              <div class="small num">{state.label}</div>
              {#if state.percent !== null}<div class="bar"><div style:width="{state.percent}%"></div></div>{/if}
            </li>
          {/each}
        </ul>
      {/if}
      {#if cancelling.length}
        {@render cancelWarning(cancelling, dismissCancel)}
      {:else if running && confirming === running.id}
        <div class="confirm" role="alert">
          <p>Stop “{title(running)}” and free the GPU? {isTrainingKind(running.kind)
            ? "Training returns to the queue and resumes from its latest completed checkpoint. Without a checkpoint it starts from step 0."
            : "The job goes back to the queue and starts again from the beginning after you resume."}</p>
          <div class="row">
            <button class="btn small danger" onclick={freeGPU}>Stop and free the GPU</button>
            <button class="btn small" onclick={() => (confirming = undefined)}>Keep running</button>
          </div>
        </div>
      {:else if admin}
        <div class="row">
          <span class="muted small grow">{lab.scheduler.paused ? "Jobs wait until you resume." : "Stops the worker and holds the queue, for example to play a game."}</span>
          {#if lab.scheduler.paused}
            <button class="btn" onclick={() => lab.setPaused(false)}>Resume</button>
          {:else}
            <button class="btn" onclick={freeGPU}>Free GPU</button>
          {/if}
        </div>
      {/if}
    </section>
  {/if}
</div>

<style>
  .queue { position: relative; min-width: 0; }
  .pill { display: flex; align-items: center; gap: 9px; max-width: min(46vw, 520px); padding: 6px 12px; border: 1px solid var(--line); border-radius: 99px; background: var(--panel); }
  .pill:hover { border-color: var(--line-strong); }
  .pill .bar { flex: none; width: 64px; }
  .pill .bar > span { display: block; height: 100%; background: var(--accent); transition: width 0.4s; }
  .pill .muted { white-space: nowrap; }
  .list { position: absolute; right: 0; top: calc(100% + 8px); z-index: 30; display: grid; gap: 12px; width: min(440px, calc(100vw - 24px)); max-height: calc(100vh - var(--top) - 24px); overflow-y: auto; padding: 14px; border: 1px solid var(--line-strong); border-radius: 12px; background: var(--panel); box-shadow: 0 18px 50px rgb(0 0 0 / 0.55); }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 10px; }
  li { display: grid; gap: 4px; padding-bottom: 10px; border-bottom: 1px solid var(--line); }
  .row { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .small { font-size: 0.82rem; }
  p { margin: 0; }
  .confirm { display: grid; gap: 8px; padding: 10px; border: 1px solid rgba(255, 125, 142, 0.35); border-radius: 8px; }
  @media (max-width: 600px) { .list { position: fixed; left: 12px; right: 12px; top: calc(var(--top) + 6px); width: auto; } }
</style>
