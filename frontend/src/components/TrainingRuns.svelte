<script lang="ts">
  import { onDestroy, untrack, type Snippet } from "svelte";
  import { lab } from "../lib/lab.svelte";
  import type { Job, TrainedLora } from "../lib/types";
  import { describeJob, jobDot } from "../lib/progress";
  import TrainingListItem from "./TrainingListItem.svelte";
  import TrainingRunOverview from "./TrainingRunOverview.svelte";
  import TrainingSplit from "./TrainingSplit.svelte";
  let { nav, top, onuse, onresume, onrestart, resuming, latestRunID, openRunID = $bindable(null), lastRunID = $bindable(null) }: {
    /** The view switch, shown above the run list. */
    nav: Snippet;
    /** Messages of the Training workspace, shown above the run. */
    top: Snippet;
    onuse: (lora: TrainedLora) => void;
    onresume: (id: number, steps?: number) => void;
    onrestart: (job: Job) => void;
    resuming: number | null;
    latestRunID?: number;
    openRunID: number | null;
    /** The run that was open last: it opens again when the user comes back. */
    lastRunID?: number | null;
  } = $props();
  let runs = $state<Job[]>([]);
  let nextBefore = $state<number | undefined>();
  let selected = $state<Job | null>(null);
  let loading = $state(false);
  let error = $state("");
  let openError = $state("");
  let controller: AbortController | null = null;

  const live = (run: Job) => lab.jobs.find((j) => j.id === run.id) ?? run;

  $effect(() => {
    // Load on entry and reload when a submission adds a run, not on shared Queue updates.
    latestRunID;
    untrack(() => load());
  });
  onDestroy(() => { controller?.abort(); controller = null; });

  $effect(() => {
    const id = openRunID;
    if (id === null) return;
    const control = new AbortController();
    untrack(() => openRun(id, control.signal));
    return () => control.abort();
  });

  async function openRun(id: number, signal: AbortSignal) {
    openError = "";
    try {
      // The submitted ID may be outside both the live Queue and the first history page.
      const job = lab.jobs.find((j) => j.id === id) ?? runs.find((j) => j.id === id) ?? await lab.api.job(id, signal);
      if (!signal.aborted && openRunID === id) selectRun(job);
    } catch (err) {
      if (!signal.aborted && openRunID === id) {
        openError = `Cannot open run ${id}: ${err instanceof Error ? err.message : String(err)}`;
        if (lastRunID === id) lastRunID = null; // do not try a run that is gone again on each refresh
      }
    } finally {
      if (!signal.aborted && openRunID === id) openRunID = null;
    }
  }
  function selectRun(job: Job) {
    openRunID = null;
    openError = "";
    selected = job;
    lastRunID = job.id;
  }
  async function load(more = false) {
    if (more && (loading || nextBefore === undefined)) return;
    controller?.abort();
    const control = new AbortController();
    controller = control; loading = true; error = "";
    try {
      const page = await lab.api.training.runs(more ? nextBefore : undefined, control.signal);
      if (controller !== control || control.signal.aborted) return;
      runs = more ? [...runs, ...page.runs.filter((j) => !runs.some((r) => r.id === j.id))] : page.runs;
      nextBefore = page.next_before;
      // Nothing is open: show the run that was open last, else the newest run.
      if (!selected && openRunID === null) {
        const last = runs.find((j) => j.id === lastRunID);
        if (last) selectRun(live(last));
        else if (lastRunID !== null) openRunID = lastRunID;
        else if (runs.length) selectRun(live(runs[0]));
      }
    } catch (err) { if (!control.signal.aborted) error = err instanceof Error ? err.message : String(err); }
    finally { if (controller === control) { controller = null; loading = false; } }
  }
</script>

<TrainingSplit>
  {#snippet side()}
    {@render nav()}
    <section class="history" aria-label="Training run history">
      {#if error}<p class="bad" role="alert">{error}</p>{/if}
      {#if !runs.length && !error}<p class="muted" role="status">{loading ? "Loading runs…" : "No training runs yet."}</p>{/if}
      {#each runs as run (run.id)}
        {@const current = live(run)}
        <TrainingListItem title={String(run.params.name || "Training run")} detail={`run ${run.id} · ${describeJob(current, lab.now).label}`}
          dot={jobDot(current.state)} current={selected?.id === run.id} onclick={() => selectRun(current)} />
      {/each}
      <div class="row">
        {#if nextBefore !== undefined}<button class="btn small" disabled={loading} onclick={() => load(true)}>Load older runs</button>{/if}
        <button class="btn small ghost" disabled={loading} onclick={() => load()}>Refresh runs</button>
      </div>
    </section>
  {/snippet}
  {@render top()}
  {#if openRunID !== null}<p class="muted" role="status">Opening run {openRunID}…</p>{/if}
  {#if openError}<p class="bad" role="alert">{openError}</p>{/if}
  {#if selected}
    {#key selected.id}<TrainingRunOverview job={selected} api={lab.api.training} {onuse} {onresume} {onrestart} {resuming} />{/key}
  {:else if openRunID === null}
    <p class="muted">{runs.length ? "Choose a run in the list." : "Prepare a dataset, save it, then queue training. Progress and Cancel are in the queue in the header."}</p>
  {/if}
</TrainingSplit>

<style>
  .history { display: grid; gap: 4px; min-width: 0; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 4px 0; }
  p { margin: 0; overflow-wrap: anywhere; }
  .history p { padding: 4px 10px; font-size: 0.86rem; }
</style>
