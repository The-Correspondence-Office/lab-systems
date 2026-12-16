<script lang="ts">
  import { untrack } from "svelte";
  import { lab } from "../lib/lab.svelte";
  import type { TrainingApi } from "../lib/training";
  import { ACTIVE, type Job, type TrainingConfig, type TrainedLora, type TrainingCheckpoint, type TrainingPreview } from "../lib/types";
  import { evaluationRows, matchingImage, overviewColumns, type EvaluationRow, type OverviewColumn } from "../lib/training-overview";
  import { baseLabel } from "../lib/trained-loras";
  import { jobDot } from "../lib/progress";
  import CheckpointName from "./CheckpointName.svelte";

  const MAX_STEPS = 20000; // the trainers' steps maximum

  let { job, api, onuse, onresume, onrestart, resuming }: {
    job: Job; api: TrainingApi; onuse: (lora: TrainedLora) => void;
    onresume: (id: number, steps?: number) => void; onrestart: (job: Job) => void; resuming: number | null;
  } = $props();
  let detail = $state<Job | null>(null);
  let previews = $state<TrainingPreview[]>([]);
  let checkpoints = $state<TrainingCheckpoint[]>([]);
  let loading = $state(false);
  let error = $state("");
  let chosenStep = $state<number | null>(null); // null: follow the newest checkpoint
  let rowIndex = $state(0);
  let controller: AbortController | null = null;
  const jobID = $derived(job.id);
  const liveState = $derived(lab.jobs.find((j) => j.id === jobID)?.state ?? job.state);
  const jobState = $derived(detail && !ACTIVE.includes(detail.state) ? detail.state : liveState);
  const enabled = $derived(Array.isArray((detail ?? job).params.preview_prompts) && ((detail ?? job).params.preview_prompts as unknown[]).length > 0);
  const columns = $derived(overviewColumns(checkpoints, previews));
  const rows = $derived(evaluationRows(columns));
  const saved = $derived(columns.slice(1));
  const selected = $derived(saved.find((column) => column.step === chosenStep) ?? saved.at(-1));
  const selectedIndex = $derived(selected ? saved.indexOf(selected) : -1);
  const row = $derived(rows[Math.min(rowIndex, rows.length - 1)]);
  const stopped = $derived(jobState === "failed" || jobState === "cancelled");
  const runSteps = $derived(Number((detail ?? job).params.steps) || 0);
  let moreSteps = $state(untrack(() => Math.min(MAX_STEPS, 2 * (Number(job.params.steps) || 0)))); // the overview is keyed by run
  const dot = $derived(jobDot(jobState));

  // Scalar dependencies only: SSE replaces job objects even when their ID/state are unchanged.
  // The parent mounts this component only for the visible overview.
  $effect(() => {
    const id = jobID;
    const state = jobState;
    untrack(() => refresh(id));
    const timer = ACTIVE.includes(state) ? setInterval(() => {
      if (!document.hidden && !loading && !error) refresh(id);
    }, 15000) : undefined;
    return () => { clearInterval(timer); controller?.abort(); controller = null; };
  });

  async function refresh(id = jobID) {
    controller?.abort();
    const control = new AbortController();
    controller = control;
    loading = true; error = "";
    try {
      const [nextDetail, nextCheckpoints, nextPreviews] = await Promise.all([
        lab.api.job(id, control.signal), api.checkpoints(id, control.signal),
        enabled ? api.previews(id, control.signal) : Promise.resolve([]),
      ]);
      if (controller !== control || control.signal.aborted) return;
      if (!nextCheckpoints.some((checkpoint) => checkpoint.step === chosenStep)) chosenStep = null;
      checkpoints = nextCheckpoints; previews = nextPreviews; detail = nextDetail;
    } catch (err) {
      if (controller === control && !control.signal.aborted) error = err instanceof Error ? err.message : String(err);
    } finally { if (controller === control) { controller = null; loading = false; } }
  }
  function named(lora: TrainedLora) {
    // A poll started before this write can still contain the old registration/nickname.
    controller?.abort(); controller = null; loading = false;
    checkpoints = checkpoints.map((c) => c.step === (lora.step ?? lora.config.steps) ? { ...c, lora } : c);
    lab.rememberTrainedLora(lora);
  }
  /** ← and → move through the saved checkpoints, unless the key belongs to a field, a dialog or the table scroll. */
  function onkey(e: KeyboardEvent) {
    if ((e.key !== "ArrowLeft" && e.key !== "ArrowRight") || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || selectedIndex < 0) return;
    if (e.target instanceof Element && e.target.closest("input, textarea, select, dialog, .scroll")) return;
    const next = saved[selectedIndex + (e.key === "ArrowRight" ? 1 : -1)];
    if (!next) return;
    e.preventDefault();
    chosenStep = next.step;
  }
  const columnTitle = (column: OverviewColumn) => (column.step ? `Training step ${column.step}` : "Baseline · step 0");
</script>

<svelte:window onkeydown={onkey} />

{#snippet rowSettings(row: EvaluationRow)}
  <p><strong>Evaluation prompt {row.prompt_number}</strong> · Seed {row.seed}{#if row.lora_strength !== undefined} · LoRA strength {row.lora_strength}{/if}</p>
  <p class="prompt">{row.prompt}</p>
  <p class="muted">{row.width} × {row.height} · {row.inference_steps} inference steps · CFG {row.guidance_scale}</p>
{/snippet}

{#snippet missing(column: OverviewColumn)}
  <p class="missing muted">{column.step ? "Saved checkpoint · no matching preview published for this prompt, seed and settings" : column.preview ? "No matching baseline for this prompt, seed and settings" : enabled ? "Baseline pending · no preview published" : "Baseline not requested"}</p>
{/snippet}

<section class="overview" aria-label={`Run overview for run ${jobID}`}>
  <header class="head">
    <h2>{String((detail ?? job).params.name || "Training run")} · run {jobID}</h2>
    <span class="state"><span class="dot {dot}"></span>{baseLabel((detail ?? job).params.base as TrainingConfig["base"])} · {jobState}</span>
    <span class="grow"></span>
    {#if stopped}
      <button class="btn small" disabled={resuming !== null} onclick={() => onresume(jobID)}>Resume from checkpoint</button>
      <button class="btn small" title="Makes a new run with the same snapshot and settings. It does not load a checkpoint." disabled={resuming !== null} onclick={() => onrestart(detail ?? job)}>Start from scratch</button>
    {/if}
    {#if jobState === "done" && runSteps < MAX_STEPS}
      <form class="continue" onsubmit={(e) => { e.preventDefault(); onresume(jobID, moreSteps); }}>
        <input type="number" aria-label="Continue to steps" min={runSteps + 1} max={MAX_STEPS} step="1" required bind:value={moreSteps} />
        <button class="btn small" title="Makes a new run that starts from the last checkpoint, with the same snapshot and settings." disabled={resuming !== null || !(moreSteps > runSteps && moreSteps <= MAX_STEPS)}>Continue training</button>
      </form>
    {/if}
    <button class="btn small ghost" disabled={loading} onclick={() => refresh()}>Refresh overview</button>
  </header>
  {#if loading}<p class="muted" role="status">Loading overview…</p>{/if}
  {#if error}<p class="bad" role="alert">{error}</p>{/if}
  {#if !enabled}<p class="muted">Previews were disabled for this run. You can still name and use its checkpoints. To compare checkpoints, add evaluation prompts to the dataset and queue a new run.</p>{/if}
  {#if !checkpoints.length && !loading && !error}<p class="muted">No saved checkpoints yet.</p>{/if}

  {#if enabled && selected}
    <section class="comparison" aria-label="Baseline comparison">
      <div class="row">
        <h2 class="grow">Baseline and step {selected.step}{selected.checkpoint?.lora?.nickname ? ` · ${selected.checkpoint.lora.nickname}` : ""}</h2>
        {#if rows.length > 1}
          <div class="seg" role="group" aria-label="Evaluation prompt">
            {#each rows as option, index}<button aria-pressed={option === row} onclick={() => (rowIndex = index)}>Prompt {option.prompt_number}{option.lora_strength !== undefined ? ` · ${option.lora_strength}` : ""}</button>{/each}
          </div>
        {/if}
      </div>
      {#if row}
        <div class="settings">{@render rowSettings(row)}</div>
        <div class="pair">
          {#each [columns[0], selected] as column (column.step)}
            {@const image = matchingImage(column.preview, row)}
            <figure>
              {#if image && column.preview}
                <a href={image.url} target="_blank" rel="noopener" aria-label={`Full size ${column.step ? `step ${column.step}` : "baseline"}, evaluation prompt ${row.prompt_number}, seed ${row.seed}`}>
                  <img src={image.url} alt={`${columnTitle(column)} · prompt ${row.prompt_number}`} width={row.width} height={row.height} /></a>
              {:else}{@render missing(column)}{/if}
              <figcaption>{columnTitle(column)}{#if column.preview}<span class="muted">&nbsp;· LoRA strength {image?.lora_strength ?? column.preview.lora_strength}</span>{/if}</figcaption>
            </figure>
          {/each}
        </div>
      {:else}
        <p class="muted">No previews published for the baseline or step {selected.step} yet.</p>
      {/if}
      <label class="field"><span>Checkpoint · {saved.length} saved</span>
        <input type="range" min="0" max={saved.length - 1} step="1" value={selectedIndex} disabled={saved.length < 2}
          aria-valuetext={`Training step ${selected.step}`} oninput={(e) => (chosenStep = saved[e.currentTarget.valueAsNumber].step)} /></label>
      <div class="ticks num" aria-hidden="true">
        {#each saved.length <= 12 ? saved : [saved[0], saved[saved.length - 1]] as column (column.step)}<span>{column.step}</span>{/each}
      </div>
      <p class="muted small">Drag, or press ← and → to move through the saved checkpoints. Click an image for the full size.</p>
    </section>
  {/if}

  <h2>All checkpoints</h2>
  <!-- svelte-ignore a11y_no_noninteractive_tabindex (a contained scrolling region must be keyboard reachable) -->
  <div class="scroll" role="region" aria-label="Checkpoint comparison, scroll horizontally for more training" tabindex="0">
    <table>
      <caption class="sr-only">Baseline on the left, all saved checkpoints in increasing training step order. Use the arrow keys to scroll.</caption>
      <thead><tr>
        <th class="rowh"><p class="muted">Each row uses the same prompt, seed and settings. More training → right. Only saved checkpoints are listed.</p></th>
        {#each columns as column (column.step)}
          <th scope="col" class:on={column === selected && enabled}>
            {#if column.checkpoint}
              <h2>Training step {column.step}</h2>
              <p class="muted">Saved checkpoint{column.checkpoint.lora?.nickname ? ` · ${column.checkpoint.lora.nickname}` : ""}</p>
              <CheckpointName {api} job={jobID} step={column.step} lora={column.checkpoint.lora} onsaved={named} {onuse} />
            {:else}<h2>Baseline · step 0</h2><p class="muted">No LoRA</p>{/if}
          </th>
        {/each}
      </tr></thead>
      <tbody>
        {#if !rows.length}
          <tr><th class="rowh"></th>{#each columns as column (column.step)}<td><p class="muted">{column.step ? "Saved checkpoint · no preview published" : enabled ? "Baseline pending · no preview published" : "Baseline not requested"}</p></td>{/each}</tr>
        {/if}
        {#each rows as tableRow, index}
          <tr>
            <th scope="row" class="rowh">{@render rowSettings(tableRow)}</th>
            {#each columns as column (column.step)}
              {@const image = matchingImage(column.preview, tableRow)}
              <td class:on={column === selected}>
                {#if image && column.preview}
                  <button class="cell" aria-pressed={tableRow === row && (column === selected || !column.step)}
                    aria-label={`Compare ${column.step ? `step ${column.step}` : "the baseline"}, evaluation prompt ${tableRow.prompt_number}`}
                    onclick={() => { rowIndex = index; if (column.step) chosenStep = column.step; }}>
                    <img src={image.url} alt={`${columnTitle(column)} · prompt ${tableRow.prompt_number}`} width={tableRow.width} height={tableRow.height} loading="lazy" />
                  </button>
                {:else}{@render missing(column)}{/if}
              </td>
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
  {#if ACTIVE.includes(jobState)}<p class="muted small">Refreshes every 15 seconds while this run is open and active. It stops on an error or when the browser tab is hidden; use Refresh overview to try again.</p>{/if}
</section>

<style>
  .overview { display: grid; gap: 12px; min-width: 0; max-width: 100%; }
  .row, .head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; min-width: 0; }
  .head h2 { font-size: 1.2rem; }
  .continue { display: inline-flex; align-items: center; gap: 6px; }
  .continue input { width: 7em; }
  .state { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-size: 0.86rem; }
  .small { font-size: 0.82rem; }
  .comparison { display: grid; gap: 10px; min-width: 0; max-width: 820px; padding: 14px; border: 1px solid var(--line); border-radius: var(--radius); background: var(--panel); }
  .settings { display: grid; gap: 2px; font-size: 0.86rem; }
  .pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  figure { display: grid; align-content: start; gap: 6px; margin: 0; min-width: 0; }
  figcaption { font-size: 0.86rem; }
  input[type="range"] { padding: 0; accent-color: var(--accent); }
  .ticks { display: flex; justify-content: space-between; color: var(--muted); font-size: 0.74rem; }
  /* The padding keeps a focused cell clear of the sticky prompt column. */
  .scroll { min-width: 0; max-width: 100%; overflow-x: auto; scroll-padding-left: 240px; overscroll-behavior-x: contain; border: 1px solid var(--line); border-radius: 8px; }
  .scroll:focus-visible { outline: 2px solid var(--accent); }
  table { border-collapse: separate; border-spacing: 0; table-layout: fixed; width: max-content; }
  th, td { width: 200px; min-width: 200px; max-width: 200px; padding: 10px; text-align: left; vertical-align: top; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); font-weight: normal; }
  thead th { background: var(--panel); }
  .rowh { position: sticky; left: 0; z-index: 1; width: 240px; min-width: 240px; max-width: 240px; background: var(--panel); font-size: 0.84rem; }
  th.on, td.on { background: var(--accent-soft); }
  th h2, th p { margin-bottom: 8px; }
  .rowh p { margin-bottom: 4px; }
  .cell { display: block; width: 100%; padding: 0; border: 1px solid var(--line); border-radius: 6px; background: none; overflow: hidden; }
  .cell[aria-pressed="true"] { outline: 2px solid var(--accent); outline-offset: 1px; }
  img { display: block; width: 100%; height: auto; border-radius: 6px; }
  p, h2 { margin: 0; overflow-wrap: anywhere; }
  .missing { min-height: 100px; padding-top: 12px; }
  .prompt { white-space: pre-wrap; }
  @media (max-width: 600px) { .rowh { position: static; width: 180px; min-width: 180px; max-width: 180px; } }
</style>
