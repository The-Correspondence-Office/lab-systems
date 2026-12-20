<script lang="ts">
  import { onDestroy, untrack } from "svelte";
  import ResultInput from "./ResultInput.svelte";
  import MeshReport from "./MeshReport.svelte";
  import { lab } from "../lib/lab.svelte";
  import { materialDraft, reuseDraft, targetsFor, type Target } from "../lib/handoff";
  import { labelOf, shown } from "../lib/form";
  import type { Item, Job } from "../lib/types";

  let { item, inspect, oncompose }: {
    item: Item;
    inspect: (item: Item) => void;
    oncompose?: () => void;
  } = $props();
  const scoreId = $props.id();
  let job = $state.raw<Job>();
  let copied = $state(false);
  let failed = $state(false);
  $effect(() => {
    job = undefined;
    failed = false;
    copied = false;
    if (item.origin === "upload") return;
    let current = true;
    lab.api.item(item.id).then(details => {
      if (current) {
        job = details.job;
        failed = !job;
      }
    }, () => { if (current) failed = true; });
    return () => { current = false; };
  });
  const targets = $derived(targetsFor(lab.kinds, [item]));
  const canCopy = !!navigator.clipboard; // only in a secure context: not on the plain HTTP LAN address
  const score = $derived(job?.kind === "ace.t2m" && typeof job.meta?.score === "string" ? job.meta.score : "");
  const settings = $derived(job ? Object.entries(job.params).filter(([k]) => k !== "prompt" && k !== "negative_prompt" && k !== "lyrics" && k !== "reference_text" && !(score && k === "score")) : []);
  const schema = $derived(job ? (lab.kind(job.kind)?.params ?? {}) : {});
  const loraNames = $derived(Object.fromEntries(lab.trainedLoras.map((l) => [l.id, l.nickname || l.name])));
  let loraCatalogAsked = false; // once: an empty catalog must not reload on every change
  $effect(() => { // trained LoRAs show by name; Create loads the catalog, but the gallery can open first
    if (Array.isArray(job?.params.trained_loras) && job.params.trained_loras.length && !lab.trainedLoras.length && !loraCatalogAsked) {
      loraCatalogAsked = true;
      untrack(() => lab.loadTrainedLoras());
    }
  });
  const effective = $derived(typeof job?.meta?.effective_prompt === "string" && job.meta.effective_prompt !== job.params.prompt
    ? job.meta.effective_prompt : null);

  function reuse() {
    if (!job) return;
    lab.compose(reuseDraft(job));
    oncompose?.();
  }

  function use(t: Target) {
    lab.compose({ kind: t.kind.id, inputs: { [t.field]: [{ item: item.id }] } });
    oncompose?.();
  }

  const materialRequest = new AbortController();
  onDestroy(() => materialRequest.abort());
  async function applyMaterial() {
    const id = item.job_id;
    if (!id) return;
    const result = await lab.try(() => lab.api.job(id, materialRequest.signal));
    if (!result || materialRequest.signal.aborted || id !== item.job_id) return;
    const draft = materialDraft(result.outputs);
    if (!draft) return lab.say("A material map is missing.");
    lab.compose(draft);
    oncompose?.();
  }

  async function copyPrompt() {
    await navigator.clipboard.writeText(String(job?.params.prompt ?? ""));
    copied = true;
  }
</script>

<div class="inspector">
  <div class="row">
    <span class="muted grow">{item.media} #{item.id} · {item.kind ? lab.kind(item.kind)?.title ?? item.kind : "Upload"}</span>
    {#if job}<button class="btn small" onclick={reuse}>Reuse settings</button>{/if}
  </div>
  {#if job}
    {#if typeof job.params.prompt === "string" && job.params.prompt}
      <div class="block">
        <div class="row"><h3 class="grow">Prompt</h3>{#if canCopy}<button class="btn small ghost" onclick={copyPrompt}>{copied ? "Copied" : "Copy"}</button>{/if}</div>
        <p class="prompt">{job.params.prompt}</p>
      </div>
    {/if}
    {#if job.params.lyrics}<div class="block"><h3>Lyrics</h3><p class="prompt">{job.params.lyrics}</p></div>{/if}
    {#if score}
      <div class="block"><h3><label for={scoreId}>ABC score</label></h3><textarea id={scoreId} readonly rows="6" value={score}></textarea></div>
    {/if}
    {#if job.params.negative_prompt}<div class="block"><h3>Negative prompt</h3><p class="prompt muted">{job.params.negative_prompt}</p></div>{/if}
    {#if job.inputs.length}
      <div class="block">
        <h3>Inputs</h3>
        {#each job.inputs as input (input)}<ResultInput {input} {inspect} />{/each}
      </div>
    {/if}
    {#if job.params.reference_text}
      <div class="block"><h3>Reference text</h3><p class="prompt">{job.params.reference_text}</p></div>
    {/if}
    <div class="block">
      <h3>Settings</h3>
      <dl class="num">
        {#if item.width && !("width" in job.params)}<dt>Size</dt><dd>{item.width} × {item.height}</dd>{/if}
        {#if item.duration && !("duration" in job.params)}<dt>Duration</dt><dd>{item.duration.toFixed(1)} s</dd>{/if}
        {#each settings as [name, value]}<dt>{labelOf(name)}</dt><dd>{shown(schema, name, value, loraNames)}</dd>{/each}
        {#if job.started && job.finished}<dt>Time</dt><dd>{Math.round((job.finished - job.started) / 1000)} s</dd>{/if}
        <dt>Created</dt><dd>{new Date(item.created).toLocaleString()}</dd>
      </dl>
    </div>
    {#if job.kind.startsWith("meshwork.") && job.meta}<MeshReport meta={job.meta} />{/if}
    {#if effective}<details><summary>Prompt sent to the model</summary><p class="muted small">{effective}</p></details>{/if}
  {:else if item.origin === "upload"}
    <p class="muted">{new Date(item.created).toLocaleString()} · {item.mime}{#if item.width} · {item.width} × {item.height}{/if}</p>
  {:else}
    <p class="muted">{failed ? "The details could not be loaded." : "Loading…"}</p>
  {/if}
  {#if targets.length}
    <div class="block">
      <h3>Use as input</h3>
      {#if item.kind === "tatami.material" && lab.kind("meshwork.texture")?.available}
        <button class="btn target" onclick={applyMaterial}>Apply material to mesh</button>
      {/if}
      {#each targets as t}
        <button class="btn target" disabled={!t.kind.available} title={t.kind.reason ?? ""} onclick={() => use(t)}>{t.kind.title} · {t.field.replaceAll("_", " ")}</button>
      {/each}
    </div>
  {/if}
</div>

<style>
  .inspector { display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; overflow-wrap: anywhere; }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .block { display: grid; grid-template-columns: minmax(0, 1fr); gap: 6px; }
  h3 { margin: 0; font-size: 0.78rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  p { margin: 0; }
  .prompt { white-space: pre-wrap; overflow-wrap: anywhere; }
  .target { text-align: left; white-space: normal; }
  dl { display: grid; grid-template-columns: minmax(0, auto) minmax(0, 1fr); gap: 3px 12px; margin: 0; font-size: 0.86rem; }
  dt { color: var(--muted); }
  dd { margin: 0; overflow-wrap: anywhere; }
  .small { font-size: 0.75rem; white-space: pre-wrap; }
</style>
