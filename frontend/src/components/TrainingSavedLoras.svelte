<script lang="ts">
  import { lab } from "../lib/lab.svelte";
  import { effectiveStep, loraLabel } from "../lib/trained-loras";
  import type { TrainedLora } from "../lib/types";
  import CheckpointName from "./CheckpointName.svelte";
  let { onuse }: { onuse: (lora: TrainedLora) => void } = $props();
  function saved(lora: TrainedLora) { lab.rememberTrainedLora(lora); }
</script>
<section class="saved" aria-label="Saved LoRAs">
  <h2>Saved LoRAs</h2>
  <p class="muted">Name a checkpoint in a run overview to add it here. Use in Create selects it for review; it never queues a generation.</p>
  <button class="btn small" onclick={() => lab.loadTrainedLoras()}>Refresh LoRAs</button>
  {#if lab.trainedLoraError}<p class="bad" role="alert">{lab.trainedLoraError}</p>{/if}
  {#if !lab.trainedLoras.length}<p class="muted">No managed LoRAs yet.</p>{/if}
  {#each lab.trainedLoras as lora (lora.id)}
    <article>
      <h2>{loraLabel(lora)}</h2>
      <p class="muted">Source: {lora.name} · trigger: {lora.trigger || "none"}. Nicknames do not change the source training settings or weights.</p>
      <CheckpointName api={lab.api.training} job={lora.job_id} step={effectiveStep(lora)} {lora} onsaved={saved} {onuse} />
      <a class="btn small" href={lab.api.training.download(lora.id)} download>Download LoRA</a>
    </article>
  {/each}
</section>
<style>
  .saved, article { display: grid; gap: 10px; min-width: 0; }
  article { border-top: 1px solid var(--line); padding-top: 12px; }
  p, h2 { margin: 0; overflow-wrap: anywhere; }
</style>
