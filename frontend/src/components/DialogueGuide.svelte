<script lang="ts">
  import { lab } from "../lib/lab.svelte";

  let { path, instruction = $bindable() }: { path: string; instruction?: string } = $props();
  let request = $state<ReturnType<typeof lab.api.promptGuide>>();
  let index = $state(0);
  let undo = $state<{ before: string; after: string }>();

  function apply(text: string) {
    undo = { before: instruction ?? "", after: text };
    instruction = text;
  }
</script>

<details ontoggle={e => { if (e.currentTarget.open) request ??= lab.api.promptGuide(path); }}>
  <summary>Dialogue guide</summary>
  {#if request}
    {#await request}
      <p role="status">Loading guide…</p>
    {:then guide}
      {#if guide.examples?.length}
        {@const take = guide.examples[index]}
        <label class="field">Try a direction
          <select bind:value={index}>
            {#each guide.examples as example, i}<option value={i}>{example.title}</option>{/each}
          </select>
        </label>
        <p>{take.instruction}</p>
        <button type="button" class="btn small" disabled={instruction === take.instruction} onclick={() => apply(take.instruction)}>{instruction ? "Replace instruction" : "Use instruction"}</button>
        {#if undo && instruction === undo.after}
          <button type="button" class="btn small" onclick={() => { instruction = undo?.before ?? ""; undo = undefined; }}>Undo instruction</button>
        {/if}
        <details>
          <summary>Acting notes and shot timing</summary>
          <p class="rules">{guide.advice ?? guide.rules}</p>
        </details>
      {:else}
        <p class="rules">{guide.rules}</p>
      {/if}
    {:catch}
      <p role="alert">Could not load the guide.</p>
      <button type="button" class="btn small" onclick={() => request = lab.api.promptGuide(path)}>Retry</button>
    {/await}
  {/if}
</details>

<style>
  details { font-size: 0.9rem; line-height: 1.5; }
  summary { cursor: pointer; }
  label, details details { margin-top: 0.6rem; }
  select { min-width: 0; width: 100%; }
  .rules { white-space: pre-line; }
</style>
