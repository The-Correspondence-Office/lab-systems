<script lang="ts">
  import { tick } from "svelte";
  import { withoutCaption } from "../lib/training-state";
  import type { TrainingDataset } from "../lib/types";
  import TrainingListItem from "./TrainingListItem.svelte";

  let { datasets, current, locked, busy, loading, onopen, oncreate, onrefresh }: {
    datasets: TrainingDataset[]; current: string; locked: boolean; busy: boolean; loading: boolean;
    onopen: (id: string) => void; oncreate: (name: string) => Promise<boolean>; onrefresh: () => void;
  } = $props();
  let naming = $state(false);
  let name = $state("");
  let opener = $state<HTMLButtonElement>();
  async function cancel() {
    naming = false;
    name = "";
    await tick();
    opener?.focus(); // the Cancel button is gone: give the focus back to the button that opened the form
  }

  const empty = (d: TrainingDataset) => withoutCaption(d.images);
  const detail = (d: TrainingDataset) => `${d.images.length} ${d.images.length === 1 ? "image" : "images"}${empty(d) ? ` · ${empty(d)} without caption` : ""}`;
  const focus = (node: HTMLElement) => node.focus();

  async function create(event: SubmitEvent) {
    event.preventDefault();
    if (await oncreate(name.trim())) { naming = false; name = ""; }
  }
</script>

<section class="datasets" aria-label="Datasets">
  {#each datasets as d (d.id)}
    <TrainingListItem title={d.name} detail={detail(d)} dot={!d.images.length || empty(d) ? "warn" : "good"}
      current={d.id === current} disabled={locked} onclick={() => onopen(d.id)} />
  {/each}
  {#if !datasets.length}<p class="muted">{loading ? "Loading…" : "No datasets yet."}</p>{/if}
  {#if naming}
    <form onsubmit={create}>
      <label class="field"><span>New dataset name</span><input bind:value={name} maxlength="80" placeholder="My training dataset" disabled={busy} use:focus /></label>
      <div class="row">
        <button class="btn small primary" disabled={busy || !name.trim()}>Create dataset</button>
        <button class="btn small" type="button" onclick={cancel}>Cancel</button>
      </div>
    </form>
  {:else}
    <div class="row">
      <button class="btn small" bind:this={opener} onclick={() => (naming = true)}>New dataset</button>
      <button class="btn small ghost" disabled={loading} onclick={onrefresh}>Refresh</button>
    </div>
  {/if}
</section>

<style>
  .datasets, form { display: grid; gap: 4px; min-width: 0; }
  form { gap: 8px; padding: 6px 4px 0; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 4px 0; }
  form .row { padding: 0; }
  p { margin: 0; padding: 4px 10px; font-size: 0.86rem; }
</style>
