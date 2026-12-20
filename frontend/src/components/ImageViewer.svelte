<script lang="ts">
  import { onMount } from 'svelte';
  import { lab } from '../lib/lab.svelte';
  import type { Item } from '../lib/types';
  import MaterialViewer from './MaterialViewer.svelte';

  let { item }: { item: Item } = $props();
  const names = ['Base color', 'Normal', 'Height', 'Roughness', 'AO'];
  const material = $derived(item.kind === 'tatami.material' && item.job_id !== null);
  let maps = $state<Item[]>([]);
  let failed = $state(false);
  let tiled = $state(false);
  let preview = $state(false);
  let ratio = $state(1);

  function measure(event: Event) {
    const img = event.currentTarget as HTMLImageElement;
    ratio = img.naturalWidth / img.naturalHeight;
  }

  onMount(() => {
    if (!material || item.job_id === null) return;
    const controller = new AbortController();
    lab.api.job(item.job_id, controller.signal).then(({ outputs }) => {
      const images = outputs.filter(o => o.media === 'image');
      if (images.length === names.length) maps = images;
      else failed = true;
    }).catch(() => failed = true);
    return () => controller.abort();
  });
</script>

<div class="viewer">
  {#if preview}
    <MaterialViewer {maps} />
  {:else}
    <div class="frame">
      <div class:tiled style:--ratio={ratio}>
        {#each Array(tiled ? 9 : 1) as _, i}
          <img src={item.url} alt={i ? '' : `Item ${item.id}`} onload={i === 0 ? measure : undefined} />
        {/each}
      </div>
    </div>
  {/if}
  <div class="tools">
    {#if !preview}
      <button class="btn small" class:on={tiled} aria-pressed={tiled} onclick={() => tiled = !tiled}>Tile 3×3</button>
    {/if}
    {#if material}
      {#if maps.length}
        <button class="btn small" class:on={preview} aria-pressed={preview} onclick={() => preview = !preview}>3D material</button>
        {#each maps as map, i}
          <a class="btn small" class:on={map.id === item.id} href={map.url} download title="Download {names[i]}">↓ {names[i]}</a>
        {/each}
      {:else}
        <span class="muted" role="status">{failed ? 'Material maps unavailable' : 'Loading maps…'}</span>
      {/if}
      <a class="btn small" href="/api/items/{item.id}/material.zip" download>Download ZIP</a>
    {/if}
  </div>
</div>

<style>
  .viewer { width: 100%; height: 100%; display: grid; grid-template: minmax(0, 1fr) auto / minmax(0, 1fr); gap: 8px; }
  .frame { container-type: size; display: grid; place-items: center; }
  .frame > div { width: 100%; height: 100%; border-radius: 8px; overflow: hidden; }
  img { display: block; width: 100%; height: 100%; object-fit: contain; }
  .frame > .tiled { display: grid; grid-template: repeat(3, 1fr) / repeat(3, 1fr); width: min(100cqw, 100cqh * var(--ratio)); height: auto; aspect-ratio: var(--ratio); }
  .tiled img { object-fit: fill; min-width: 0; min-height: 0; }
  .tools { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 6px; }
</style>
