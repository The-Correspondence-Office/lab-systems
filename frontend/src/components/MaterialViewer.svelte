<script lang="ts">
  import { onMount } from 'svelte';
  import type { Item } from '../lib/types';
  import type { Shape, viewer } from '../lib/material';

  let { maps }: { maps: Item[] } = $props();
  let canvas: HTMLCanvasElement;
  let view = $state.raw<ReturnType<typeof viewer>>();
  let failed = $state(false);
  let shape = $state<Shape>('Plane');
  let direction = $state(135);
  let repeats = $state(1);
  let normal = $state(1);
  let height = $state(0);
  $effect(() => view?.update(shape, direction, repeats, normal, height));

  onMount(() => {
    const images = maps.map(map => {
      const image = new Image();
      image.src = map.url;
      return image;
    });
    let closed = false;
    Promise.all([import('../lib/material'), ...images.map(image => image.decode())])
      .then(([module]) => { if (!closed) view = module.viewer(canvas, images); })
      .catch(() => failed = true);
    return () => {
      closed = true;
      view?.dispose();
      for (const image of images) image.removeAttribute('src');
    };
  });
</script>

<div class="preview">
  <div class="viewport">
    <canvas bind:this={canvas} aria-label="Material. Drag to orbit, scroll or pinch to zoom."></canvas>
    {#if !view}<p role="status">{failed ? 'Could not preview this material.' : 'Loading material…'}</p>{/if}
  </div>
  {#if view}
    <div class="tools">
      <select aria-label="Shape" bind:value={shape}><option>Plane</option><option>Sphere</option><option>Box</option></select>
      <label>Light direction <input type="range" min="0" max="360" bind:value={direction} /></label>
      <label>Repeats {repeats} <input type="range" min="1" max="8" bind:value={repeats} /></label>
      <label>Normal <input type="range" min="0" max="3" step="0.05" bind:value={normal} /></label>
      <label>Height <input type="range" min="0" max="0.2" step="0.005" bind:value={height} /></label>
      <button class="btn small" onclick={() => view?.reset()}>Reset view</button>
    </div>
  {/if}
</div>

<style>
  .preview { display: flex; flex-direction: column; gap: 8px; overflow: auto; }
  .viewport { position: relative; flex: 1; min-height: 150px; }
  canvas { position: absolute; width: 100%; height: 100%; border-radius: 8px; cursor: grab; }
  canvas:active { cursor: grabbing; }
  p { position: absolute; inset: 0; display: grid; place-items: center; }
  .tools, label { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 6px; font-size: 0.82rem; }
  select { background: var(--field); border: 1px solid var(--line); border-radius: 6px; padding: 5px; }
  input { width: 85px; }
</style>
