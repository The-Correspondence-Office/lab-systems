<script lang="ts">
  import { onMount } from "svelte";
  import type { Item } from "../lib/types";
  import type { Mode, viewer } from "../lib/mesh";

  let { item }: { item: Item } = $props();
  let canvas: HTMLCanvasElement;
  let view = $state.raw<ReturnType<typeof viewer>>();
  let error = $state("");
  let mode = $state<Mode>("Material");
  let light = $state(1);
  let playing = $state(false);
  $effect(() => view?.play(playing));
  $effect(() => view?.mode(mode));
  $effect(() => view?.light(light));

  onMount(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function load() {
      const response = await fetch(item.url, { signal, mode: "same-origin", redirect: "error" });
      if (!response.ok) throw Error("Could not load this GLB.");
      const [mesh, data] = await Promise.all([import("../lib/mesh"), response.arrayBuffer()]);
      if (signal.aborted) return;
      const root = await mesh.parseMesh(data);
      if (signal.aborted) return mesh.release(root);
      try { view = mesh.viewer(canvas, root); }
      catch (e) { mesh.release(root); throw e; }
    }
    load().catch(e => { if (!signal.aborted) error = e.message || "Could not preview this GLB."; });
    return () => { controller.abort(); view?.dispose(); };
  });

  function download(format: "obj" | "stl") {
    if (!view) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(view.export(format));
    a.download = `${item.id}.${format}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }
</script>

<div class="viewer">
  <div class="viewport">
    <canvas bind:this={canvas} aria-label="3D preview. Drag to orbit, scroll or pinch to zoom."></canvas>
    {#if !view}<p role="status">{error || "Loading 3D preview…"}</p>{/if}
  </div>
  {#if view}
    <div class="tools">
      <select aria-label="View mode" bind:value={mode}>
        <option>Material</option><option>Solid</option><option>Wireframe</option><option>Normals</option>
        <optgroup label="Channels"><option>Base color</option><option>Roughness</option><option>Metalness</option><option>Normal map</option></optgroup>
      </select>
      <label>Light <input type="range" min="0" max="3" step="0.05" bind:value={light} /></label>
      <button class="btn small" aria-label="Orbit left" onclick={() => view?.rotate(0.3)}>↶</button>
      <button class="btn small" aria-label="Orbit right" onclick={() => view?.rotate(-0.3)}>↷</button>
      {#if view.animated}<button class="btn small" onclick={() => playing = !playing}>{playing ? "Pause" : "Play motion"}</button>{/if}
      <button class="btn small" onclick={() => view?.reset()}>Reset view</button>
    </div>
    <div class="tools">
      <span class="muted num">{view.stats.meshes} {view.stats.meshes === 1 ? "mesh" : "meshes"} · {view.stats.vertices.toLocaleString()} vertices · {view.stats.triangles.toLocaleString()} {view.stats.triangles === 1 ? "triangle" : "triangles"}</span>
      <span>{view.animated ? "Rest pose" : "Geometry"}</span>
      <button class="btn small" onclick={() => download("obj")}>OBJ</button>
      <button class="btn small" onclick={() => download("stl")}>STL</button>
    </div>
  {/if}
</div>

<style>
  .viewer { width: 100%; height: 100%; display: flex; flex-direction: column; gap: 8px; overflow: auto; }
  .viewport { position: relative; flex: 1; min-height: 180px; }
  canvas { position: absolute; width: 100%; height: 100%; border-radius: 8px; cursor: grab; }
  canvas:active { cursor: grabbing; }
  p { position: absolute; inset: 0; display: grid; place-items: center; overflow-wrap: anywhere; }
  .tools, label { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 6px; font-size: 0.82rem; }
  select { width: auto; background: var(--field); border: 1px solid var(--line); border-radius: 6px; padding: 5px; }
  input { width: 90px; }
</style>
