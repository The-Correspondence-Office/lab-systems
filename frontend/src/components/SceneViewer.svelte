<script lang="ts">
  import { onMount } from "svelte";
  import type { Frame, viewer } from "../lib/scene";

  let { base, kind }: { base: string; kind?: string } = $props();
  const capture = $derived(kind === "gvhmr.capture" || kind === "kimodo.motion");
  const views = $derived(kind === "fdanyone.views");
  const motion = $derived(kind === "fdanyone.reconstruct");
  let viewCount = $state(0);
  let timing = $state.raw<{ fps: number; frame_count: number; start: number; duration: number }>();
  let playing = $state(false);
  let elapsed = $state(0);
  let canvas = $state<HTMLCanvasElement>();
  let view = $state.raw<ReturnType<typeof viewer>>();
  let frames = $state.raw<Frame[]>([]);
  let mode = $state("Gaussian splats");
  let fly = $state(false);
  let cameras = $state(false);
  let frame = $state(0);
  let error = $state("");
  let loading = $state(true);
  const inspect = $derived(mode === "Depth" || mode === "Normals");
  const id = $derived(String(frame).padStart(3, "0"));

  const video = $derived(`view_${id}.mp4`);

  $effect(() => {
    if (motion && view && timing) view.seek(timing.start + elapsed);
  });
  $effect(() => {
    if (!playing || !timing || error) return;
    const { duration } = timing;
    let last = performance.now();
    function tick(now: number) {
      elapsed = (elapsed + Math.max(0, now - last) / 1000) % duration;
      last = now;
      request = requestAnimationFrame(tick);
    }
    let request = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(request);
  });

  async function file(name: string, signal: AbortSignal) {
    const response = await fetch(`${base}/${name}`, { signal, mode: "same-origin", redirect: "error" });
    if (!response.ok) throw Error(`Could not load ${name}.`);
    return response;
  }

  onMount(() => {
    const controller = new AbortController();
    file("scene.json", controller.signal).then(r => r.json()).then(data => {
      if (capture) return;
      if (views || motion) {
        if (!(data.fps > 0 && Number.isInteger(data.frame_count) && data.frame_count > 0)) throw Error("Invalid scene timing.");
        timing = data;
      }
      if (views) {
        if (!Number.isInteger(data.views) || data.views < 1) throw Error("No videos in scene.json.");
        viewCount = data.views;
        loading = false;
        return;
      }
      if (motion && !(Number.isFinite(data.start) && data.duration > 0)) throw Error("Invalid motion timing.");
      if (!data.frames?.length) throw Error("No camera frames in scene.json.");
      frames = data.frames;
    }).catch(e => error = e.message);
    return () => { controller.abort(); view?.dispose(); };
  });

  let loaded = "";
  $effect(() => {
    if (!frames.length || inspect) return;
    const selected = mode;
    const controller = new AbortController();
    const { signal } = controller;
    async function load() {
      error = "";
      loading = selected !== loaded;
      if (selected === loaded) return;
      const gaussian = selected === "Gaussian splats";
      const [module, data] = await Promise.all([import("../lib/scene"),
        file(motion ? "motion.bin" : gaussian ? "scene.splat" : "points.ply", signal).then(r => r.arrayBuffer())]);
      if (signal.aborted || !canvas) return;
      view ??= module.viewer(canvas, frames, message => error = message);
      view.load(data, gaussian, motion);
      loaded = selected;
      loading = false;
    }
    load().catch(e => { if (!signal.aborted) error = e.message; });
    return () => controller.abort();
  });
  $effect(() => view?.cameras(cameras));
  $effect(() => view?.fly(!inspect && fly));
</script>

<div class="viewer">
  <div class="viewport">
    {#if capture}
      <!-- svelte-ignore a11y_media_has_caption (silent joint animation) -->
      <video src="{base}/skeleton.mp4" controls playsinline loop muted></video>
    {:else if views && viewCount}
      {#key video}
        <!-- svelte-ignore a11y_media_has_caption (generated camera views have no speech) -->
        <video src="{base}/{video}" controls playsinline loop muted></video>
      {/key}
    {:else if !views && !capture}
      <canvas bind:this={canvas} hidden={inspect} aria-label="Scene preview" tabindex="0"></canvas>
    {/if}
    {#if inspect && frames.length}
      <div class="compare">
        {#each [["Source", `view_${id}.jpg`], [mode, `${mode === "Depth" ? "depth" : "normal"}_${id}.png`]] as [label, name]}
          <a href="{base}/{name}" download={name} title="Download {name}">
            <img src="{base}/{name}" alt="{label} frame {frame + 1}" />{label} ↓
          </a>
        {/each}
      </div>
    {:else if error || (loading && !capture)}
      <p role="status">{error || `Loading ${mode}…`}</p>
    {/if}
  </div>
  <div class="tools">
    {#if capture}
      <span>Body motion · 22 joints · Y up · cm</span>
    {:else if views}
      {#if viewCount && timing}
        <select aria-label="Camera view" bind:value={frame}>
          {#each Array(viewCount) as _, i}<option value={i}>View {i + 1} of {viewCount}</option>{/each}
        </select>
        <span>{timing.frame_count} frames · {timing.fps} fps</span>
        <a class="btn small" href="{base}/{video}" download={video}>{video} ↓</a>
      {/if}
    {:else if motion}
      {#if timing && !loading && !error}
        <button class="btn small" onclick={() => playing = !playing}>{playing ? "Pause" : "Play"}</button>
        <input aria-label="Scene time" type="range" min="0" max={timing.duration} step="any" bind:value={elapsed} />
        <span class="num">{elapsed.toFixed(2)} / {timing.duration.toFixed(2)} s · {timing.frame_count} frames · {timing.fps} fps</span>
      {/if}
    {:else}
      <select aria-label="Scene mode" bind:value={mode}>
        <option>Gaussian splats</option><option>Point cloud</option><option>Depth</option><option>Normals</option>
      </select>
    {/if}
    {#if inspect}
      <label>Frame {frame + 1} / {frames.length}
        <input type="range" min="0" max={frames.length - 1} bind:value={frame} />
      </label>
    {:else if !views && !capture}
      <button class="btn small" class:on={fly} aria-pressed={fly} onclick={() => fly = !fly}>First person</button>
      <button class="btn small" class:on={cameras} aria-pressed={cameras} onclick={() => cameras = !cameras}>Cameras</button>
      <button class="btn small" onclick={() => view?.reset()}>Reset view</button>
    {/if}
  </div>
  {#if !inspect && !views && !capture}
    <small class="muted">{fly ? "Drag to look · WASD to move · Q/E down/up" : "Drag to orbit · Right drag to pan · Scroll to zoom"}</small>
  {/if}
</div>

<style>
  .viewer { width: 100%; height: 100%; display: flex; flex-direction: column; gap: 8px; overflow: auto; text-align: center; }
  .viewport { position: relative; flex: 1; min-height: 180px; }
  canvas, video, .compare, p { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; }
  video { object-fit: contain; }
  canvas { border-radius: 8px; cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  p { display: grid; place-items: center; background: var(--panel); }
  .compare { display: flex; gap: 8px; }
  .compare a { flex: 1; min-width: 0; min-height: 0; color: var(--accent); }
  img { display: block; width: 100%; height: calc(100% - 24px); object-fit: contain; }
  .tools, label { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 8px; font-size: .82rem; }
  select { width: auto; background: var(--field); border: 1px solid var(--line); border-radius: 6px; padding: 5px; }
  input { width: 130px; }
  @media (max-width: 700px) { .compare { flex-direction: column; } }
</style>
