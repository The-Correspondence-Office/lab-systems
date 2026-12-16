<script lang="ts">
  import { modal } from "../lib/modal";
  import type { Rect } from "../lib/crop";
  import { boxBetween, promptSummary, toPixel, type Point } from "../lib/prompts";

  // Boxes and include/exclude points on an image, or on the first frame of a video, in source pixels.
  let { url, video, boxes: initialBoxes = [], points: initialPoints = [], onapply, onclose }: {
    url: string;
    video: boolean;
    boxes?: Rect[];
    points?: Point[];
    onapply: (boxes: Rect[], points: Point[]) => void;
    onclose: () => void;
  } = $props();

  type Tool = "box" | "include" | "exclude";
  const tools: [Tool, string][] = [["box", "Box"], ["include", "Include point"], ["exclude", "Exclude point"]];
  let tool = $state<Tool>("box");
  // svelte-ignore state_referenced_locally (the editor starts from the entry's prompts once)
  let boxes = $state.raw<Rect[]>(initialBoxes);
  // svelte-ignore state_referenced_locally
  let points = $state.raw<Point[]>(initialPoints);
  // Which list each step added to, for Undo; the shapes from earlier come first, so Undo removes them too.
  // svelte-ignore state_referenced_locally
  let steps = $state.raw<("box" | "point")[]>([...initialBoxes.map(() => "box" as const), ...initialPoints.map(() => "point" as const)]);
  let failed = $state(false);
  let natural = $state({ w: 0, h: 0 });
  let stage: HTMLDivElement;
  let drag = $state<{ from: { x: number; y: number }; to: { x: number; y: number } } | null>(null);
  const pending = $derived(drag ? boxBetween(drag.from, drag.to) : null);
  const radius = $derived(Math.max(natural.w, natural.h) / 120);

  function pixel(e: PointerEvent) {
    return toPixel({ x: e.clientX, y: e.clientY }, stage.getBoundingClientRect(), natural);
  }

  function down(e: PointerEvent) {
    if (!natural.w || e.button !== 0 || drag) return;
    const p = pixel(e);
    if (tool === "box") {
      drag = { from: p, to: p };
      stage.setPointerCapture(e.pointerId);
    } else {
      points = [...points, { ...p, positive: tool === "include" }];
      steps = [...steps, "point"];
    }
  }

  function up() {
    if (pending) {
      boxes = [...boxes, pending];
      steps = [...steps, "box"];
    }
    drag = null;
  }

  function undo() {
    const last = steps.at(-1);
    if (last === "box") boxes = boxes.slice(0, -1);
    else if (last === "point") points = points.slice(0, -1);
    steps = steps.slice(0, -1);
  }
</script>

<svelte:window onkeydown={(e) => { if ((e.ctrlKey || e.metaKey) && e.key === "z" && steps.length) { e.preventDefault(); undo(); } }} />

<dialog class="backdrop" use:modal onclose={onclose} aria-label="Boxes and points"
  onclick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
  <div class="panel dialog">
    <div class="row">
      <div class="seg" role="group" aria-label="Tool">
        {#each tools as [id, label] (id)}
          <button type="button" aria-pressed={tool === id} onclick={() => (tool = id)}>{label}</button>
        {/each}
      </div>
      <span class="grow"></span>
      <button type="button" class="btn small" disabled={!steps.length} onclick={undo} aria-keyshortcuts="Control+Z Meta+Z" title="Ctrl/⌘+Z">Undo</button>
      <button type="button" class="btn small" disabled={!boxes.length && !points.length}
        onclick={() => { boxes = []; points = []; steps = []; }}>Clear</button>
    </div>
    <!-- svelte-ignore a11y_no_static_element_interactions (pointer drawing; the result is listed below) -->
    <div class="stage" bind:this={stage} aria-label={video ? "First video frame" : "Image"} onpointerdown={down}
      onpointermove={(e) => { if (drag) drag = { ...drag, to: pixel(e) }; }}
      onpointerup={up} onpointercancel={() => (drag = null)} onlostpointercapture={() => (drag = null)}>
      {#if video}
        <!-- #t= asks for the first frame; Safari shows nothing until something seeks -->
        <video src="{url}#t=0.001" muted playsinline preload="metadata" draggable="false" onerror={() => (failed = true)}
          onloadedmetadata={(e) => { const v = e.currentTarget; natural = { w: v.videoWidth, h: v.videoHeight }; }}></video>
      {:else}
        <img src={url} alt="" draggable="false" onerror={() => (failed = true)}
          onload={(e) => { const i = e.currentTarget as HTMLImageElement; natural = { w: i.naturalWidth, h: i.naturalHeight }; }} />
      {/if}
      {#if natural.w}
        <svg viewBox="0 0 {natural.w} {natural.h}" preserveAspectRatio="none" aria-hidden="true">
          {#each pending ? [...boxes, pending] : boxes as b, i (i)}
            <rect x={b.x} y={b.y} width={b.w} height={b.h} class="box" />
          {/each}
          {#each points as p, i (i)}
            <circle cx={p.x} cy={p.y} r={radius} class:include={p.positive} class:exclude={!p.positive} />
          {/each}
        </svg>
      {/if}
    </div>
    <div class="row">
      {#if failed}<span class="bad" role="alert">This {video ? "video" : "image"} cannot be shown in the browser.</span>
      {:else if !natural.w}<span class="muted" role="status">Loading…</span>
      {:else}<span class="muted">{video ? "First frame. " : ""}Drag for a box; click to include or exclude a spot.
        {promptSummary({ boxes, points })}</span>{/if}
      <span class="grow"></span>
      <button type="button" class="btn" onclick={(e) => e.currentTarget.closest("dialog")?.close()}>Cancel</button>
      <button type="button" class="btn primary" disabled={!natural.w} onclick={() => onapply(boxes, points)}>Apply</button>
    </div>
  </div>
</dialog>

<style>
  .backdrop[open] { display: grid; place-items: center; }
  .backdrop::backdrop { background: rgb(0 0 0 / 0.7); }
  .dialog { display: grid; gap: 12px; width: min(900px, 94vw); }
  .stage { position: relative; justify-self: center; max-width: 100%; cursor: crosshair; touch-action: none; user-select: none; }
  .stage img, .stage video { display: block; max-width: 100%; max-height: 64vh; }
  svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .box { fill: rgb(0 200 255 / 0.15); stroke: rgb(0 200 255); stroke-width: 2px; vector-effect: non-scaling-stroke; }
  circle { stroke: white; stroke-width: 2px; vector-effect: non-scaling-stroke; }
  .include { fill: rgb(40 200 90); }
  .exclude { fill: rgb(230 50 50); }
  .row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .grow { flex: 1; }
</style>
