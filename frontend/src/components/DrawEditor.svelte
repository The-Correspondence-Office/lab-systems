<script lang="ts">
  import { modal } from "../lib/modal";
  import { drawModeLabel, tintMask, toImage, type DrawMode, type Point } from "../lib/draw";
  import Toasts from "./Toasts.svelte";

  let { url, mode, maskUrl, onapply, onclose }: {
    url: string;
    mode: DrawMode;
    maskUrl?: string;
    onapply: (png: Blob) => Promise<void>;
    onclose: () => void;
  } = $props();

  interface Stroke { points: Point[]; size: number; color: string; erase: boolean }
  const uid = $props.id();
  const tint = [235, 73, 196] as const;
  const maskColor = `rgb(${tint.join(",")})`;
  let size = $state(40); // in image pixels
  let color = $state("#ff2d2d");
  let erase = $state(false);
  // Null clears the canvas. Keep it in history so Undo also restores a cleared mask.
  let history = $state.raw<(Stroke | null)[]>([]);
  const lastClear = $derived(history.lastIndexOf(null));
  const canClear = $derived(history.length > lastClear + 1 || (mode === "mask" && !!maskUrl && lastClear < 0));
  const canSave = $derived(mode === "mask" ? !!maskUrl || history.length > 0 : canClear);
  let image: HTMLImageElement;
  let maskImage = $state<HTMLImageElement>();
  let canvas: HTMLCanvasElement;
  let initialMask: HTMLCanvasElement | undefined;
  let maskLayer: HTMLCanvasElement | undefined;
  let drawing: { stroke: Stroke; pointer: number } | null = null;
  let ready = $state(false);
  let busy = $state(false);
  let error = $state("");

  function fullSizeCanvas() {
    const out = document.createElement("canvas");
    out.width = image.naturalWidth;
    out.height = image.naturalHeight;
    return out;
  }

  function paint(ctx: CanvasRenderingContext2D) {
    for (const s of history.slice(lastClear + 1)) {
      if (!s) continue;
      ctx.globalCompositeOperation = s.erase ? "destination-out" : "source-over";
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.size;
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.beginPath();
      s.points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      if (s.points.length === 1) ctx.lineTo(s.points[0].x + 0.01, s.points[0].y); // a dot
      ctx.stroke();
    }
    ctx.globalCompositeOperation = "source-over";
  }

  function render() {
    if (!ready) return;
    const ctx = canvas.getContext("2d")!;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0);
    if (maskLayer) {
      const mask = maskLayer.getContext("2d")!;
      mask.clearRect(0, 0, canvas.width, canvas.height);
      if (initialMask && lastClear < 0) mask.drawImage(initialMask, 0, 0);
      paint(mask);
      ctx.globalAlpha = 0.6;
      ctx.drawImage(maskLayer, 0, 0);
      ctx.globalAlpha = 1;
    } else {
      paint(ctx);
    }
  }
  $effect(render);

  function loaded() {
    if (ready || !image?.naturalWidth || (maskUrl && !maskImage?.naturalWidth)) return;
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    size = Math.min(300, Math.max(4, Math.round(Math.max(canvas.width, canvas.height) / 40)));
    try {
      if (!canvas.getContext("2d")) throw new Error();
      if (mode === "mask") {
        maskLayer = fullSizeCanvas();
        if (!maskLayer.getContext("2d")) throw new Error();
        if (maskUrl) {
          initialMask = fullSizeCanvas();
          const ctx = initialMask.getContext("2d")!;
          ctx.drawImage(maskImage!, 0, 0, canvas.width, canvas.height);
          const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
          tintMask(pixels.data, tint);
          ctx.putImageData(pixels, 0, 0);
        }
      }
      ready = true;
    } catch {
      error = "The editor could not read the image pixels.";
    }
  }

  function point(e: PointerEvent): Point {
    const r = canvas.getBoundingClientRect();
    return toImage({ x: e.clientX - r.left, y: e.clientY - r.top }, { w: r.width, h: r.height }, { w: canvas.width, h: canvas.height });
  }

  function down(e: PointerEvent) {
    if (!ready || busy || drawing || !e.isPrimary || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    const stroke = { points: [point(e)], size, color: mode === "mask" ? maskColor : color, erase };
    drawing = { stroke, pointer: e.pointerId };
    history = [...history, stroke];
  }
  function move(e: PointerEvent) {
    if (drawing?.pointer !== e.pointerId) return;
    drawing.stroke.points.push(point(e));
    render();
  }
  function end(e: PointerEvent) {
    if (drawing?.pointer === e.pointerId) drawing = null;
  }
  function undo() {
    if (busy || !history.length) return;
    drawing = null;
    history = history.slice(0, -1);
  }
  function clear() {
    drawing = null;
    history = [...history, null];
  }

  async function apply() {
    if (busy || !ready || !canSave) return;
    drawing = null;
    busy = true;
    error = "";
    try {
      const out = fullSizeCanvas();
      const ctx = out.getContext("2d")!;
      if (maskLayer) {
        render();
        // Use only coverage, not the preview tint or source image. White changes, black keeps.
        ctx.drawImage(maskLayer, 0, 0);
        ctx.globalCompositeOperation = "source-in";
        ctx.fillStyle = "#fff";
        ctx.fillRect(0, 0, out.width, out.height);
        ctx.globalCompositeOperation = "destination-over";
        ctx.fillStyle = "#000";
        ctx.fillRect(0, 0, out.width, out.height);
      } else {
        ctx.drawImage(image, 0, 0);
        paint(ctx);
      }
      const png = await new Promise<Blob | null>((resolve) => out.toBlob(resolve, "image/png"));
      if (!png) throw new Error();
      await onapply(png);
    } catch {
      error = "Could not save the PNG. Try again.";
    } finally {
      busy = false;
    }
  }
</script>

<dialog class="backdrop" use:modal onclose={onclose} oncancel={(e) => { if (busy) e.preventDefault(); }}
  aria-labelledby={`${uid}-title`} aria-describedby={`${uid}-hint`} onkeydown={(e) => {
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z" && !(e.target instanceof HTMLInputElement)) {
    e.preventDefault();
    undo();
  }
}}>
  <div class="panel dialog">
    <h2 id={`${uid}-title`}>{drawModeLabel(mode, !!maskUrl)}</h2>
    <p class="muted hint" id={`${uid}-hint`}>
      {mode === "mask" ? "Paint the area to change. Erase to keep parts of the original image." : "Mark the area to change. The model gets the marked image and keeps the clean original as a reference."}
    </p>
    <fieldset class="tools" disabled={busy} aria-label="Drawing controls">
      {#if mode === "mask"}
        <div class="chips">
          <button type="button" class="chip" class:on={!erase} aria-pressed={!erase} onclick={() => (erase = false)}>Paint</button>
          <button type="button" class="chip" class:on={erase} aria-pressed={erase} onclick={() => (erase = true)}>Erase</button>
        </div>
      {/if}
      <label class="tool">Brush size <input type="range" min="2" max="300" bind:value={size} /> {size}px</label>
      {#if mode === "annotation"}<label class="tool">Color <input type="color" bind:value={color} /></label>{/if}
      <span class="grow"></span>
      <button type="button" class="btn small" disabled={!history.length} onclick={undo} aria-keyshortcuts="Control+Z Meta+Z" title="Ctrl/⌘+Z">Undo</button>
      <button type="button" class="btn small" disabled={!ready || !canClear} onclick={clear}>Clear</button>
    </fieldset>
    <div class="stage">
      <img bind:this={image} crossorigin="anonymous" src={url} alt="" onload={loaded} onerror={() => (error = "Could not load the edit target.")} hidden />
      {#if maskUrl}
        <img bind:this={maskImage} crossorigin="anonymous" src={maskUrl} alt="" onload={loaded} onerror={() => (error = "Could not load the attached mask.")} hidden />
      {/if}
      <canvas bind:this={canvas} hidden={!ready} onpointerdown={down} onpointermove={move} onpointerup={end} onpointercancel={end} onlostpointercapture={end}
        aria-label={mode === "mask" ? "Mask preview and drawing area" : "Annotation drawing area"}></canvas>
      {#if error}<p class="bad" role="alert">{error}</p>
      {:else if !ready}<p role="status">Loading {maskUrl ? "target and mask" : "target"}…</p>{/if}
    </div>
    <div class="row">
      <span class="grow"></span>
      <button type="button" class="btn" disabled={busy} onclick={(e) => e.currentTarget.closest("dialog")?.close()}>Cancel</button>
      <button type="button" class="btn primary" disabled={!ready || !canSave || busy} onclick={apply}>
        {busy ? "Saving…" : mode === "mask" ? "Save mask" : "Use annotation"}
      </button>
    </div>
  </div>
  <Toasts />
</dialog>

<style>
  .backdrop[open] { display: grid; place-items: center; }
  .backdrop::backdrop { background: rgb(0 0 0 / 0.75); }
  .dialog { display: grid; gap: 10px; width: min(1100px, 96vw); max-height: 96vh; overflow: auto; }
  h2, .hint { margin: 0; }
  .tools, .row { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }
  .tools { margin: 0; padding: 0; border: 0; min-width: 0; }
  .tool { display: flex; align-items: center; gap: 6px; font-size: 0.82rem; color: var(--muted); }
  .grow { flex: 1; }
  .hint { font-size: 0.8rem; }
  .stage { display: grid; place-items: center; }
  canvas { max-width: 100%; max-height: 70vh; cursor: crosshair; touch-action: none; border-radius: 6px; }
</style>
