<script lang="ts">
  import { modal } from "../lib/modal";
  import { cropRect, type Rect } from "../lib/crop";

  let { url, aspect, initial, onapply, onclose }: {
    url: string;
    aspect: number;
    initial?: Rect;
    onapply: (rect: Rect) => void;
    onclose: () => void;
  } = $props();

  let natural = $state({ w: 0, h: 0 });
  let shown = $state({ w: 0, h: 0 });
  let zoom = $state(1);
  let center = $state({ x: 0.5, y: 0.5 });
  let drag: { x: number; y: number; center: { x: number; y: number } } | null = null;

  const rect = $derived(natural.w ? cropRect(natural.w, natural.h, aspect, zoom, center) : null);
  const scale = $derived(natural.w ? shown.w / natural.w : 1);

  function loaded(e: Event) {
    const img = e.currentTarget as HTMLImageElement;
    natural = { w: img.naturalWidth, h: img.naturalHeight };
    if (initial) { // start from the saved crop
      const full = cropRect(natural.w, natural.h, aspect, 1, { x: 0.5, y: 0.5 });
      zoom = Math.max(1, full.w / initial.w);
      center = { x: (initial.x + initial.w / 2) / natural.w, y: (initial.y + initial.h / 2) / natural.h };
    }
  }

  function move(e: PointerEvent) {
    if (!drag) return;
    center = {
      x: Math.min(1, Math.max(0, drag.center.x + (e.clientX - drag.x) / shown.w)),
      y: Math.min(1, Math.max(0, drag.center.y + (e.clientY - drag.y) / shown.h)),
    };
  }
</script>

<dialog class="backdrop" use:modal onclose={onclose} aria-label="Crop the start frame"
  onclick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
  <div class="panel dialog">
    <div class="stage" bind:clientWidth={shown.w} bind:clientHeight={shown.h}
      role="slider" aria-label="Crop position" aria-valuenow={Math.round(center.x * 100)} tabindex="0"
      onpointerdown={(e) => { drag = { x: e.clientX, y: e.clientY, center }; (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); }}
      onpointermove={move} onpointerup={() => (drag = null)}>
      <img src={url} alt="" onload={loaded} draggable="false" />
      {#if rect}
        <div class="frame" style:left="{rect.x * scale}px" style:top="{rect.y * scale}px"
          style:width="{rect.w * scale}px" style:height="{rect.h * scale}px"></div>
      {/if}
    </div>
    <label class="field"><span>Zoom</span><input type="range" min="1" max="4" step="0.01" bind:value={zoom} /></label>
    <div class="row">
      <span class="muted">{rect ? `${rect.w} × ${rect.h} px` : ""} · drag to move</span>
      <span class="grow"></span>
      <button class="btn" onclick={(e) => e.currentTarget.closest("dialog")?.close()}>Cancel</button>
      <button class="btn primary" disabled={!rect} onclick={() => rect && onapply(rect)}>Apply</button>
    </div>
  </div>
</dialog>

<style>
  .backdrop[open] { display: grid; place-items: center; }
  .backdrop::backdrop { background: rgb(0 0 0 / 0.7); }
  .dialog { display: grid; gap: 12px; width: min(760px, 94vw); }
  .stage { position: relative; justify-self: center; max-width: 100%; cursor: grab; touch-action: none; user-select: none; }
  .stage:active { cursor: grabbing; }
  .stage img { display: block; max-width: 100%; max-height: 60vh; }
  .frame { position: absolute; border: 2px solid white; box-shadow: 0 0 0 9999px rgb(0 0 0 / 0.55); pointer-events: none; }
  .row { display: flex; align-items: center; gap: 8px; }
  .grow { flex: 1; }
</style>
