<script lang="ts">
  import { tick, untrack } from "svelte";
  import { modal } from "../lib/modal";
  import { compileLayout, labels, openLayout, validBox, validDimension, type Box, type Canvas, type EditItem } from "../lib/moss-layout";

  let { prompt, width, height, stale, onapply, onclose }: {
    prompt: string; width: unknown; height: unknown; stale: boolean;
    onapply: (prompt: string) => void; onclose: () => void;
  } = $props();
  const uid = $props.id();
  const initial = untrack(() => {
    if (!validDimension(width) || !validDimension(height)) {
      return { error: "Set Create's width and height to multiples of 16 from 512 to 2048." };
    }
    const canvas = { width, height };
    try {
      const layout = openLayout(prompt, canvas);
      const centered = layout.items.length > 0 && JSON.parse(prompt).bbox_coord_space === "abs_centralized";
      return { canvas, layout, before: centered ? JSON.stringify(layout) : undefined, original: prompt };
    }
    catch (e) { return { error: `${(e as Error).message} Edit the prompt in Create, then reopen the editor.` }; }
  });
  const canvas = initial.canvas;
  let summary = $state(initial.layout?.summary ?? { caption: "" });
  let items = $state<EditItem[]>(initial.layout?.items ?? []);
  let selected = $state(0);
  const item = $derived(items[selected]);
  const edges = ["Left", "Top", "Right", "Bottom"];
  let dialog: HTMLDialogElement;
  let error = $state("");
  let errorSummary = $state<HTMLParagraphElement>();

  type Point = [number, number];
  type Drag = { id: number; start: Point; index: number; box?: Box; resize: boolean };
  let drag: Drag | undefined;
  let preview = $state<Box>();
  let dragging = $state<number>();

  const clamp = (n: number, min: number, max: number) => Math.min(max, Math.max(min, n));
  function point(e: PointerEvent, element: HTMLElement, canvas: Canvas): Point {
    const rect = element.getBoundingClientRect();
    return [Math.round(clamp((e.clientX - rect.left) / rect.width, 0, 1) * canvas.width),
      Math.round(clamp((e.clientY - rect.top) / rect.height, 0, 1) * canvas.height)];
  }
  function add(bbox: Box) {
    items.push({ bbox, label: "object", caption: "" });
    selected = items.length - 1;
  }
  function begin(e: PointerEvent & { currentTarget: HTMLDivElement }) {
    if (!canvas || drag || e.button !== 0 || !e.isPrimary) return;
    const target = (e.target as HTMLElement).closest<HTMLElement>("[data-box]");
    const index = target ? Number(target.dataset.box) : -1;
    const bbox = items[index]?.bbox;
    if (target) selected = index;
    const box = validBox(bbox, canvas) ? [...bbox] as Box : undefined;
    drag = { id: e.pointerId, start: point(e, e.currentTarget, canvas), index, box,
      resize: (e.target as HTMLElement).classList.contains("resize") };
    dragging = index;
    e.currentTarget.setPointerCapture(e.pointerId);
  }
  function move(e: PointerEvent & { currentTarget: HTMLDivElement }) {
    if (!canvas || !drag || drag.id !== e.pointerId) return;
    const [x, y] = point(e, e.currentTarget, canvas);
    const [sx, sy] = drag.start;
    if (!drag.box) {
      preview = [Math.min(x, sx), Math.min(y, sy), Math.max(x, sx), Math.max(y, sy)];
      return;
    }
    const [left, top, right, bottom] = drag.box;
    const dx = x - sx, dy = y - sy;
    if (drag.resize) {
      preview = [left, top, clamp(right + dx, Math.min(right, left + 1), canvas.width),
        clamp(bottom + dy, Math.min(bottom, top + 1), canvas.height)];
    } else {
      const offsetX = clamp(dx, -left, canvas.width - right);
      const offsetY = clamp(dy, -top, canvas.height - bottom);
      preview = [left + offsetX, top + offsetY, right + offsetX, bottom + offsetY];
    }
  }
  function cancelDrag(e: PointerEvent) {
    if (drag?.id !== e.pointerId) return;
    drag = undefined;
    preview = undefined;
    dragging = undefined;
  }
  function finish(e: PointerEvent & { currentTarget: HTMLDivElement }) {
    if (!canvas || !drag || drag.id !== e.pointerId) return;
    move(e);
    if (validBox(preview, canvas)) {
      if (drag.box) items[drag.index].bbox = preview;
      else add(preview);
    }
    cancelDrag(e);
  }

  async function apply(e: SubmitEvent) {
    e.preventDefault();
    if (!canvas || stale) return;
    try {
      const compiled = compileLayout(summary, items, canvas);
      onapply(initial.before === JSON.stringify({ summary, items }) ? initial.original! : compiled);
    }
    catch (e) {
      error = (e as Error).message;
      await tick();
      errorSummary?.focus();
    }
  }
</script>

<dialog class="panel editor" aria-labelledby="{uid}-title" bind:this={dialog} use:modal onclose={onclose}>
  <h2 id="{uid}-title">MOSS layout editor</h2>
  {#if stale || !canvas}
    <p class="bad" role="alert">{stale ? "Create's prompt or canvas changed. Close and reopen the editor." : initial.error}</p>
    <button class="btn" type="button" onclick={() => dialog.close()}>Cancel</button>
  {:else}
    <form onsubmit={apply} oninput={() => (error = "")} novalidate>
      <label class="field"><span>Scene caption</span><textarea rows="2" required bind:value={summary.caption}></textarea></label>
      <p class="muted"><strong>{canvas.width} × {canvas.height} px</strong> · Drag empty space to draw, a box to move, or its lower-right corner to resize. Use Add box and the edge fields to edit without dragging.</p>
      <div class="stage" aria-hidden="true" style:--ratio={canvas.width / canvas.height}
        onpointerdown={begin} onpointermove={move} onpointerup={finish} onpointercancel={cancelDrag} onlostpointercapture={cancelDrag}>
        {#each items as box, index}
          {@const bbox = dragging === index && preview ? preview : box.bbox}
          {#if validBox(bbox, canvas)}
            {@render outline(bbox, canvas, index, box.label)}
          {/if}
        {/each}
        {#if dragging === -1 && validBox(preview, canvas)}{@render outline(preview, canvas)}{/if}
      </div>
      <div class="controls">
        <button class="btn" type="button" onclick={() => add([canvas.width / 4, canvas.height / 4, canvas.width / 2, canvas.height / 2])}>Add box</button>
        {#if item}
          <label class="field pick"><span>Selected box</span>
            <select bind:value={selected}>
              {#each items as box, index}<option value={index}>{index + 1}. {box.caption || box.label}</option>{/each}
            </select>
          </label>
          <button class="btn" type="button" onclick={async (e) => {
            const controls = e.currentTarget.parentElement;
            items.splice(selected, 1);
            selected = Math.max(0, Math.min(selected, items.length - 1));
            await tick();
            if (!items.length) controls?.querySelector("button")?.focus();
          }}>Remove box</button>
        {/if}
      </div>
      {#if item}
        <div class="details">
          <label class="field"><span>Type</span>
            <select bind:value={item.label}>
              {#each labels as label}<option value={label}>{label}</option>{/each}
            </select>
          </label>
          <label class="field"><span>Box caption</span><textarea rows="1" required bind:value={item.caption}></textarea></label>
        </div>
        {#if item.label === "text" || item.text !== undefined}
          <label class="field"><span>Exact text</span><textarea rows="2" required bind:value={item.text}></textarea></label>
          {#if item.label !== "text"}<button class="btn" type="button" onclick={() => { delete item.text; }}>Remove exact text</button>{/if}
        {/if}
        <fieldset class="edges">
          <legend>Box edges (pixels from the top-left)</legend>
          {#each edges as edge, i}
            <label class="field"><span>{edge}</span><input type="number" min="0" max={i % 2 ? canvas.height : canvas.width} step="any" required bind:value={item.bbox[i]} /></label>
          {/each}
        </fieldset>
      {/if}
      {#if error}<p class="bad" role="alert" tabindex="-1" bind:this={errorSummary}>{error}</p>{/if}
      <div class="actions">
        <button class="btn" type="button" onclick={() => dialog.close()}>Cancel</button>
        <button class="btn primary" type="submit">Apply to prompt</button>
      </div>
    </form>
  {/if}
</dialog>

{#snippet outline([left, top, right, bottom]: Box, canvas: Canvas, index?: number, label?: string)}
  {@const active = index === selected}
  <div class="box" class:active class:preview={index === undefined} data-box={index}
    style:left="{100 * left / canvas.width}%" style:top="{100 * top / canvas.height}%"
    style:width="{100 * (right - left) / canvas.width}%" style:height="{100 * (bottom - top) / canvas.height}%">
    {#if index !== undefined}<span class="tag">{index + 1} · {label}</span>{/if}
    {#if active}<span class="resize"></span>{/if}
  </div>
{/snippet}

<style>
  .editor { width: min(42rem, calc(100% - 1rem)); max-height: calc(100% - 1rem); overflow: auto; overscroll-behavior: contain; }
  .editor::backdrop { background: rgb(0 0 0 / 0.7); }
  h2 { margin: 0 0 0.75rem; }
  p { margin: 0; }
  form { display: grid; gap: 0.75rem; }
  .field textarea { min-height: auto; }
  .stage {
    position: relative; justify-self: center; width: min(100%, var(--ratio) * 42svh); aspect-ratio: var(--ratio);
    outline: 1px solid var(--line); background: var(--field); overflow: hidden;
    cursor: crosshair; touch-action: none; -webkit-user-select: none; user-select: none;
  }
  .box { position: absolute; outline: 1px dashed currentColor; outline-offset: -1px; cursor: grab; }
  .box.active { outline: 2px solid var(--accent); outline-offset: -2px; z-index: 1; }
  .box.preview { pointer-events: none; z-index: 2; outline: 2px dashed var(--accent); }
  .tag { display: block; width: max-content; max-width: 100%; overflow: hidden; background: var(--field); padding-inline: 4px; font-size: 0.75rem; pointer-events: none; }
  .resize { position: absolute; right: 0; bottom: 0; width: 24px; height: 24px; cursor: nwse-resize; }
  .resize::after { content: ""; position: absolute; right: 1px; bottom: 1px; width: 8px; height: 8px; background: var(--accent); }
  .controls, .actions { display: flex; flex-wrap: wrap; align-items: end; gap: 0.5rem; }
  .actions { justify-content: end; }
  .pick { flex: 1 1 9rem; min-width: 0; }
  .details { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 3fr); gap: 0.5rem; }
  .edges { display: grid; grid-template-columns: repeat(auto-fit, minmax(65px, 1fr)); gap: 0.5rem; min-inline-size: 0; border: 1px solid var(--line); border-radius: 8px; }
  .edges input { width: 100%; }
</style>
