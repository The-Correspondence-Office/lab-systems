<script lang="ts">
  import Inspector from "./Inspector.svelte";
  import { modal } from "../lib/modal";
  import ResultMedia from "./ResultMedia.svelte";
  import Toasts from "./Toasts.svelte";
  import { lab } from "../lib/lab.svelte";

  const item = $derived(lab.open!);
  const sceneFiles = $derived(item.kind === "gvhmr.capture" || item.kind === "kimodo.motion" ? ["motion.bvh", "skeleton.mp4", "scene.json"] :
    item.kind === "fdanyone.views" ? ["cameras.json", "scene.json"] :
    item.kind === "fdanyone.reconstruct" ? ["orbit.mp4", "latest.npz", "motion.bin", "scene.json"] : null);
  const list = $derived(lab.openList ?? lab.items);
  const index = $derived(list.findIndex((i) => i.id === item.id));
  let dialog: HTMLDialogElement;
  let confirming = $state(false);
  // The filmstrip: the neighbors of the open item in its list.
  const strip = $derived(index < 0 ? [] : list.slice(Math.max(0, index - 5), index + 6));

  $effect(() => {
    item.id;
    confirming = false;
  });

  // A click on empty space (not on the media or the panels) closes the lightbox. The press must start
  // there too: selecting text in the details and releasing over empty space must not close it.
  const empty = (t: EventTarget | null) => t instanceof HTMLElement && ["backdrop", "media", "stage", "main", "strip"].some((c) => t.classList.contains(c));
  let pressedOutside = false;
  function outside(e: MouseEvent) {
    if (pressedOutside && empty(e.target)) (e.currentTarget as HTMLDialogElement).close();
  }

  function step(delta: number) {
    const next = list[index + delta];
    if (next) lab.show(next, list);
  }

  function onkey(e: KeyboardEvent) {
    const t = e.target;
    if (t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement || t instanceof HTMLMediaElement) return;
    if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === "f") lab.favorite(item);
  }

  async function remove() {
    confirming = false;
    dialog.focus(); // the Delete button goes away: keep the keys working
    const removed = item;
    const next = list[index + 1] ?? list[index - 1] ?? null;
    const from = list;
    if (await lab.remove(removed) && dialog?.open && lab.open?.id === removed.id) {
      if (next) lab.show(next, from.filter((i) => i.id !== removed.id)); else lab.open = null;
    }
  }
</script>

<dialog class="backdrop" tabindex="-1" use:modal bind:this={dialog} aria-label="Item {item.id}" onclose={() => (lab.open = null)} onkeydown={onkey}
  onmousedown={(e) => (pressedOutside = empty(e.target))} onclick={outside}>
  <div class="box">
    <div class="main">
      <div class="stage">
        <button class="nav" disabled={index <= 0} onclick={() => step(-1)} title="Previous (←)" aria-label="Previous">‹</button>
        <div class="media">
          <ResultMedia {item} expanded />
        </div>
        <button class="nav" disabled={index < 0 || index >= list.length - 1} onclick={() => step(1)} title="Next (→)" aria-label="Next">›</button>
      </div>
      {#if strip.length > 1}
        <div class="strip">
          {#each strip as other (other.id)}
            <button class:on={other.id === item.id} aria-label="Show {other.media} {other.id}" aria-current={other.id === item.id} onclick={() => lab.show(other, list)}>
              {#if other.thumb}<img src={other.thumb} alt="" />{:else}{other.media === "mesh" ? "GLB" : other.media === "audio" ? "♪" : other.media}{/if}
            </button>
          {/each}
        </div>
      {/if}
    </div>
    <aside class="side">
      <div class="row">
        <h2 class="grow">{item.kind ? lab.kind(item.kind)?.title ?? item.kind : "Upload"}</h2>
        <button class="btn small ghost" onclick={(e) => e.currentTarget.closest("dialog")?.close()} title="Close (Esc)" aria-label="Close">✕</button>
      </div>
      <div class="row">
        <button class="btn" class:on={item.favorite} aria-pressed={item.favorite} onclick={() => lab.favorite(item)} title="Favorite (F)">{item.favorite ? "★ Favorite" : "☆ Favorite"}</button>
        {#if item.media === "scene"}
          <a class="btn" href={item.url} download="scene.zip">Download ZIP{sceneFiles ? "" : " (includes COLMAP)"}</a>
          {#each sceneFiles ?? ["scene.splat", "points.ply", "scene.json"] as file}
            <a class="btn small" href="{item.url}/{file}" download={file}>{file}</a>
          {/each}
        {:else}
          <a class="btn" href={item.url} download={item.media === "mesh" ? `${item.id}.glb` : true}>Download{item.media === "mesh" ? " GLB" : ""}</a>
        {/if}
      </div>
      <Inspector {item} inspect={(source) => lab.show(source, [source])} oncompose={() => (lab.open = null)} />
      <div class="row">
        {#if confirming}
          <span class="bad" role="alert">Delete this item? This cannot be undone.</span>
          <button class="btn small danger" onclick={remove}>Delete</button>
          <button class="btn small" onclick={() => (confirming = false)}>Keep</button>
        {:else}
          <button class="btn small danger" onclick={() => { confirming = true; dialog.focus(); }}>Delete</button>
        {/if}
      </div>
    </aside>
  </div>
  <Toasts />
</dialog>

<style>
  .backdrop[open] { display: grid; grid-template: minmax(0, 1fr) / minmax(0, 1fr); }
  .backdrop::backdrop { background: rgb(6 7 10 / 0.94); }
  .box { display: grid; grid-template-columns: minmax(0, 1fr) 340px; min-height: 0; height: 100%; }
  .main { display: grid; grid-template-rows: minmax(0, 1fr) auto; min-width: 0; min-height: 0; }
  .stage { display: grid; grid-template-columns: 44px minmax(0, 1fr) 44px; align-items: center; min-height: 0; padding: 20px 4px; }
  .media { display: grid; grid-template: minmax(0, 1fr) / minmax(0, 1fr); place-items: center; min-width: 0; min-height: 0; height: 100%; }
  /* Fit the preview into the space left after the panel and the filmstrip. */
  .nav { padding: 20px 8px; border: 0; background: none; color: var(--muted); font-size: 1.8rem; }
  .nav:hover:not(:disabled) { color: var(--text); }
  .strip { display: flex; justify-content: center; gap: 6px; padding: 0 10px 14px; overflow: hidden; }
  .strip button { flex: none; display: grid; place-items: center; width: 56px; height: 56px; padding: 0; border: 1px solid var(--line); border-radius: 6px; background: #000; color: var(--muted); overflow: hidden; opacity: 0.55; }
  .strip button.on { opacity: 1; outline: 2px solid var(--accent); }
  .strip img { width: 100%; height: 100%; object-fit: cover; }
  .side { display: grid; gap: 16px; align-content: start; overflow-y: auto; padding: 16px; border-left: 1px solid var(--line); background: var(--panel); }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  a.btn { text-decoration: none; }
  @media (max-width: 900px) {
    .backdrop[open] { overflow-y: auto; }
    .box { grid-template-columns: minmax(0, 1fr); grid-template-rows: minmax(55vh, 1fr) auto; height: auto; min-height: 100%; }
    .side { border-left: 0; border-top: 1px solid var(--line); overflow: visible; }
  }
</style>
