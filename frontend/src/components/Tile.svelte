<script lang="ts">
  // One result in a row of tiles: its own aspect ratio, favorite and (in the Library) select on the tile.
  import { meshPreview } from "../lib/meshPreview";
  import { lab } from "../lib/lab.svelte";
  import type { Item } from "../lib/types";

  let { item, selected, onopen, onpick, label }: {
    item: Item;
    label?: string;
    selected?: boolean; // undefined: this row has no selection
    onopen: (item: Item) => void;
    onpick?: (item: Item) => void;
  } = $props();
  let tile: HTMLDivElement;
  let preview = $state<string>();
  $effect(() => {
    preview = undefined;
    if (item.media !== "mesh" || item.thumb) return;
    return meshPreview(tile, item.url, src => preview = src);
  });
  const ratio = $derived(item.width && item.height ? Math.min(2.4, Math.max(0.5, item.width / item.height)) : 1);
</script>

<div bind:this={tile} class="tile" class:selected style:--ar={ratio}>
  <button class="open" aria-label="{label ?? item.media} {item.id}{item.favorite ? ', favorite' : ''}" onclick={() => onopen(item)}>
    {#if item.thumb || preview}<img src={item.thumb || preview} alt="" loading="lazy" />{:else}<span class="placeholder">{item.media === "mesh" ? "GLB" : item.media === "audio" ? "♪" : item.media}</span>{/if}
  </button>
  {#if item.media !== "image"}<span class="badge num">{item.media === "video" ? "▶" : item.media === "mesh" || item.media === "scene" ? "3D" : "♪"}{item.duration ? ` ${item.duration.toFixed(1)} s` : ""}</span>{/if}
  {#if onpick}
    <button class="mark pick" aria-label="Select {item.media} {item.id}" aria-pressed={!!selected} onclick={() => onpick(item)}>{selected ? "☑" : "☐"}</button>
  {/if}
  <button class="mark star" class:on={item.favorite} aria-label="Favorite {item.media} {item.id}" aria-pressed={item.favorite} onclick={() => lab.favorite(item)}>{item.favorite ? "★" : "☆"}</button>
</div>

<style>
  /* --fill: 1 lets the tiles of a row grow by their aspect until the row is full. */
  .tile { position: relative; flex: calc(var(--ar) * var(--fill, 0)) 1 calc(var(--ar) * var(--h)); height: var(--h); min-width: 0; max-width: 100%; border: 1px solid var(--line); border-radius: 8px; background: #000; overflow: hidden; }
  .tile:hover { border-color: var(--line-strong); }
  .tile.selected { outline: 2px solid var(--accent); outline-offset: -2px; }
  .open { display: grid; place-items: center; width: 100%; height: 100%; padding: 0; border: 0; background: none; cursor: zoom-in; }
  .open:focus-visible { outline-offset: -2px; }
  img { width: 100%; height: 100%; object-fit: cover; }
  .placeholder { font-size: 2.2rem; color: var(--muted); }
  .badge { position: absolute; left: 6px; bottom: 6px; padding: 1px 6px; border-radius: 6px; background: rgb(0 0 0 / 0.65); font-size: 0.72rem; pointer-events: none; }
  .mark { position: absolute; top: 6px; padding: 1px 6px; border: 0; border-radius: 6px; background: rgb(0 0 0 / 0.6); color: #fff; opacity: 0; }
  .pick { left: 6px; }
  .star { right: 6px; }
  .star.on { color: #ffd36b; }
  .tile:hover .mark, .mark:focus-visible, .star.on, .tile.selected .pick, :global(.selecting) .pick { opacity: 1; }
  @media (hover: none) { .mark { opacity: 1; } }
</style>
