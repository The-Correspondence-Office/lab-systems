<script lang="ts">
  // Everything the lab made or got: results by day, with filters, search and actions on a selection.
  import { lab } from "../lib/lab.svelte";
  import { byDay } from "../lib/gallery";
  import { targetsFor, type Target } from "../lib/handoff";
  import { generationKinds } from "../lib/trained-loras";
  import type { GalleryFilter, Item, Media } from "../lib/types";
  import Tile from "./Tile.svelte";

  let { inspect }: { inspect?: (item: Item) => void } = $props();
  let selected = $state<number[]>([]);
  let upload: HTMLInputElement;
  let uploading = $state(false);
  let uploaded = $state(0);
  let failedUploads = $state(0);
  let confirming = $state<"prune" | "delete" | null>(null);
  let cleanup = $state<HTMLDetailsElement>();

  async function addUploads(files: File[]) {
    if (uploading || !files.length) return;
    uploading = true;
    uploaded = 0;
    failedUploads = 0;
    try {
      uploaded = (await lab.upload(files, { announce: false })).length;
      failedUploads = files.length - uploaded;
    } finally { upload.value = ""; uploading = false; }
  }

  const views: { label: string; filter: GalleryFilter }[] = [
    { label: "Results", filter: { origin: "job" } },
    { label: "Favorites", filter: { origin: "job", favorites: true } },
    { label: "Uploads", filter: { origin: "upload" } },
  ];
  const mediaChoices: { label: string; media?: Media }[] = [
    { label: "All" }, { label: "Images", media: "image" }, { label: "Videos", media: "video" }, { label: "Audio", media: "audio" }, { label: "Meshes", media: "mesh" }, { label: "Scenes", media: "scene" },
  ];
  const sameView = (f: GalleryFilter) => f.origin === lab.filter.origin && !!f.favorites === !!lab.filter.favorites;
  const results = $derived(lab.filter.origin !== "upload");
  // Create can also open a filtered Library for a source-specific slot.
  $effect(() => {
    search = lab.filter.q ?? "";
    selected = [];
    confirming = null;
    clearTimeout(searchTimer);
  });
  const setFilter = (f: GalleryFilter) => lab.setFilter(f);

  // The search waits for a pause in typing.
  let search = $state(lab.filter.q ?? "");
  let searchTimer: ReturnType<typeof setTimeout> | undefined;
  function onsearch() {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(async () => {
      const q = search.trim();
      if ((lab.filter.q ?? "") === q) return;
      const typed = search;
      const request = setFilter({ ...lab.filter, q: q || undefined });
      const filter = lab.filter;
      await request;
      if (lab.filter === filter && search === q) search = typed; // keep the spaces the user typed
    }, 300);
  }

  const days = $derived(byDay(lab.items, lab.now));
  const chosen = $derived(lab.items.filter((i) => selected.includes(i.id)));
  const targets = $derived(targetsFor(lab.kinds, chosen));

  function toggle(item: Item) {
    confirming = null;
    selected = selected.includes(item.id) ? selected.filter((id) => id !== item.id) : [...selected, item.id];
  }
  // With a selection open, a click on a tile changes the selection.
  const open = (item: Item) => (chosen.length ? toggle(item) : inspect ? inspect(item) : lab.show(item, lab.items));

  function useAsInput(t: Target) {
    lab.compose({ kind: t.kind.id, inputs: { [t.field]: chosen.map((i) => ({ item: i.id })) } });
    selected = [];
  }
  async function favoriteChosen() {
    await Promise.all(chosen.filter((i) => !i.favorite).map((i) => lab.favorite(i)));
    selected = [];
  }
  async function deleteChosen() {
    const items = chosen;
    confirming = null;
    selected = [];
    let gone = 0;
    for (const item of items) if (await lab.remove(item)) gone++;
    if (gone) lab.say(`Deleted ${gone} ${gone === 1 ? "item" : "items"}`);
  }
  async function prune() {
    confirming = null;
    if (cleanup) cleanup.open = false;
    await lab.prune();
  }
</script>

<!-- svelte-ignore a11y_no_static_element_interactions (dropping files is an extra way to use the Upload button) -->
<section class="library" class:selecting={chosen.length > 0} aria-label="Library"
  ondragover={(e) => { if (e.dataTransfer?.types.includes("Files")) e.preventDefault(); }}
  ondrop={(e) => { if (e.dataTransfer?.files.length) { e.preventDefault(); addUploads(Array.from(e.dataTransfer.files)); } }}>
  <div class="toolbar">
    <div class="seg" role="group" aria-label="View">
      {#each views as v}
        <button aria-pressed={sameView(v.filter)} onclick={() => setFilter({ ...v.filter, media: lab.filter.media, q: v.filter.origin === "job" ? lab.filter.q : undefined, kind: v.filter.origin === "job" ? lab.filter.kind : undefined })}>{v.label}</button>
      {/each}
    </div>
    <div class="seg" role="group" aria-label="Media">
      {#each mediaChoices as m}
        <button aria-pressed={lab.filter.media === m.media} onclick={() => setFilter({ ...lab.filter, media: m.media })}>{m.label}</button>
      {/each}
    </div>
    {#if results}
      <select aria-label="Model" value={lab.filter.kind ?? ""} onchange={(e) => setFilter({ ...lab.filter, kind: e.currentTarget.value || undefined })}>
        <option value="">All models</option>
        {#each generationKinds(lab.kinds) as k (k.id)}<option value={k.id}>{k.title}</option>{/each}
      </select>
      <input type="search" aria-label="Search prompts" placeholder="Search prompts" bind:value={search} oninput={onsearch} />
    {/if}
    <span class="grow"></span>
    <button class="btn" disabled={uploading} onclick={() => upload.click()}>{uploading ? "Uploading…" : "Upload"}</button>
    <input bind:this={upload} type="file" multiple accept="image/*,video/*,audio/*,.glb,model/gltf-binary" hidden
      onchange={(e) => addUploads(Array.from(e.currentTarget.files ?? []))} />
    {#if lab.canPrune}
      <details class="cleanup" bind:this={cleanup} ontoggle={() => (confirming = null)}>
        <summary class="btn">Cleanup</summary>
        <div class="cleanup-menu">
          {#if confirming === "prune"}
            <p role="alert">Delete unprotected results, including those on pages not loaded yet? Cleanup keeps favorites, saved character references and all saved dialogue takes, including unselected takes. Inputs of active jobs and kept results also stay. This cannot be undone.</p>
            <div class="row">
              <button class="btn small danger" onclick={prune}>Delete them</button>
              <button class="btn small" onclick={() => (confirming = null)}>Keep them</button>
            </div>
          {:else}
            <button class="btn danger" onclick={() => (confirming = "prune")}>Delete all but favorites</button>
          {/if}
        </div>
      </details>
    {/if}
  </div>

  {#if uploaded || failedUploads}
    <div class="notice">
      <span role="status">Uploaded {uploaded} {uploaded === 1 ? "file" : "files"}.{#if failedUploads}{" "}{failedUploads} {failedUploads === 1 ? "file" : "files"} could not be uploaded.{/if}</span>
      {#if uploaded}<button class="btn small" onclick={() => setFilter({ origin: "upload" })}>View uploads</button>{/if}
    </div>
  {/if}

  {#if lab.items.length === 0}
    <p class="muted empty">{!lab.loaded ? "Loading…" : lab.filter.q || lab.filter.kind || lab.filter.media || lab.filter.favorites ? "Nothing matches these filters." : "Nothing here yet."}</p>
  {:else}
    {#each days as day (day.label)}
      <section class="day">
        <h3>{day.label}</h3>
        <div class="tiles">
          {#each day.items as item (item.id)}
            <Tile {item} selected={selected.includes(item.id)} onopen={open} onpick={toggle} />
          {/each}
        </div>
      </section>
    {/each}
    {#if lab.next !== null}<button class="btn more" disabled={lab.loadingMore} onclick={() => lab.loadMore()}>{lab.loadingMore ? "Loading…" : "Load more"}</button>{/if}
  {/if}

  {#if chosen.length}
    <div class="bulk" role="toolbar" aria-label="Selection">
      {#if confirming === "delete"}
        <span class="bad" role="alert">Delete {chosen.length} {chosen.length === 1 ? "item" : "items"}? Items used by active jobs, saved character references and dialogue takes stay. This cannot be undone.</span>
        <button class="btn small danger" onclick={deleteChosen}>Delete</button>
        <button class="btn small" onclick={() => (confirming = null)}>Keep</button>
      {:else}
        <strong class="num">{chosen.length} selected</strong>
        {#each targets as t}
          <button class="btn small" disabled={!t.kind.available} title={t.kind.reason ?? ""} onclick={() => useAsInput(t)}>
            {t.kind.title} · {t.field.replaceAll("_", " ")}
          </button>
        {/each}
        {#if !targets.length}<span class="muted small">No job kind takes this selection.</span>{/if}
        <button class="btn small" onclick={favoriteChosen}>Favorite</button>
        <button class="btn small danger" onclick={() => (confirming = "delete")}>Delete</button>
        <button class="btn small ghost" onclick={() => (selected = [])}>Clear</button>
      {/if}
    </div>
  {/if}
</section>

<style>
  .library { display: grid; grid-template-columns: minmax(0,1fr); gap: 16px; align-content: start; padding-bottom: 80px; min-height: calc(100vh - var(--top) - 32px); }
  .toolbar .seg { flex-wrap: wrap; min-width: 0; }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .toolbar select, .toolbar input[type="search"] { padding: 7px 10px; border: 1px solid var(--line); border-radius: 8px; background: var(--field); }
  .toolbar select { max-width: 220px; }
  .toolbar input[type="search"] { width: 200px; }
  .notice { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px; border-radius: 10px; background: var(--accent-soft); }
  .empty { margin: 40px 0; text-align: center; }
  .cleanup { position: relative; }
  .cleanup summary { cursor: pointer; list-style: none; }
  .cleanup-menu { position: absolute; right: 0; top: calc(100% + 4px); z-index: 5; display: grid; gap: 8px; width: max-content; max-width: min(340px, 80vw); padding: 8px; border: 1px solid var(--line-strong); border-radius: 8px; background: var(--panel); }
  .cleanup-menu p { margin: 0; font-size: 0.86rem; }
  .row { display: flex; gap: 8px; }
  .day { display: grid; grid-template-columns: minmax(0,1fr); gap: 10px; }
  h3 { margin: 0; font-size: 0.78rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  /* Rows of tiles in their own aspect ratio; each row fills the width. */
  .tiles { display: flex; flex-wrap: wrap; gap: 8px; --h: 190px; --fill: 1; }
  .tiles::after { content: ""; flex: 12 1 0; }
  .more { justify-self: center; }
  .bulk { max-height: 48dvh; overflow: auto; position: fixed; left: 50%; bottom: 18px; z-index: 15; transform: translateX(-50%); display: flex; flex-wrap: wrap; align-items: center; gap: 8px; max-width: calc(100vw - 32px); padding: 9px 12px; border: 1px solid var(--accent); border-radius: 12px; background: var(--panel); box-shadow: 0 12px 40px rgb(0 0 0 / 0.6); }
  .small { font-size: 0.82rem; }
  @media (max-width: 600px) { .tiles { --h: 120px; } .toolbar input[type="search"] { width: 100%; } }
</style>
