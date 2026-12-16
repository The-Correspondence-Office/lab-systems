<script lang="ts">
  import { onMount } from "svelte";
  import type { Api } from "../lib/api";
  import type { Character } from "../lib/studio";
  import type { Item } from "../lib/types";
  import { meshPreview } from "../lib/meshPreview";

  let { api, useCharacter }: { api: Api; useCharacter: (character: Character, target?: string) => void } = $props();
  const speakers = "Vivian Serena Uncle_Fu Dylan Eric Ryan Aiden Ono_Anna Sohee".split(" ");
  const languages = "Auto Chinese English Japanese Korean German French Russian Portuguese Spanish Italian".split(" ");
  const blank: Character = { id: 0, revision: 0, name: "", description: "", personality: "", images: [], mesh: 0, loras: [],
    mode: "custom", speaker: "Vivian", language: "Auto", instruction: "", reference: 0, reference_text: "" };
  let list = $state.raw<Character[]>();
  let draft = $state<Character>();
  let loras = $state("");
  let deleting = $state(0);
  let busy = $state(false);
  let error = $state("");

  async function run(action: () => Promise<void>) {
    busy = true; error = "";
    try { await action(); }
    catch (e) { error = e instanceof Error ? e.message : String(e); }
    finally { busy = false; }
  }
  const load = () => run(async () => { list = await api.studio.characters(); });
  onMount(load);

  function edit(c?: Character) {
    deleting = 0; error = ""; picker = undefined;
    draft = c && structuredClone(c);
    if (draft && !draft.speaker) draft.speaker = speakers[0];
    loras = c?.loras.join(", ") ?? "";
  }
  function save(c: Character) {
    return run(async () => {
      const saved = await api.studio.saveCharacter({ ...$state.snapshot(c), name: c.name.trim(),
        loras: loras.split(/[,\n]/).map(s => s.trim()).filter(Boolean),
        speaker: c.mode === "custom" ? c.speaker : "", instruction: c.mode === "clone" ? "" : c.instruction,
        reference: c.mode === "clone" ? c.reference : 0, reference_text: c.mode === "clone" ? c.reference_text : "" });
      list = c.id ? list!.map(row => row.id === c.id ? saved : row) : [saved, ...list!];
      edit();
    });
  }
  function remove(c: Character) {
    return run(async () => {
      await api.studio.deleteCharacter(c);
      list = list!.filter(row => row.id !== c.id);
      deleting = 0;
    });
  }

  type Kind = "image" | "mesh" | "audio";
  let picker = $state<Kind>();
  let before = $state<number>();
  const page = $derived(picker && api.items({ media: picker }, before));
  const previews = new Map<number, Promise<Item>>();
  function lookup(id: number) {
    if (!previews.has(id)) previews.set(id, api.item(id));
    return previews.get(id)!;
  }
  function choose(item: Item) {
    previews.set(item.id, Promise.resolve(item));
    if (picker === "image") draft!.images.push({ item: item.id, label: "" });
    else if (picker === "mesh") draft!.mesh = item.id;
    else draft!.reference = item.id;
    picker = undefined;
  }
  function preview(img: HTMLImageElement, url: string) {
    return { destroy: meshPreview(img, url, src => img.src = src) };
  }
</script>

{#snippet thumb(item: Item)}
  {#if item.media === "audio"}<audio controls preload="none" src={item.url}></audio>
  {:else if item.media === "mesh" && !item.thumb}<img alt="Mesh #{item.id}" use:preview={item.url} />
  {:else}<img loading="lazy" src={item.thumb || item.url} alt="" />{/if}
{/snippet}

{#snippet selected(id: number)}
  {#await lookup(id)}#{id}{:then item}{@render thumb(item)}{:catch}<span class="muted">Unavailable #{id}</span>{/await}
{/snippet}

{#snippet library(kind: Kind, action: string)}
  <button class="btn small" onclick={() => { before = undefined; picker = kind; }}>{action}</button>
  {#if picker === kind && page}
    <div class="panel stack">
      <div class="row"><strong class="grow">Library · {kind}</strong><button class="btn small" onclick={() => picker = undefined}>Close</button></div>
      {#await page}Loading…{:then result}
        <div class="row tiles">
          {#each result.items as item (item.id)}
            <div class="row">
              {#if kind === "audio"}{@render thumb(item)}{/if}
              <button class="btn small" disabled={kind === "image" && draft?.images.some(i => i.item === item.id)} onclick={() => choose(item)}>
                {#if kind !== "audio"}{@render thumb(item)}{/if}#{item.id}
              </button>
            </div>
          {:else}<span class="muted">No matching items in Library.</span>{/each}
        </div>
        {#if result.next}<button class="btn small" onclick={() => before = result.next!}>Older</button>{/if}
      {:catch e}<span role="alert" class="bad">{String(e)}</span>{/await}
    </div>
  {/if}
{/snippet}

<section class="panel stack">
  <div class="row"><h2 class="grow">Private characters</h2>
    {#if list && !draft}<button class="btn primary" disabled={busy} onclick={() => edit(blank)}>New character</button>{/if}
  </div>
  {#if !list}
    {#if error}<button class="btn" onclick={load}>Retry</button>{:else}Loading…{/if}
  {:else if draft}
    <fieldset class="stack" disabled={busy}>
      <label class="field"><span>Name</span><input name="name" bind:value={draft.name} /></label>
      <label class="field"><span>Description</span><textarea bind:value={draft.description}></textarea></label>
      <label class="field"><span>Personality</span><textarea bind:value={draft.personality}></textarea></label>
      {#each draft.images as image, i (image.item)}
        <div class="row">{@render selected(image.item)}
          <label class="field grow"><span>Image label</span><input name="label" bind:value={image.label} /></label>
          <button class="btn small" onclick={() => draft!.images.splice(i, 1)}>Remove image</button>
        </div>
      {/each}
      {@render library("image", "Add image")}
      {#if draft.mesh}
        <div class="row">{@render selected(draft.mesh)}<button class="btn small" onclick={() => draft!.mesh = 0}>Remove mesh</button></div>
      {/if}
      {@render library("mesh", "Choose mesh")}
      <label class="field"><span>LoRA IDs (comma-separated)</span><input name="loras" bind:value={loras} /></label>
      <div class="row">
        <label class="field"><span>Voice</span><select name="mode" bind:value={draft.mode} onchange={() => picker = undefined}>
          <option value="custom">Custom</option><option value="design">Design</option><option value="clone">Clone</option>
        </select></label>
        {#if draft.mode === "custom"}
          <label class="field"><span>Speaker</span><select bind:value={draft.speaker}>{#each speakers as s}<option>{s}</option>{/each}</select></label>
        {/if}
        <label class="field"><span>Language</span><select bind:value={draft.language}>{#each languages as l}<option>{l}</option>{/each}</select></label>
      </div>
      {#if draft.mode === "clone"}
        {#if draft.reference}{@render selected(draft.reference)}{/if}
        {@render library("audio", "Choose audio")}
        <label class="field"><span>Reference transcript (optional)</span><textarea name="reference_text" maxlength="2000" bind:value={draft.reference_text}></textarea></label>
      {:else}
        <label class="field"><span>{draft.mode === "design" ? "Voice description" : "Delivery instruction (optional)"}</span>
          <textarea name="instruction" maxlength="1000" bind:value={draft.instruction}></textarea></label>
      {/if}
      <div class="row">
        <button class="btn primary" disabled={!draft.name.trim() || (draft.mode === "clone" && !draft.reference) || (draft.mode === "design" && !draft.instruction.trim())} onclick={() => save(draft!)}>Save</button>
        <button class="btn" onclick={() => edit()}>Cancel</button>
      </div>
    </fieldset>
  {:else}
    {#each list as c (c.id)}
      <div class="row">
        {#if c.images.length}{@render selected(c.images[0].item)}{/if}
        <strong class="grow">{c.name}</strong>
        {#if deleting === c.id}
          <button class="btn danger" disabled={busy} onclick={() => remove(c)}>Confirm delete</button>
          <button class="btn" disabled={busy} onclick={() => edit()}>Cancel</button>
        {:else}
          <button class="btn" disabled={busy} onclick={() => useCharacter(c)}>Use in Create</button>
          {#if c.images.length}<button class="btn" disabled={busy} onclick={() => useCharacter(c, "h3.ref2va")}>H3 video</button>{/if}
          <button class="btn" disabled={busy} onclick={() => useCharacter(c, "voice")}>Use voice</button>
          <button class="btn small" disabled={busy} onclick={() => edit(c)}>Edit</button>
          <button class="btn small danger" disabled={busy} onclick={() => deleting = c.id}>Delete</button>
        {/if}
      </div>
    {:else}<span class="muted">No characters yet.</span>{/each}
  {/if}
  {#if error}<span role="alert" class="bad">{error}</span>
    {#if list}<button class="btn" onclick={() => { if (!draft || confirm("Discard edits and reload characters?")) { edit(); load(); } }}>Reload characters</button>{/if}
  {/if}
</section>

<style>
  .stack { display: grid; gap: 10px; min-width: 0; overflow-wrap: anywhere; }
  fieldset { border: 0; margin: 0; padding: 0; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .tiles { max-height: 260px; overflow: auto; }
  img { display: block; width: 64px; height: 64px; border-radius: 6px; object-fit: cover; }
  audio { width: min(220px, 55vw); height: 36px; }
  .field textarea { min-height: 60px; }
</style>
