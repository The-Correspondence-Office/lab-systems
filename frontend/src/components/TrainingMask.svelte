<script lang="ts">
  import { lab } from "../lib/lab.svelte";
  import { hasSubjectMask } from "../lib/training-state";
  import type { Item, TrainingImage } from "../lib/types";
  import DrawEditor from "./DrawEditor.svelte";

  let { image, fixed, supported, onmask }: {
    image: TrainingImage; fixed: boolean; supported: boolean;
    onmask: (id: string, png: Blob | null) => Promise<boolean>;
  } = $props();
  let choices = $state<Item[]>([]);
  let next = $state<number | null>(null);
  let choosing = $state(false);
  let loading = $state(false);
  let error = $state("");
  let editing = $state<{ url?: string } | null>(null);
  const masked = $derived(hasSubjectMask(image));

  async function browse(before?: number) {
    choosing = loading = true;
    error = "";
    try {
      const page = await lab.api.items({ kind: "sam3.image", media: "image" }, before);
      // SAM 3 image output 0 is the mask; 1 and 2 are the cutout and preview.
      const matches = page.items.filter(i => i.output === 0 && i.width === image.width && i.height === image.height);
      choices = before ? [...choices, ...matches] : matches;
      next = page.next;
    } catch (e) { error = String(e); }
    finally { loading = false; }
  }

  async function apply(png: Blob) {
    if (!await onmask(image.id, png)) throw new Error("Mask not saved");
    editing = null;
    choosing = false;
  }
</script>

<details>
  <summary>Subject mask · {masked ? "saved" : "off"}</summary>
  {#if !supported}
    <p>Subject masks require MOSS SFT or Base.</p>
  {:else}
    <p>White trains the subject. Black has zero loss. Check the overlay before saving. Applying a mask saves it immediately.</p>
    {#if fixed}<p>Save your changes and finish any pending suggestions first.</p>{/if}
    <button class="btn small" disabled={fixed || loading} onclick={() => browse()}>Choose SAM 3 mask</button>
    <button class="btn small" disabled={fixed} onclick={() => editing = masked ? { url: `${image.url}/mask` } : {}}>{masked ? "Edit mask" : "Draw mask"}</button>
    {#if masked}<button class="btn small danger" disabled={fixed} onclick={() => onmask(image.id, null)}>Remove mask</button>{/if}
    {#if choosing}
      <p>Same-size SAM 3 masks. Select one to review and correct it.</p>
      {#each choices as item (item.id)}
        <button class="btn" disabled={fixed} onclick={() => editing = { url: item.url }}>
          <img width="60" height="60" src={item.thumb ?? item.url} alt="Mask #{item.id}" />
        </button>
      {/each}
      {#if loading}<p role="status">Loading masks…</p>
      {:else if error}<p class="bad">{error}</p>
      {:else if !choices.length}<p>No matches here. Use SAM 3 image in Create with the same source image.</p>{/if}
      {#if next}<button class="btn small" disabled={loading || fixed} onclick={() => browse(next!)}>Older results</button>{/if}
    {/if}
  {/if}
</details>
{#if editing}
  <DrawEditor url={image.url} mode="mask" maskUrl={editing.url} onapply={apply} onclose={() => editing = null} />
{/if}

<style>
  details { font-size: 0.84rem; }
  summary { cursor: pointer; }
  img { object-fit: contain; }
</style>
