<script lang="ts">
  import type { Input, Item, Job } from "../lib/types";
  import { lab } from "../lib/lab.svelte";
  import { labelOf } from "../lib/form";
  import { meshPreview } from "../lib/meshPreview";

  let { input, inspect }: { input: Input; inspect?: (item: Item) => void } = $props();
  async function resolve(ref: Input): Promise<{ item?: Item; job?: Job }> {
    if (ref.item_id) {
      const item = await lab.api.item(ref.item_id);
      return { item, job: item.job };
    }
    if (ref.source_job) {
      const job = await lab.api.job(ref.source_job);
      return { item: job.outputs.find(o => o.output === (ref.source_output ?? 0)), job };
    }
    return {};
  }
  const source = $derived(resolve(input));
  function preview(img: HTMLImageElement, url: string) {
    return { destroy: meshPreview(img, url, src => img.src = src) };
  }
</script>

<div class="source">
  <span class="muted">{labelOf(input.field)}{input.data?.role ? ` (${input.data.role})` : ""}</span>
  {#await source}
    Loading…
  {:then result}
    {@const item = result.item}
    {@const prompt = result.job?.meta?.effective_prompt || result.job?.params.prompt}
    {#if item}
      {#if item.media === "scene"}
        <button class="btn" onclick={() => inspect ? inspect(item) : lab.show(item, [item])}>
          {#if item.thumb}<img src={item.thumb} alt="" />{/if}
          {inspect ? "Inspect source" : "Open scene"} #{item.id}
        </button>
      {:else if item.media === "audio"}
        <audio src={item.url} controls preload="none"></audio>
      {:else if item.media === "video"}
        <!-- svelte-ignore a11y_media_has_caption (reference clips have no caption track) -->
        <video src={item.url} controls playsinline preload="none" poster={item.thumb ?? undefined} width="300" height="148"></video>
      {:else}
        <a href={item.url} target="_blank" rel="noopener" aria-label="Open input {item.media} {item.id}">
          {#if item.media === "mesh" && !item.thumb}
            <img alt="GLB #{item.id}" use:preview={item.url} />
          {:else if item.thumb || item.media === "image"}
            <img src={item.thumb || item.url} alt="{item.media} #{item.id}" />
          {:else}
            {item.media} #{item.id}
          {/if}
        </a>
      {/if}
      {#if inspect && item.media !== "scene"}
        <button class="btn small" onclick={() => inspect(item)}>Inspect source #{item.id}</button>
      {/if}
    {:else}Input unavailable{/if}
    {#if typeof prompt === "string" && prompt}
      <span class="muted">Source prompt</span><p>{prompt}</p>
    {/if}
  {:catch}
    Input unavailable
  {/await}
</div>

<style>
  .source { display: grid; grid-template-columns: minmax(0, 1fr); gap: 5px; font-size: 0.88rem; overflow-wrap: anywhere; }
  img, video { display: block; width: 100%; height: 148px; object-fit: contain; background: var(--field); border-radius: 6px; }
  audio { width: 100%; min-width: 0; }
  p { margin: 0; white-space: pre-wrap; }
</style>
