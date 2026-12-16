<script lang="ts">
  import type { Api } from "../lib/api";
  import type { Item } from "../lib/types";

  let { api, id, number, selected, select, target }: {
    api: Api; id: number; number: number; selected: boolean; select: () => void; target: number;
  } = $props();
  let audio = $state<Item>();
  let status = $state("Loading…");
  let seconds = $state<number>();
  let actual = $derived(seconds == null ? null : Math.round(seconds * 1000));

  $effect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const job = await api.job(id, controller.signal);
        if (controller.signal.aborted) return;
        status = job.error || job.state;
        if (job.state === "done") {
          audio = job.outputs.find(item => item.media === "audio");
          seconds = audio?.duration;
          if (!audio) status = "No audio";
        } else if (job.state !== "failed" && job.state !== "cancelled") {
          timer = setTimeout(poll, 1500);
        }
      } catch (e) { if (!controller.signal.aborted) status = String(e); }
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  });
</script>

<div class:selected>
  <button class="btn small" aria-pressed={selected} disabled={!audio} onclick={select}>
    {selected ? "Selected" : "Select"} take {number}</button>
  {#if audio}
    <a href={audio.url} download>Download</a>
    <audio controls preload="metadata" src={audio.url} aria-label="Take {number}"
      onloadedmetadata={e => seconds = e.currentTarget.duration}></audio>
    Actual {actual == null ? "—" : `${actual} ms`} · Target {target ? `${target} ms` : "auto"}
  {:else}{status}{/if}
</div>

<style>
  div { flex: 0 0 270px; padding: 8px; border: 1px solid var(--line); border-radius: 8px; font-size: .85rem; }
  .selected { border-color: var(--accent); background: var(--accent-soft); }
  a { color: inherit; float: right; }
  audio { display: block; width: 100%; height: 36px; margin: 6px 0; }
</style>
