<script lang="ts">
  // One dataset or run in the Training list column.
  let { title, detail, dot = "", current = false, disabled = false, onclick }: {
    title: string; detail: string; dot?: "" | "good" | "warn" | "bad" | "live";
    current?: boolean; disabled?: boolean; onclick: () => void;
  } = $props();
</script>

<button class="item" aria-current={current ? "true" : undefined} {disabled} {onclick}>
  <span class="row"><span class="dot {dot}"></span><strong class="ellipsis">{title}</strong></span>
  <span class="detail muted num">{detail}</span>
</button>

<style>
  .item { display: grid; gap: 2px; width: 100%; padding: 9px 10px; border: 0; border-radius: 8px; background: none; text-align: left; }
  .item:hover:not(:disabled) { background: var(--raised); }
  .item[aria-current] { background: var(--accent-soft); }
  .row { display: flex; align-items: center; gap: 7px; min-width: 0; }
  .detail { font-size: 0.82rem; overflow: hidden; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; line-clamp: 2; overflow-wrap: anywhere; }
</style>
