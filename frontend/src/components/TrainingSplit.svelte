<script lang="ts">
  // The Training layout: a list column that stays in view, and the selected dataset or run next to it.
  import type { Snippet } from "svelte";
  let { side, children }: { side: Snippet; children: Snippet } = $props();
</script>

<div class="split">
  <aside class="side">{@render side()}</aside>
  <div class="work">{@render children()}</div>
</div>

<style>
  .split { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 20px; align-items: start; }
  .side { position: sticky; top: calc(var(--top) + 16px); max-height: calc(100vh - var(--top) - 32px); overflow-y: auto; display: grid; gap: 10px; align-content: start; padding: 12px; border: 1px solid var(--line); border-radius: var(--radius); background: var(--panel); }
  .work { display: grid; gap: 16px; align-content: start; min-width: 0; }
  @media (max-width: 860px) {
    .split { grid-template-columns: minmax(0, 1fr); }
    .side { position: static; max-height: 45vh; }
  }
</style>
