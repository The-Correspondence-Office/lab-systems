<script lang="ts">
  import { lab } from "../lib/lab.svelte";
</script>

<div class="toasts" aria-live="polite">
  {#each lab.toasts as toast (toast.id)}
    <div class="toast" class:bad={toast.bad}>{toast.text}</div>
  {/each}
</div>

<style>
  .toasts { position: fixed; right: 16px; bottom: 16px; display: grid; gap: 8px; z-index: 50; }
  .toast { max-width: 420px; padding: 10px 14px; border: 1px solid var(--line); border-radius: 10px; background: #1b1d28; box-shadow: 0 8px 24px rgb(0 0 0 / 0.4); }
  .toast.bad { border-color: rgba(255, 125, 142, 0.4); color: var(--bad); }
</style>
