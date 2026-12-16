<script lang="ts">
  // Personal API keys for scripts and bots. A new key shows once; the list shows only its start.
  import { onMount } from "svelte";
  import { lab } from "../lib/lab.svelte";
  import type { ApiKey } from "../lib/types";

  let keys = $state<ApiKey[]>([]);
  let name = $state("");
  let created = $state<string | null>(null);
  let revoking = $state<number | null>(null);

  const load = async () => (keys = (await lab.try(() => lab.api.keys())) ?? keys);
  onMount(load);
  const date = (ms?: number) => (ms ? new Date(ms).toLocaleString() : "never");

  async function create(e: SubmitEvent) {
    e.preventDefault();
    const key = await lab.try(() => lab.api.createKey(name.trim()));
    if (!key) return;
    created = key.key;
    name = "";
    await load();
  }
  async function revoke(id: number) {
    if (revoking !== id) { revoking = id; return; }
    revoking = null;
    if ((await lab.try(() => lab.api.deleteKey(id))) !== undefined) await load();
  }
</script>

<p class="muted">Scripts send a key as <code>Authorization: Bearer lab_…</code>. A key acts as you: it sees and queues your jobs.</p>
{#if created}
  <div class="created" role="status">
    <strong>Copy the key now. It is not shown again.</strong>
    <input readonly value={created} onfocus={(e) => e.currentTarget.select()} aria-label="New API key" />
    <button class="btn small" onclick={() => (created = null)}>Done</button>
  </div>
{/if}
<form class="row" onsubmit={create}>
  <input bind:value={name} maxlength="80" placeholder="What uses it, for example: discord bot" aria-label="Key name" required />
  <button class="btn" disabled={!name.trim()}>Make key</button>
</form>
{#if keys.length}
  <ul>
    {#each keys as key (key.id)}
      <li class="row">
        <span class="grow"><strong>{key.name}</strong> <code>{key.prefix}…</code><br />
          <span class="muted small">Made {date(key.created)} · last used {date(key.last_used)}</span></span>
        <button class="btn small" class:danger={revoking === key.id} onclick={() => revoke(key.id)}>
          {revoking === key.id ? "Revoke now" : "Revoke"}</button>
      </li>
    {/each}
  </ul>
{:else}
  <p class="muted">No keys yet.</p>
{/if}

<style>
  .row { display: flex; gap: 8px; align-items: center; }
  .row input { flex: 1; min-width: 0; }
  .grow { flex: 1; min-width: 0; }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
  .created { display: grid; gap: 6px; padding: 10px; border: 1px solid var(--accent); border-radius: 8px; }
  .small { font-size: 0.8rem; }
  p { margin: 0; font-size: 0.85rem; }
</style>
