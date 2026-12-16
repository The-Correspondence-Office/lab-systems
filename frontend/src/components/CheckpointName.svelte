<script lang="ts">
  import { onDestroy } from "svelte";
  import type { TrainingApi } from "../lib/training";
  import type { TrainedLora } from "../lib/types";
  import { nicknameError } from "../lib/training-overview";
  let { api, job, step, lora = null, onsaved, onuse }: {
    api: TrainingApi; job: number; step: number; lora?: TrainedLora | null;
    onsaved: (lora: TrainedLora) => void; onuse: (lora: TrainedLora) => void;
  } = $props();
  let draft = $state<string | null>(null);
  let busy = $state(false);
  let error = $state("");
  let controller: AbortController | null = null;
  const savedName = $derived(lora?.nickname ?? "");
  const nickname = $derived(draft ?? savedName);
  const dirty = $derived(nickname !== savedName);
  const canSave = $derived(!busy && !nicknameError(nickname) && nickname.trim() !== savedName);
  function use() {
    if (lora && !busy && !dirty) onuse(lora);
  }
  onDestroy(() => controller?.abort());
  async function save() {
    if (!canSave) return;
    const control = new AbortController();
    controller = control;
    busy = true; error = "";
    try {
      const saved = await api.nameCheckpoint(job, step, nickname.trim(), control.signal);
      if (!control.signal.aborted) { onsaved(saved); draft = null; }
    } catch (err) { if (!control.signal.aborted) error = err instanceof Error ? err.message : String(err); }
    finally { if (!control.signal.aborted) busy = false; }
  }
</script>
<div class="checkpoint-name">
  <label class="field"><span>Nickname · step {step}</span><input aria-label={`Nickname for step ${step}`} value={nickname} oninput={(event) => { draft = event.currentTarget.value === savedName ? null : event.currentTarget.value; }} placeholder="Give this checkpoint a name" disabled={busy} /></label>
  <button class="btn small" disabled={!canSave} onclick={save}>{busy ? "Saving…" : "Save checkpoint"}</button>
  {#if nickname && nicknameError(nickname)}<p class="bad">{nicknameError(nickname)}</p>{/if}
  {#if error}<p class="bad" role="alert">{error}</p>{/if}
  {#if lora}
    {#if dirty && !busy}<p class="muted">Save the nickname before using this checkpoint in Create.</p>{/if}
    <button class="btn small" disabled={busy || dirty} onclick={use}>Use in Create</button>
  {/if}
</div>
<style>
  .checkpoint-name { display: grid; gap: 8px; min-width: 0; }
  input { min-width: 0; }
  p { margin: 0; overflow-wrap: anywhere; }
</style>
