<script lang="ts">
  // A list of {id, strength} choices, for example LoRAs: labels, notes and suggested strengths come from the schema.
  import { choicesOf } from "../lib/form";
  import type { JsonSchema } from "../lib/types";

  let { label, schema, value = $bindable(), unavailable = {} }: { label: string; schema: JsonSchema; value: { id: string; strength: number }[]; unavailable?: Record<string, string> } = $props();
  const choices = $derived(choicesOf(schema));
  const free = $derived(choices.filter((c) => !value.some((v) => v.id === c.id)));
  const full = $derived(schema.maxItems !== undefined && value.length >= schema.maxItems);
  const strength = $derived(schema.items?.properties?.strength ?? {});
  const title = (id: string) => choices.find((c) => c.id === id);
</script>

<div class="field">
  <span>{label}</span>
  {#each value as entry, i (entry.id)}
    <div class="row" title={unavailable[entry.id] ?? title(entry.id)?.description ?? ""}>
      <span class="name" class:bad={!!unavailable[entry.id]}>{title(entry.id)?.title ?? entry.id}{unavailable[entry.id] ? " · incompatible" : ""}</span>
      <input type="number" aria-label="{title(entry.id)?.title} strength" min={strength.minimum} max={strength.maximum} step="0.05"
        value={entry.strength} onchange={(e) => {
          // An empty field keeps the old value (0 would silently turn the choice off); limits are kept.
          const raw = e.currentTarget.value;
          const parsed = Number(raw);
          const n = raw === "" || !Number.isFinite(parsed) ? entry.strength : Math.min(strength.maximum ?? Infinity, Math.max(strength.minimum ?? -Infinity, parsed));
          value[i] = { ...entry, strength: n };
          e.currentTarget.value = String(n);
        }} />
      <button class="icon" title="Remove" onclick={() => (value = value.filter((v) => v.id !== entry.id))}>✕</button>
    </div>
  {/each}
  {#if free.length && !full}
    <select aria-label="Add {label}" value="" onchange={(e) => {
      const c = choices.find((x) => x.id === e.currentTarget.value);
      if (c && !unavailable[c.id]) value = [...value, { id: c.id, strength: c.strength }];
      e.currentTarget.value = "";
    }}>
      <option value="">Add…</option>
      {#each free as c}<option value={c.id} disabled={!!unavailable[c.id]} title={unavailable[c.id] ?? c.description ?? ""}>{c.title}{unavailable[c.id] ? " · incompatible" : ""}</option>{/each}
    </select>
  {/if}
</div>

<style>
  .field { grid-template-columns: minmax(0, 1fr); }
  select { min-width: 0; }
  .row { display: flex; align-items: center; gap: 8px; }
  .name { flex: 1; min-width: 0; overflow-wrap: anywhere; }
  .row input { width: 80px; padding: 5px 8px; border: 1px solid var(--line); border-radius: 8px; background: var(--field); }
</style>
