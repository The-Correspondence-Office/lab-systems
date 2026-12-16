<script lang="ts">
  import { categories, families, taskIn } from "../lib/families";
  import { labelOf } from "../lib/form";
  import { modal } from "../lib/modal";
  import type { Kind } from "../lib/types";

  let { kinds, kindID, choose, userID }: {
    kinds: Kind[]; kindID: string; choose: (id: string) => void; userID?: number;
  } = $props();
  const groups = $derived(families(kinds));
  const family = $derived(groups.find(g => g.tasks.some(t => t.kind.id === kindID)));
  const current = $derived(family?.tasks.find(t => t.kind.id === kindID));
  let open = $state(false);
  let query = $state("");

  const key = $derived(userID == null ? null : `lab.tasks.${userID}`);
  function read(key: string | null) {
    const ids = (list: unknown): string[] => Array.isArray(list) ? list.filter(id => typeof id === "string") : [];
    try {
      const saved = key && JSON.parse(localStorage.getItem(key) ?? "null");
      return { favorites: ids(saved?.favorites), recent: ids(saved?.recent) };
    } catch { return { favorites: [], recent: [] }; }
  }
  let saved = $derived(read(key));
  function save(changes: Partial<typeof saved>) {
    saved = { ...saved, ...changes };
    try { if (key) localStorage.setItem(key, JSON.stringify(saved)); }
    catch { /* Keep the selection in memory when storage is full. */ }
  }
  function select(id: string) {
    save({ recent: [id, ...saved.recent.filter(other => other !== id)].slice(0, 5) });
    choose(id);
    open = false;
  }
  function describe(k: Kind) {
    const inputs = k.inputs.map(s => `${labelOf(s.field)} (${s.media.join(" or ")})`).join(" + ");
    return [k.params.description, `${inputs || "Text"} → ${k.output}`, !k.available && (k.reason || "Unavailable")].filter(Boolean).join(" · ");
  }
  const search = $derived(query.trim().toLowerCase());
  const results = $derived(groups.map(g => ({ ...g, tasks: g.tasks.filter(({ kind, label }) =>
    `${g.category} ${g.name} ${kind.title} ${label} ${kind.id} ${describe(kind)}`.toLowerCase().includes(search))
  })).filter(g => g.tasks.length));
</script>

<div class="field">
  <div class="row">
    <span>{#if family}{family.category} / <strong>{family.name}</strong>{:else}Model family{/if}</span>
    <button class="btn small" aria-haspopup="dialog" onclick={() => { query = ""; open = true; }}>Browse</button>
  </div>
  {#if family && family.tasks.length > 1}
    <div class="chips" role="group" aria-label={family.name === "VibeVoice" ? "Size" : "Task"}>
      {#each family.tasks as { kind, label } (kind.id)}
        <button class="chip" class:on={kind.id === kindID} class:off={!kind.available} aria-pressed={kind.id === kindID}
          title={describe(kind)} onclick={() => select(kind.id)}>{label}</button>
      {/each}
    </div>
  {:else if current && current.label !== family?.name}
    <small class="muted">{current.label}</small>
  {/if}
</div>

{#snippet shortcuts(title: string, ids: string[])}
  {@const tasks = ids.flatMap(id => kinds.filter(k => k.id === id))}
  {#if tasks.length}
    <div class="chips" role="group" aria-label={title}>
      <small>{title}</small>
      {#each tasks as k}<button class="chip" onclick={() => select(k.id)}>{k.title}</button>{/each}
    </div>
  {/if}
{/snippet}

{#if open}
  <dialog class="panel" use:modal aria-label="Model catalogue" onclose={() => open = false}>
    <div class="row field">
      <input type="search" aria-label="Search models" placeholder="Search models, tasks or media" bind:value={query} />
      <button class="btn small" onclick={() => open = false}>Close</button>
    </div>
    {#if !search}
      {@render shortcuts("Favorites", saved.favorites)}
      {@render shortcuts("Recent", saved.recent)}
    {/if}
    {#if !results.length}<p>No matching tasks.</p>{/if}
    {#each categories as category}
      {@const models = results.filter(g => g.category === category)}
      {#if models.length}
        <fieldset>
          <legend>{category}</legend>
          {#each models as group (group.id)}
            <button class="family" onclick={() => select(taskIn(group, current?.label).id)}>{group.name}</button>
            {#each group.tasks as { kind, label } (kind.id)}
              {@const favorite = saved.favorites.includes(kind.id)}
              <div class="row">
                <button class="task" class:on={kind.id === kindID} aria-pressed={kind.id === kindID} onclick={() => select(kind.id)}>
                  {label}<small class:bad={!kind.available}>{describe(kind)}</small>
                </button>
                <button class="icon" aria-label="Favorite {kind.title}" aria-pressed={favorite}
                  onclick={() => save({ favorites: favorite ? saved.favorites.filter(id => id !== kind.id) : [...saved.favorites, kind.id] })}>{favorite ? "★" : "☆"}</button>
              </div>
            {/each}
          {/each}
        </fieldset>
      {/if}
    {/each}
  </dialog>
{/if}

<style>
  .row { display: flex; flex-direction: row; align-items: center; justify-content: space-between; gap: 8px; }
  .off { opacity: .7; text-decoration: line-through; }
  dialog { width: min(94vw, 680px); max-height: 82dvh; color: inherit; overflow-wrap: anywhere; }
  dialog::backdrop { background: #000a; }
  dialog .chips { margin-top: 12px; align-items: center; }
  fieldset { min-width: 0; margin: 18px 0 0; padding: 0; border: none; border-top: 1px solid var(--line); }
  legend { color: var(--accent); padding-right: 8px; }
  .family, .task { background: none; border: none; color: inherit; text-align: left; padding: 8px; border-radius: 8px; }
  .family { font-weight: bold; margin-top: 6px; }
  .task { flex: 1; padding-left: 20px; }
  .task small { display: block; opacity: .8; }
  .task:hover, .family:hover, .task.on { background: var(--accent-soft); }
  .icon[aria-pressed=true] { color: var(--accent); }
</style>
