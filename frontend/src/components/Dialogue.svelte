<script lang="ts">
  import { onMount } from "svelte";
  import type { Api } from "../lib/api";
  import type { Character, Scene } from "../lib/studio";
  import DialogueTake from "./DialogueTake.svelte";

  let { api, active = true }: { api: Api; active?: boolean } = $props();
  const blank = (): Scene => ({ id: 0, revision: 0, name: "", context: "", lines: [] });
  let scenes = $state<Scene[]>([]);
  let cast = $state<Character[]>([]);
  let scene = $state(blank());
  let counts = $state<number[]>([]);
  let busy = $state(false);
  let error = $state("");
  let saved = $derived(scenes.find(s => s.id === scene.id));
  let dirty = $derived(JSON.stringify(scene) !== JSON.stringify(saved ?? blank()));
  let invalid = $derived(!scene.name.trim() || scene.lines.some(l => !l.character || !l.prompt.trim() ||
    !Number.isInteger(l.gap_ms) || !Number.isInteger(l.target_ms) || l.target_ms < 0 || l.target_ms > 120000 || Math.abs(l.gap_ms) > 600000));

  async function run(action: () => Promise<void>) {
    busy = true;
    error = "";
    try { await action(); }
    catch (e) { error = String(e); }
    finally { busy = false; }
  }
  function open(s = blank()) {
    scene = $state.snapshot(s);
    counts = scene.lines.map(() => 1);
    error = "";
  }
  let wasActive = true;
  $effect(() => {
    let stale = false;
    if (active && !wasActive) void api.studio.characters().then(rows => { if (!stale) cast = rows; }, e => { if (!stale) error = String(e); });
    wasActive = active;
    return () => { stale = true; };
  });
  const reload = () => run(async () => {
    [cast, scenes] = await Promise.all([api.studio.characters(), api.studio.scenes()]);
    open(scenes.find(s => s.id === scene.id) ?? scenes[0]);
  });
  onMount(reload);

  function accept(s: Scene) {
    scenes = [s, ...scenes.filter(other => other.id !== s.id)];
    scene = $state.snapshot(s);
  }
  function save(action?: "takes" | "suggest", i = 0) {
    if (action === "suggest" && !confirm("Save and send private scene text, context and character details to a remote AI for this direction suggestion?")) return;
    return run(async () => {
      const result = await api.studio.saveScene($state.snapshot(scene));
      accept(result);
      if (action === "takes") accept(await api.studio.takes(result, i, counts[i]));
      if (action === "suggest") { scene.lines[i].instruction = await api.studio.suggest(result, i); scene.lines[i].selected = 0; }
    });
  }
  function remove() {
    const current = saved;
    if (!current || !confirm(`Delete "${current.name}" and discard edits?`)) return;
    return run(async () => {
      await api.studio.deleteScene($state.snapshot(current));
      scenes = scenes.filter(s => s.id !== current.id);
      open(scenes[0]);
    });
  }
  function add() {
    scene.lines.push({ character: cast[0].id, prompt: "", instruction: "", target_ms: 0, gap_ms: 0, jobs: [], selected: 0 });
    counts.push(1);
  }
</script>

<fieldset disabled={busy} aria-label="Dialogue">
  <div class="row">
    <label class="field grow"><span>Private scenes</span>
      <select aria-label="Private scenes" value={scene.id} onchange={e => {
        if (dirty && !confirm("Discard unsaved changes?")) e.currentTarget.value = String(scene.id);
        else open(scenes.find(s => s.id === Number(e.currentTarget.value)));
      }}>
        <option value={0}>New scene</option>
        {#each scenes as s}<option value={s.id}>{s.name}</option>{/each}
      </select>
    </label>
    <button class="btn" onclick={() => { if (!dirty || confirm("Discard unsaved changes?")) open(); }}>New scene</button>
    <button class="btn danger" disabled={!saved} onclick={remove}>Delete</button>
    <button class="btn primary" disabled={invalid || !dirty} onclick={() => save()}>Save</button>
    {#if dirty}<span class="muted">Unsaved</span>
    {:else if saved && scene.lines.length && scene.lines.every(l => l.selected)}
      <a class="btn" href="/api/dialogue/{scene.id}/mix.wav" download>Mix WAV</a>
      <a class="btn" href="/api/dialogue/{scene.id}/subtitles.srt" download>Subtitles SRT</a>
    {/if}
  </div>
  {#if error}<div class="bad" role="alert">{error} <button class="btn" onclick={() => { if (!dirty || confirm("Discard edits and reload scenes?")) reload(); }}>Reload scenes</button></div>{/if}
  <label class="field"><span>Scene name</span><input aria-label="Scene name" bind:value={scene.name} /></label>
  <label class="field"><span>Scene context</span><textarea aria-label="Scene context" bind:value={scene.context}></textarea></label>
  <span class="muted">Negative gaps overlap lines. Target is for comparison, not a hard limit. Generate and Suggest save the scene first.</span>
  {#each scene.lines as line, i}
    {@const cloneMode = cast.find(c => c.id === line.character)?.mode === "clone"}
    <section class="panel">
      <div class="row">
        <strong>#{i + 1}</strong>
        <label class="field grow"><span>Character</span><select onchange={() => line.selected = 0} bind:value={line.character}>
          {#each cast as c}<option value={c.id}>{c.name}</option>{/each}
        </select></label>
        <label class="field"><span>Gap before (ms)</span><input aria-label="Gap before line {i + 1}" type="number" bind:value={line.gap_ms} /></label>
        <label class="field"><span>Target (ms)</span><input aria-label="Target {i + 1}" type="number" min="0" bind:value={line.target_ms} /></label>
        <button class="btn small" onclick={() => { scene.lines.splice(i, 1); counts.splice(i, 1); }}>Remove line</button>
      </div>
      <label class="field"><span>Line</span><textarea aria-label="Line {i + 1}" oninput={() => line.selected = 0} bind:value={line.prompt}></textarea></label>
      <div class="row">
        <label class="field grow"><span>{cloneMode ? "Clone uses reference delivery" : "Direction"}</span><input disabled={cloneMode} aria-label="Direction {i + 1}" oninput={() => line.selected = 0} bind:value={line.instruction} /></label>
        <button class="btn" disabled={invalid || cloneMode} onclick={() => save("suggest", i)}>Suggest direction</button>
        <label class="field"><span>Takes</span><select aria-label="Takes {i + 1}" bind:value={counts[i]}>
          {#each [1,2,3,4] as count}<option value={count}>{count}</option>{/each}
        </select></label>
        <button class="btn primary" disabled={invalid || line.jobs.length + counts[i] > 64} onclick={() => save("takes", i)}>Generate</button>
      </div>
      {#if line.jobs?.length}
        <div class="takes">
          {#each line.jobs as id, j (id)}
            <DialogueTake {api} {id} number={j + 1} selected={line.selected === id} target={line.target_ms} select={() => line.selected = id} />
          {/each}
        </div>
      {/if}
    </section>
  {/each}
  {#if !cast.length && !busy}<span class="muted">Create a character to add lines.</span>{/if}
  <button class="btn" disabled={!cast.length || scene.lines.length >= 128} onclick={add}>Add line</button>
</fieldset>

<style>
  fieldset, section { display: grid; gap: 10px; min-width: 0; }
  fieldset { border: none; padding: 0; margin: 0; }
  .row, .takes { display: flex; gap: 8px; }
  .row { align-items: end; flex-wrap: wrap; }
  .grow { flex-basis: 150px; }
  .takes { overflow-x: auto; }
  .field textarea { min-height: 54px; }
  input[type=number] { width: 8rem; }
</style>
