<script lang="ts">
  import { onMount, untrack } from "svelte";
  import Login from "./components/Login.svelte";
  import { lab, type Screen } from "./lib/lab.svelte";
  import Workspace from "./components/Workspace.svelte";
  import QueuePill from "./components/QueuePill.svelte";
  import Lightbox from "./components/Lightbox.svelte";
  import Settings from "./components/Settings.svelte";
  import Toasts from "./components/Toasts.svelte";
  import type { TrainedLora } from "./lib/types";
  import TrainingPanel from "./components/TrainingPanel.svelte";

  import Characters from "./components/Characters.svelte";
  import Dialogue from "./components/Dialogue.svelte";
  import type { Character } from "./lib/studio";
  import { managedFor } from "./lib/trained-loras";

  let charactersVisited = $state(false);
  let dialogueVisited = $state(false);
  $effect(() => {
    if (lab.screen === "characters") charactersVisited = true;
    if (lab.screen === "dialogue") dialogueVisited = true;
  });

  async function useCharacter(c: Character, target = c.images.length ? "qwen.edit" : "qwen.t2i") {
    if (target === "voice") {
      const params = c.mode === "clone" ? { reference_text: c.reference_text } :
        { instruction: c.instruction, ...(c.mode === "custom" ? { speaker: c.speaker } : {}) };
      lab.compose({ kind: `qwen3tts.${c.mode}`, params: { ...params, language: c.language },
        inputs: c.mode === "clone" ? { reference: [{ item: c.reference }] } : {} });
      return;
    }
    const kind = lab.kind(target);
    const slot = kind?.inputs?.find(s => s.field === "images");
    const images = c.images.slice(0, slot?.max ?? 0).map(({ item }, i) => target === "qwen.edit"
      ? { item, role: i ? "reference" : "edit_target" } : { item });
    if (c.loras.length) await lab.loadTrainedLoras();
    const trained_loras = lab.trainedLoras.filter(l => c.loras.includes(l.id) && managedFor(l,target)).map(({id}) => ({id,strength:1}));
    lab.compose({ kind: target, params: { prompt: c.description,
      ...(trained_loras.length && kind?.params.properties?.trained_loras ? { trained_loras } : {}) },
      inputs: images.length ? { images } : {} });
  }

  const screens: { id: Screen; label: string }[] = [
    { id: "create", label: "Create" }, { id: "library", label: "Library" }, { id: "training", label: "Training" },
    { id: "characters", label: "Characters" }, { id: "dialogue", label: "Dialogue" },
  ];
  // Training loads its data on the first visit; after that it stays mounted and keeps its draft.
  let trainingVisited = $state(false);
  $effect(() => { if (lab.screen === "training") trainingVisited = true; });

  function useLora(lora: TrainedLora) {
    lab.rememberTrainedLora(lora);
    lab.loraHandoff = lora;
    lab.screen = "create";
  }

  let settingsOpen = $state(false);
  onMount(() => { lab.boot(); });
  // The app loads data only for a logged-in user; a 401 shows the login again.
  const loggedIn = $derived(!!lab.user);
  $effect(() => { if (loggedIn) return untrack(() => lab.start()); });
</script>

{#if lab.user === null}
  <Login />
{:else if lab.user}
<header>
  <h1>Lab</h1>
  <nav aria-label="Workspace">
    {#each screens as s (s.id)}
      <button aria-current={lab.screen === s.id ? "page" : undefined} onclick={() => (lab.screen = s.id)}>{s.label}</button>
    {/each}
  </nav>
  <select aria-label="Workspace" bind:value={lab.screen}>
    {#each screens as s}<option value={s.id}>{s.label}</option>{/each}
  </select>
  <span class="grow"></span>
  <QueuePill />
  <a class="btn ghost extra" href="/api/docs" target="_blank" rel="noopener" title="The HTTP API, for scripts and agents (OpenAPI: /api/openapi.json)">API</a>
  <button class="btn ghost" onclick={() => (settingsOpen = true)}>Settings</button>
</header>

<main>
  <Workspace />
  <div class="screen training" hidden={lab.screen !== "training"}>
    {#if trainingVisited}<TrainingPanel active={lab.screen === "training"} onuse={useLora} />{/if}
  </div>
  <div class="screen library" hidden={lab.screen !== "characters"}>
    {#if charactersVisited}<Characters api={lab.api} {useCharacter} />{/if}
  </div>
  <div class="screen library" hidden={lab.screen !== "dialogue"}>
    {#if dialogueVisited}<Dialogue api={lab.api} active={lab.screen === "dialogue"} />{/if}
  </div>
</main>

{#if lab.open}<Lightbox />{/if}
{#if settingsOpen}<Settings onclose={() => (settingsOpen = false)} />{/if}
{/if}
<Toasts />

<style>
  header { position: sticky; top: 0; z-index: 20; display: flex; align-items: center; gap: 6px; height: var(--top); padding: 0 18px; border-bottom: 1px solid var(--line); background: var(--bg); }
  h1 { margin: 0 12px 0 0; font-size: 1.1rem; letter-spacing: 0.02em; }
  nav { overflow-x: auto; display: flex; gap: 2px; }
  nav button { padding: 8px 12px; border: 0; border-radius: 8px; background: none; color: var(--muted); }
  nav button:hover { color: var(--text); }
  nav button[aria-current="page"] { background: var(--raised); color: var(--text); }
  .screen { min-width: 0; }
  .screen[hidden] { display: none; }
  .library, .training { padding: 16px 20px; }

  header select { display: none; }
  @media (max-width: 760px) {
    nav { display: none; }
    header select { display: block; background: var(--raised); border: 1px solid var(--line); padding: 8px; max-width: 34vw; border-radius: 8px; }
    header { padding: 0 10px; gap: 2px; }
    h1, .extra { display: none; }
    nav button { padding: 8px; }
  }
</style>
