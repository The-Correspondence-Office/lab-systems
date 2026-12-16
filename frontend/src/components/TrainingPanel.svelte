<script lang="ts">
  import { onMount, onDestroy, untrack } from "svelte";
  import { TRAINING_MODELS, isTrainingKind } from "../lib/training-models";
  import { ApiError } from "../lib/api";
  import { lab } from "../lib/lab.svelte";
  import { CONFIG_NUMBERS, currentRequest, initialEditor, hasSubjectMask, supportsMasks, isDirty, missingCaption, trainingCaptions, proposedImages, reduceEditor, saveBody, uploadPlan, validateConfig, validateDataset, withoutCaption } from "../lib/training-state";
  import { proposeTraining, type ProposalProgress } from "../lib/training-proposals";
  import { datasetChecks } from "../lib/training-guide";
  import type { Job, TrainedLora, TrainingConfig, TrainingDataset, TrainingImageEdit, TrainingProposal } from "../lib/types";
  import TrainingDatasetList from "./TrainingDatasetList.svelte";
  import TrainingImages from "./TrainingImages.svelte";
  import TrainingPresets from "./TrainingPresets.svelte";
  import TrainingPreviewSettings from "./TrainingPreviewSettings.svelte";
  import TrainingRuns from "./TrainingRuns.svelte";
  import TrainingSavedLoras from "./TrainingSavedLoras.svelte";
  import TrainingSplit from "./TrainingSplit.svelte";

  let { active = true, onuse = () => {} }: { active?: boolean; onuse?: (lora: TrainedLora) => void } = $props();
  type View = "datasets" | "runs" | "saved";
  type Stage = "images" | "settings" | "review";
  const views: { id: View; label: string }[] = [{ id: "datasets", label: "Datasets" }, { id: "runs", label: "Runs" }, { id: "saved", label: "LoRAs" }];
  let view = $state<View>("datasets");
  let stage = $state<Stage>("images");
  const api = lab.api.training;
  let editor = $state(initialEditor());
  let datasets = $state<TrainingDataset[]>([]);
  let error = $state("");
  let uploadMessages = $state<string[]>([]);
  let loadingList = $state(false);
  let operation = $state<string | null>(null);
  let loadingID = $state("");
  let selected = $state<string[]>([]);
  let imageIndex = $state(0);
  let assisted = $state(false);
  let progress = $state<ProposalProgress | null>(null);
  let resuming = $state<number | null>(null);
  let submittedRun = $state<{ id: number; message: string } | null>(null);
  let openRunID = $state<number | null>(null);
  let lastRunID = $state<number | null>(null);
  let controller: AbortController | null = null;
  let listController: AbortController | null = null;
  let resumeController: AbortController | null = null;
  let navigation = 0;
  let destroyed = false;

  const draft = $derived(editor.draft);
  const dirty = $derived(isDirty(editor));
  const errors = $derived(draft ? validateDataset(draft) : []);
  const locked = $derived(!!operation && operation !== "propose");
  const pending = $derived(proposedImages(editor));
  const completed = $derived(lab.jobs.filter((j) => isTrainingKind(j.kind) && j.state === "done").map((j) => j.id).join(","));
  const trainingKindID = $derived(TRAINING_MODELS[draft?.config.base ?? "sft"].kind);
  const trainingKind = $derived(lab.kind(trainingKindID));
  const masked = $derived(draft?.images.filter(hasSubjectMask).length ?? 0);
  const empty = $derived(draft ? withoutCaption(draft.images) : 0);
  const detailed = $derived(draft ? trainingCaptions(draft).filter(c => c.detailed).length : 0);
  const checks = $derived(draft ? datasetChecks(draft) : []);
  const ready = $derived(!!draft && !operation && !dirty && !editor.proposal && !errors.length && draft.images.length > 0 && !!trainingKind?.available);
  const saveState = $derived(editor.proposal ? "Proposal waits for Apply or Discard" : dirty ? "Unsaved changes" : `Saved · revision ${draft?.revision}`);

  onMount(() => { refreshDatasets(); lab.loadTrainedLoras(); });
  onDestroy(() => { destroyed = true; cancel(); listController?.abort(); resumeController?.abort(); });
  $effect(() => { if (!active) openRunID = null; });
  $effect(() => { if (completed) untrack(() => lab.loadTrainedLoras()); });

  function fail(err: unknown) {
    if (err instanceof DOMException && err.name === "AbortError") return;
    error = err instanceof ApiError && err.status === 409
      ? `${err.message}. Draft kept. Reload to discard local edits and fetch the current revision.`
      : err instanceof Error ? err.message : String(err);
  }
  function remember(dataset: TrainingDataset) {
    // A known dataset keeps its place in the list; a new one goes to the top.
    datasets = datasets.some((d) => d.id === dataset.id) ? datasets.map((d) => d.id === dataset.id ? dataset : d) : [dataset, ...datasets];
  }
  async function refreshDatasets() {
    listController?.abort();
    const control = new AbortController();
    listController = control;
    loadingList = true;
    try {
      const result = await api.datasets(control.signal);
      if (!control.signal.aborted && !destroyed) datasets = result;
    } catch (err) { if (!destroyed && !control.signal.aborted) fail(err); }
    finally { if (listController === control) loadingList = false; }
  }
  function cancel() {
    controller?.abort();
    controller = null;
    navigation++;
    editor = reduceEditor(editor, { type: "cancel" });
    operation = null;
    progress = null;
    loadingID = "";
  }
  const discard = () => !(dirty || editor.proposal) || confirm("Discard this dataset's unsaved edits/proposal?");

  async function open(id: string, reload = false) {
    if (locked || (!reload && id === draft?.id) || !discard()) return;
    cancel();
    const control = new AbortController();
    controller = control;
    const request = navigation;
    operation = "load";
    loadingID = id;
    error = "";
    try {
      const dataset = await api.dataset(id, control.signal);
      if (request !== navigation || control.signal.aborted || destroyed) return;
      editor = reduceEditor(editor, { type: "open", dataset });
      remember(dataset);
      selected = [];
      imageIndex = 0;
      uploadMessages = [];
    } catch (err) { if (request === navigation && !destroyed) fail(err); }
    finally { if (controller === control) { controller = null; operation = null; loadingID = ""; } }
  }
  /** Makes a dataset and opens it; true if it exists now. */
  async function create(name: string): Promise<boolean> {
    if (operation || !name || !discard()) return false;
    cancel();
    const control = new AbortController();
    controller = control;
    const request = navigation;
    operation = "create";
    error = "";
    try {
      const dataset = await api.create(name, control.signal);
      if (request !== navigation || control.signal.aborted || destroyed) return false;
      editor = reduceEditor(editor, { type: "open", dataset });
      remember(dataset);
      selected = [];
      imageIndex = 0;
      stage = "images";
      uploadMessages = [];
      return true;
    } catch (err) { if (request === navigation && !destroyed) fail(err); return false; }
    finally { if (controller === control) { controller = null; operation = null; } }
  }
  function edit(patch: Partial<TrainingDataset>) {
    if (!draft || locked) return;
    const next = { ...draft, ...patch };
    cancel(); // editing also aborts a pending LLM request, not just its eventual UI update
    editor = reduceEditor(editor, { type: "edit", draft: next });
  }
  function editImage(id: string, patch: Partial<TrainingImageEdit>) {
    if (draft) edit({ images: draft.images.map((i) => i.id === id ? { ...i, ...patch } : i) });
  }
  function editProposal(patch: Partial<TrainingProposal>) {
    if (editor.proposal) editor = reduceEditor(editor, { type: "editProposal", proposal: { ...editor.proposal, ...patch } });
  }
  function editCandidate(id: string, patch: Partial<TrainingImageEdit>) {
    if (editor.proposal) editProposal({ images: editor.proposal.images.map((i) => i.id === id ? { ...i, ...patch } : i) });
  }

  async function run(phase: string, action: (dataset: TrainingDataset, signal: AbortSignal, token: number) => Promise<void>) {
    if (!draft || operation) return;
    cancel();
    const control = new AbortController();
    controller = control;
    editor = reduceEditor(editor, { type: "begin" });
    const token = editor.token;
    operation = phase;
    error = "";
    try { await action(draft, control.signal, token); }
    catch (err) { if (editor.token === token && !destroyed) fail(err); }
    finally {
      if (controller === control) {
        controller = null; operation = null; progress = null;
        if (currentRequest(editor, token)) editor = reduceEditor(editor, { type: "cancel" });
      }
    }
  }
  async function save() {
    if (!dirty || errors.length || editor.proposal) return;
    await run("save", async (dataset, signal, token) => {
      const saved = await api.save(dataset.id, saveBody(dataset), signal);
      if (!currentRequest(editor, token) || signal.aborted) return;
      editor = reduceEditor(editor, { type: "stored", token, dataset: saved });
      remember(saved);
    });
  }
  async function removeDataset() {
    if (dirty || !draft || !confirm(`Delete dataset “${draft.name}” and its owned images? Queued snapshots are unchanged.`)) return;
    await run("delete", async (dataset, signal, token) => {
      await api.remove(dataset.id, signal);
      if (!currentRequest(editor, token) || signal.aborted) return;
      editor = reduceEditor(editor, { type: "open", dataset: null });
      datasets = datasets.filter((d) => d.id !== dataset.id);
      selected = [];
    });
  }
  async function saveMask(id: string, png: Blob | null) {
    if (dirty || editor.proposal || operation) return false;
    let applied = false;
    await run("save mask", async (dataset, signal, token) => {
      const saved = await api.mask(dataset.id, id, dataset.revision, png, signal);
      if (!currentRequest(editor, token) || signal.aborted) return;
      editor = reduceEditor(editor, { type: "stored", token, dataset: saved });
      remember(saved);
      applied = true;
    });
    return applied;
  }
  async function removeImage(id: string) {
    if (dirty) return; // the editor asks for confirmation in place
    await run("remove image", async (dataset, signal, token) => {
      const saved = await api.removeImage(dataset.id, id, dataset.revision, signal);
      if (!currentRequest(editor, token) || signal.aborted) return;
      editor = reduceEditor(editor, { type: "stored", token, dataset: saved });
      remember(saved);
      selected = selected.filter((s) => s !== id);
    });
  }
  async function upload(files: File[]) {
    if (dirty || !files.length) return;
    const plan = uploadPlan(files);
    uploadMessages = plan.errors;
    await run("upload", async (dataset, signal, token) => {
      let saved = dataset;
      const captions = new Map<string, string>();
      try {
        for (const { image, caption } of plan.uploads) {
          signal.throwIfAborted();
          if (!currentRequest(editor, token)) return;
          if (saved.images.length >= 100 || image.size > 32 * 1024 ** 2 || saved.images.reduce((s, i) => s + i.size, 0) + image.size > 2 * 1024 ** 3) {
            uploadMessages = [...uploadMessages, `${image.name}: exceeds dataset/image size or count limits.`]; continue;
          }
          const text = caption ? await caption.text() : undefined;
          if (text !== undefined && Array.from(text).length > 2000) {
            uploadMessages = [...uploadMessages, `${caption!.name}: caption exceeds 2000 characters; file skipped.`]; continue;
          }
          const before = new Set(saved.images.map((i) => i.id));
          saved = await api.upload(dataset.id, image, image.name, signal); // deliberately sequential raw uploads
          const added = saved.images.find((i) => !before.has(i.id));
          if (added && text !== undefined) captions.set(added.id, text);
        }
      } finally {
        if (currentRequest(editor, token) && !signal.aborted && saved !== dataset) {
          editor = reduceEditor(editor, { type: "stored", token, dataset: saved,
            draft: { ...saved, images: saved.images.map((i) => captions.has(i.id) ? { ...i, caption: captions.get(i.id)! } : i) } });
          remember(saved);
        }
      }
    });
  }
  async function propose(local: boolean) {
    if (dirty || errors.length || !draft?.images.length || (local ? !lab.settings?.local_captions : !lab.settings?.model)) return;
    await run("propose", async (dataset, signal, token) => {
      const proposal = await proposeTraining(api, dataset, selected, signal,
        (p) => { if (currentRequest(editor, token)) progress = p; }, () => currentRequest(editor, token), local);
      editor = reduceEditor(editor, { type: "proposal", token, proposal });
      const first = dataset.images.findIndex((i) => proposedImages(editor).includes(i.id));
      if (first >= 0) imageIndex = first;
    });
  }
  async function queue() {
    if (dirty || editor.proposal || errors.length || !draft?.images.length || !trainingKind?.available) return;
    await run("queue", async (dataset, signal, token) => {
      const id = await api.train(dataset.id, dataset.revision, signal);
      if (!currentRequest(editor, token) || signal.aborted) return;
      announceRun(id, `Training job ${id} queued in the shared GPU queue`);
      await refreshJobs();
    });
  }
  function announceRun(id: number, message: string) {
    submittedRun = { id, message };
    lab.say(message);
  }
  function showView(next: View) {
    openRunID = null;
    view = next;
  }
  function showEmptyCaption() {
    if (!draft) return;
    imageIndex = Math.max(0, draft.images.findIndex(missingCaption));
    stage = "images";
  }
  async function refreshJobs() { await lab.try(async () => lab.setJobs(await lab.api.jobs())); }
  async function resume(id: number, steps?: number) {
    const question = steps === undefined ? `Resume training job ${id} in a new queued run using its original snapshot and settings?`
      : `Continue training job ${id} to ${steps} steps in a new queued run? It starts from the last checkpoint with the same snapshot and settings.`;
    if (resuming !== null || !confirm(question)) return;
    resuming = id;
    resumeController = new AbortController();
    try {
      const next = await api.resume(id, resumeController.signal, steps);
      if (!destroyed) {
        announceRun(next, `${steps === undefined ? "Resumed" : "Continued"} as training job ${next}`);
        await refreshJobs();
      }
    } catch (err) { if (!destroyed) fail(err); }
    finally { resuming = null; resumeController = null; }
  }
  /** A new run with the same snapshot and settings that starts at step 0. */
  async function restart(job: Job) {
    if (resuming !== null) return;
    resuming = job.id; // one request at a time: a second click must not queue a second run
    try {
      const id = await lab.retry(job);
      if (typeof id !== "number" || destroyed) return;
      announceRun(id, `Started from step 0 as training job ${id}`);
      await refreshJobs();
    } finally { resuming = null; }
  }
</script>

{#snippet configFields(config: TrainingConfig, change: (patch: Partial<TrainingConfig>) => void)}
  <div class="config">
    <label class="field"><span>Training name</span><input value={config.name} maxlength="80" oninput={(e) => change({ name: e.currentTarget.value })} /></label>
    <label class="field"><span>Base checkpoint</span><select value={config.base} onchange={(e) => change({ base: e.currentTarget.value as TrainingConfig["base"] })}>{#each Object.entries(TRAINING_MODELS) as [base, model]}<option value={base} disabled={masked > 0 && !supportsMasks(base)}>{model.label}</option>{/each}</select></label>
    <label class="field wide"><span>Trigger (optional)</span><input value={config.trigger} maxlength="80" oninput={(e) => change({ trigger: e.currentTarget.value })} /></label>
    <details class="wide"><summary>Advanced training parameters</summary><div class="config">
    {#each CONFIG_NUMBERS as f}
      <label class="field"><span>{f.label}</span><input type="number" min={f.min} max={f.max} step={f.step} value={config[f.key]} oninput={(e) => change({ [f.key]: e.currentTarget.valueAsNumber })} /></label>
    {/each}
    <label class="field"><span>Rank</span><select value={config.rank} onchange={(e) => change({ rank: Number(e.currentTarget.value) as TrainingConfig["rank"] })}>{#each [4, 8, 16, 32, 64] as n}<option value={n}>{n}</option>{/each}</select></label>
    <label class="field"><span>Alpha · 0 = same as rank</span><input type="number" min="0" max="128" step="1" value={config.alpha ?? 0} oninput={(e) => change({ alpha: e.currentTarget.value === "" ? 0 : e.currentTarget.valueAsNumber })} /></label>
    <label class="field"><span>Caption dropout · 0–0.3</span><input type="number" min="0" max="0.3" step="0.01" value={config.caption_dropout ?? 0} oninput={(e) => change({ caption_dropout: e.currentTarget.value === "" ? 0 : e.currentTarget.valueAsNumber })} /></label>
    <label class="field"><span>Resolution</span><select value={config.resolution} onchange={(e) => change({ resolution: Number(e.currentTarget.value) as TrainingConfig["resolution"] })}>{#each [512, 768, 1024] as n}<option value={n}>{n}</option>{/each}</select></label>
    </div></details>
  </div>
  <TrainingPreviewSettings {config} {change} />
{/snippet}

{#snippet nav()}
  <nav class="seg views" aria-label="Training workspace">
    {#each views as v (v.id)}
      <button aria-pressed={view === v.id} onclick={() => showView(v.id)}>{v.label}</button>
    {/each}
  </nav>
  {#if draft && view !== "datasets" && (dirty || editor.proposal)}
    <div class="draft-status" role="group" aria-label="Dataset draft status">
      <span class="ellipsis">{draft.name}</span>
      <span class="state"><span class="dot warn"></span>{saveState}</span>
      <button class="btn small" disabled={!!operation || !dirty || !!errors.length || !!editor.proposal} onclick={save}>Save dataset</button>
    </div>
  {/if}
{/snippet}

{#snippet notices()}
  {#if submittedRun}
    <div class="notice">
      <p class="grow" role="status">{submittedRun.message}</p>
      <button class="btn small" disabled={openRunID === submittedRun.id} onclick={() => { view = "runs"; openRunID = submittedRun!.id; }}>Open run</button>
    </div>
  {/if}
  {#if error}<p class="bad" role="alert">{error}</p>{/if}
{/snippet}

{#snippet step(id: Stage, title: string, status: string, dot: string)}
  <button aria-pressed={stage === id} onclick={() => (stage = id)}>
    <strong>{title}</strong>
    <span class="state"><span class="dot {dot}"></span>{status}</span>
  </button>
{/snippet}

{#snippet check(dot: string, text: string)}
  <span class="dot {dot}"></span><span class="grow">{text}</span>
{/snippet}

<section class="training" aria-label="Training">
  {#if view === "runs"}
    {#if active}<TrainingRuns {nav} top={notices} {onuse} onresume={resume} onrestart={restart} {resuming} latestRunID={submittedRun?.id} bind:openRunID bind:lastRunID />{/if}
  {:else}
    <TrainingSplit>
      {#snippet side()}
        {@render nav()}
        {#if view === "datasets"}
          <TrainingDatasetList {datasets} current={loadingID || draft?.id || ""} {locked} busy={!!operation} loading={loadingList}
            onopen={open} oncreate={create} onrefresh={refreshDatasets} />
        {/if}
      {/snippet}
      {@render notices()}
      {#if view === "saved"}
        <TrainingSavedLoras {onuse} />
      {:else if !draft}
        <p class="muted" role="status">{operation ? `${operation}…` : datasets.length ? "Choose a dataset in the list." : "Make a dataset to start. Training uses the shared GPU queue."}</p>
      {:else}
        <header class="head">
          <h2>{draft.name}</h2>
          <span class="state" role="group" aria-label="Dataset draft status"><span class="dot {dirty || editor.proposal ? 'warn' : 'good'}"></span>{saveState}</span>
          {#if operation && operation !== "propose"}<span class="muted" role="status">{operation}…</span>{/if}
          <span class="grow"></span>
          <button class="btn" disabled={!!operation || !dirty || !!errors.length || !!editor.proposal} onclick={save}>Save dataset</button>
          <button class="btn ghost" disabled={locked} title="Discard local edits and load the saved dataset" onclick={() => open(draft!.id, true)}>Reload</button>
          <button class="btn ghost danger" disabled={!!operation || dirty} onclick={removeDataset}>Delete dataset</button>
        </header>
        {#if errors.length}<ul class="bad errors">{#each errors as message}<li>{message}</li>{/each}</ul>{/if}

        {#if editor.proposal}
          {@const proposal = editor.proposal}
          {@const proposalErrors = validateDataset({ ...draft, config: proposal.config, images: draft.images.map((i) => ({ ...i, ...proposal.images.find((p) => p.id === i.id)! })) })}
          <section class="proposal" aria-label="Proposal">
            <p><strong>Proposal from {proposal.model}</strong> · not applied or saved.
              {#if proposal.captionsOnly}
                {pending.length ? "Review captions in Images. Settings stay the same." : "No caption changes."}
              {:else}
                {pending.length === 0 ? "The proposed settings wait in Settings." : `${pending.length === 1 ? "1 caption waits" : `${pending.length} captions wait`} in Images; the settings are in Settings.`}
              {/if}
            </p>
            {#if proposal.notes}<p>{proposal.notes}</p>{/if}
            {#if proposalErrors.length}<ul class="bad errors">{#each proposalErrors as message}<li>{message}</li>{/each}</ul>{/if}
            <div class="row">
              <button class="btn primary" disabled={!!proposalErrors.length} onclick={() => { editor = reduceEditor(editor, { type: "apply" }); }}>Apply all to draft</button>
              <button class="btn" onclick={cancel}>Discard proposal</button>
              <span class="muted small">Apply changes the draft only. Save and Queue are separate steps.</span>
            </div>
          </section>
        {/if}

        <nav class="steps" aria-label="Dataset steps">
          {@render step("images", "1 · Images", !draft.images.length ? "No images" : `${draft.images.length - empty} of ${draft.images.length} captioned`, !draft.images.length || empty ? "warn" : "good")}
          {@render step("settings", "2 · Settings", `${TRAINING_MODELS[draft.config.base].label} · ${draft.config.steps} steps`, validateConfig(draft.config).length ? "bad" : "good")}
          {@render step("review", "3 · Review and queue", ready ? "Ready" : "Not ready", ready ? "good" : "warn")}
        </nav>

        {#if stage === "images"}
          <TrainingImages {draft} proposal={editor.proposal} {pending} messages={uploadMessages} busy={!!operation} locked={locked || !!editor.proposal} {dirty}
            proposing={operation === "propose"} {progress} settings={lab.settings}
            canPropose={!operation && !dirty && !errors.length && !!draft.images.length && !editor.proposal}
            bind:index={imageIndex} bind:selected bind:assisted
            onmode={(caption_mode) => edit({ caption_mode })} onedit={editImage} onmask={saveMask} onremove={removeImage} onupload={upload} oncandidate={editCandidate}
            onresolve={(id, accept) => { editor = reduceEditor(editor, { type: "resolveImage", id, accept }); }}
            onpropose={propose} oncancel={cancel} />
        {:else if stage === "settings"}
          {#if editor.proposal && !editor.proposal.captionsOnly}
            {@const proposal = editor.proposal}
            <section class="proposal" aria-label="Proposed settings">
              <h2>Proposed settings · not applied</h2>
              <p class="muted small">Model: {proposal.model} · rules: {proposal.rules_sha256} · revision {proposal.revision}</p>
              {@render configFields(proposal.config, (patch) => editProposal({ config: { ...proposal.config, ...patch } }))}
            </section>
            <h2>Current settings</h2>
          {/if}
          <fieldset disabled={locked || !!editor.proposal}>
            <div class="config">
              <label class="field"><span>Dataset name</span><input value={draft.name} maxlength="80" oninput={(e) => edit({ name: e.currentTarget.value })} /></label>
              <label class="field wide"><span>Instructions (optional; sent only when you ask for caption suggestions)</span><textarea class="short" value={draft.instructions} maxlength="4000" oninput={(e) => edit({ instructions: e.currentTarget.value })}></textarea></label>
            </div>
            <TrainingPresets config={draft.config} images={draft.images.length} change={(config) => edit({ config })} />
            {@render configFields(draft.config, (patch) => edit({ config: { ...draft!.config, ...patch } }))}
          </fieldset>
        {:else}
          <section class="review" aria-label="Review">
            <ul>
              <li>{@render check(draft.images.length ? "good" : "bad", draft.images.length ? `${draft.images.length} ${draft.images.length === 1 ? "image" : "images"}` : "Upload at least one image.")}
                {#if !draft.images.length}<button class="btn small" onclick={() => (stage = "images")}>Go to Images</button>{/if}</li>
              {#if draft.images.length}
                <li>Subject masks: {masked} of {draft.images.length}. Other images use full-image loss.</li>
                <li>{draft.caption_mode === "mixed" ? "Mixed" : draft.caption_mode === "detailed" ? "Detailed" : "Short"} · {draft.images.length - empty - detailed} short · {detailed} detailed</li>
                <li>{@render check(empty ? "warn" : "good", empty ? `${empty} ${empty === 1 ? "image has" : "images have"} no caption. Training can start, but check them.` : "Each image has a caption.")}
                  {#if empty}<button class="btn small" onclick={showEmptyCaption}>Show them</button>{/if}</li>
              {/if}
              <li>{@render check(validateConfig(draft.config).length ? "bad" : "good", `${draft.config.name} · ${TRAINING_MODELS[draft.config.base].label} · ${draft.config.steps} training steps · save every ${draft.config.save_every}`)}
                <button class="btn small ghost" onclick={() => (stage = "settings")}>Change</button></li>
              <li>{@render check(draft.config.preview_prompts?.length ? "good" : "", draft.config.preview_prompts?.length
                ? `${draft.config.preview_prompts.length} evaluation ${draft.config.preview_prompts.length === 1 ? "prompt" : "prompts"}: the baseline and each saved checkpoint get previews.`
                : "Previews are off. Add evaluation prompts in Settings to compare checkpoints.")}</li>
              {#each checks as item}<li>{@render check(item.level === "warn" ? "warn" : "", item.text)}</li>{/each}
              {#if errors.length}<li>{@render check("bad", "Correct the errors above.")}</li>{/if}
              <li>{@render check(editor.proposal || dirty ? "warn" : "good", editor.proposal ? "Apply or discard the proposal first." : dirty ? "Unsaved changes. Save the dataset first." : `Saved as revision ${draft.revision}.`)}</li>
              {#if !trainingKind?.available}<li>{@render check("bad", `Training worker unavailable: ${trainingKind?.reason || `${trainingKindID} is not registered.`}`)}</li>{/if}
            </ul>
            <div class="row">
              <button class="btn primary" disabled={!!operation || dirty || !!editor.proposal || !!errors.length || !draft.images.length || !trainingKind?.available} onclick={queue}>Queue training</button>
              <span class="muted small">Trains the saved revision {draft.revision}. Later edits do not change a queued run.</span>
            </div>
          </section>
        {/if}
      {/if}
    </TrainingSplit>
  {/if}
</section>

<style>
  .training, fieldset, .proposal, .review { display: grid; gap: 12px; min-width: 0; }
  p { margin: 0; overflow-wrap: anywhere; }
  fieldset { border: 0; padding: 0; margin: 0; max-width: 760px; }
  .row, .head, .notice { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; min-width: 0; }
  .small { font-size: 0.82rem; }
  .views { display: flex; }
  .views button { flex: 1; padding: 6px 4px; }
  .draft-status { display: grid; gap: 6px; padding: 10px; border: 1px solid var(--line); border-radius: 8px; }
  .draft-status .btn { justify-self: start; }
  .state { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-size: 0.86rem; }
  .head h2 { font-size: 1.2rem; overflow-wrap: anywhere; }
  .btn.ghost.danger { border-color: transparent; }
  .notice { padding: 8px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); }
  .errors { margin: 0; padding-left: 18px; }
  .steps { display: flex; flex-wrap: wrap; gap: 8px; }
  .steps button { display: grid; gap: 2px; min-width: 180px; padding: 8px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); text-align: left; }
  .steps button[aria-pressed="true"] { border-color: var(--accent); background: var(--accent-soft); }
  .proposal { padding: 12px; border: 1px solid var(--accent); border-radius: 8px; background: var(--accent-soft); }
  .config { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 12px; max-width: 760px; }
  .wide { grid-column: 1 / -1; }
  .short { min-height: 54px; }
  .field, input, select, textarea { min-width: 0; }
  details summary { cursor: pointer; margin-bottom: 10px; }
  .review { max-width: 760px; padding: 16px; border: 1px solid var(--line); border-radius: var(--radius); background: var(--panel); }
  .review ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 10px; }
  .review li { display: flex; align-items: baseline; gap: 10px; overflow-wrap: anywhere; }
  @media (max-width: 600px) { .steps button { min-width: 0; flex: 1 1 100%; } }
</style>
