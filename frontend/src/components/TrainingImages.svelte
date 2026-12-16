<script lang="ts">
  // The Images step of a dataset: a grid with the caption state of each image, and one editor for the selected image.
  import type { ProposalProgress } from "../lib/training-proposals";
  import TrainingMask from "./TrainingMask.svelte";
  import { missingCaption, trainingCaptions, hasSubjectMask, supportsMasks } from "../lib/training-state";
  import type { CaptionMode, EnhancerSettings, TrainingDataset, TrainingImageEdit, TrainingProposal } from "../lib/types";

  let {
    draft, proposal, pending, messages, busy, locked, dirty, proposing, canPropose, progress, settings,
    index = $bindable(0), selected = $bindable([]), assisted = $bindable(false),
    onmode, onedit, onmask, onremove, onupload, oncandidate, onresolve, onpropose, oncancel,
  }: {
    draft: TrainingDataset; proposal: TrainingProposal | null;
    /** IDs of the images with a proposed caption or tags that wait for a decision. */
    pending: string[];
    messages: string[];
    /** An operation is in progress. */
    busy: boolean;
    /** The draft cannot be edited now (an operation, or a proposal that waits for a decision). */
    locked: boolean;
    dirty: boolean; proposing: boolean; canPropose: boolean;
    progress: ProposalProgress | null; settings: EnhancerSettings | null;
    index?: number; selected?: string[]; assisted?: boolean;
    onmode: (mode: CaptionMode) => void;
    onedit: (id: string, patch: Partial<TrainingImageEdit>) => void;
    onmask: (id: string, png: Blob | null) => Promise<boolean>;
    onremove: (id: string) => void;
    onupload: (files: File[]) => void;
    oncandidate: (id: string, patch: Partial<TrainingImageEdit>) => void;
    onresolve: (id: string, accept: boolean) => void;
    onpropose: (local: boolean) => void; oncancel: () => void;
  } = $props();

  let removing = $state("");
  let editor = $state<HTMLElement>();
  // A button that goes away or turns off must not take the keyboard focus with it.
  const keepFocus = () => editor?.focus();
  $effect(() => { image?.id; removing = ""; }); // the question belongs to the image that showed it
  function show(next: number) {
    index = next;
    if (next <= 0 || next >= draft.images.length - 1) keepFocus();
  }
  const at = $derived(Math.min(index, draft.images.length - 1));
  const image = $derived(draft.images[at]);
  const candidate = $derived(image && pending.includes(image.id) ? proposal?.images.find((i) => i.id === image.id) : undefined);
  const fixed = $derived(busy || dirty || locked); // images can be added or removed only in a saved, idle dataset
  const tags = (value: string) => (value === "" ? [] : value.split("\n"));
  const captions = $derived(trainingCaptions(draft));
  const without = $derived(draft.images.filter(missingCaption).map((i) => i.id));

  function resolve(id: string, accept: boolean) {
    onresolve(id, accept);
    const next = draft.images.findIndex((i) => i.id !== id && pending.includes(i.id));
    if (next >= 0) index = next;
    keepFocus();
  }
  function drop(event: DragEvent) {
    event.preventDefault();
    if (!fixed && event.dataTransfer) onupload(Array.from(event.dataTransfer.files));
  }
</script>

<div class="images">
  <div class="list">
    <div class="row">
      <span class="muted small grow">Captions are the training text. A yellow dot marks an image without a caption.</span>
      <button class="btn small" class:on={assisted} aria-pressed={assisted} disabled={busy} onclick={() => (assisted = !assisted)}>Caption suggestions</button>
    </div>

    <label class="field"><span>Training captions</span>
      <select aria-label="Training captions" value={draft.caption_mode ?? "short"} disabled={locked} onchange={(e) => onmode(e.currentTarget.value as CaptionMode)}>
        <option value="short">Short</option><option value="detailed">Detailed</option><option value="mixed">Mixed</option>
      </select>
    </label>
    <p class="muted small">Mixed alternates short and detailed in image order, starting with short. If only one caption exists, all modes use it. Imports and suggestions use the short field.</p>
    {#if assisted}
      <div class="assistant">
        <p class="muted small">Only selected images go to the model, up to 8 per request. Nothing is saved or queued.</p>
        {#if settings?.local_captions}
          <p class="muted small">Local Qwen VL proposes short captions and tags on the Lab host. It does not call the remote model or change settings.</p>
        {/if}
        {#if settings?.model || !settings?.local_captions}
          <p>Remote model: <strong>{settings?.model || "Not configured"}</strong> <span class="muted">{settings?.base_url || "Set the enhancer in Settings."}</span></p>
          <p class="muted small">Remote settings proposals use all captions and image sizes, not the images.</p>
        {/if}
        <div class="row">
          <span class="num">{selected.length} selected</span>
          <button class="btn small" disabled={busy || !without.length} onclick={() => (selected = without)}>Select images without caption</button>
          <button class="btn small" disabled={busy || !draft.images.length} onclick={() => (selected = draft.images.map((i) => i.id))}>Select all</button>
          <button class="btn small ghost" disabled={busy || !selected.length} onclick={() => (selected = [])}>Clear</button>
        </div>
        <div class="row">
          {#if settings?.local_captions}
            <button class="btn" disabled={!canPropose || !selected.length} onclick={() => onpropose(true)}>Suggest with local Qwen VL</button>
          {/if}
          {#if settings?.model}
            <button class="btn" disabled={!canPropose} onclick={() => onpropose(false)}>{settings.local_captions ? "Remote: " : ""}{selected.length ? "Propose captions and settings" : "Propose settings only"}</button>
          {/if}
          {#if proposing}<button class="btn" onclick={oncancel}>Cancel</button>{/if}
          {#if dirty && !proposal}<span class="muted small">Save the dataset first.</span>{/if}
        </div>
        {#if progress}<p role="status">{progress.phase === "captions" ? `Caption requests: ${progress.completed} of ${progress.total} done` : "Proposing training settings…"}</p>{/if}
      </div>
    {/if}

    {#if messages.length}<ul class="bad messages" role="status">{#each messages as message}<li>{message}</li>{/each}</ul>{/if}

    <!-- svelte-ignore a11y_no_noninteractive_element_interactions (dropping files is an extra way to use the upload tile) -->
    <ul class="grid" ondragover={(e) => e.preventDefault()} ondrop={drop}>
      <li>
        <label class="tile add" class:off={fixed}>
          <span>Add images<br />and .txt captions</span>
          <input class="sr-only" type="file" multiple accept="image/jpeg,image/png,image/webp,.txt" aria-label="Upload dataset images and captions" disabled={fixed}
            onchange={(e) => { const input = e.currentTarget; const files = Array.from(input.files ?? []); input.value = ""; onupload(files); }} />
        </label>
      </li>
      {#each draft.images as item, i (item.id)}
        {@const waits = pending.includes(item.id)}
        <li>
          <button class="tile" aria-pressed={i === at} onclick={() => (index = i)}
            aria-label="{item.name}{!missingCaption(item) ? '' : ', no caption'}{waits ? ', proposal to review' : ''}">
            <img src={item.thumb} alt="" loading="lazy" />
            {#if hasSubjectMask(item)}<span class="badge">Masked</span>{/if}
            <span class="dot {waits ? 'live' : !missingCaption(item) ? 'good' : 'warn'}"></span>
          </button>
          {#if assisted}
            <input class="send" type="checkbox" aria-label="Send {item.name} for caption suggestions" checked={selected.includes(item.id)} disabled={busy}
              onchange={(e) => { selected = e.currentTarget.checked ? [...selected, item.id] : selected.filter((id) => id !== item.id); }} />
          {/if}
        </li>
      {/each}
    </ul>
    <p class="muted small">JPEG, PNG or WebP with optional .txt captions of the same name. 100 images, 32 MiB per image, 2 GiB in total. No ZIP files.
      {#if dirty}Save the dataset before you add or remove images.{/if}</p>
    <details><summary>Caption tips (optional)</summary><p class="muted small">Each run uses one reviewed caption per image: text-encoder outputs are cached for training. Review the captions before you save and queue.</p></details>
  </div>

  {#if image}
    <section class="editor" aria-label="Selected image" tabindex="-1" bind:this={editor}>
      <div class="row">
        <strong class="grow ellipsis">{image.name}</strong>
        <span class="muted small num">{at + 1} of {draft.images.length}</span>
        <button class="btn small" aria-label="Previous image" disabled={at === 0} onclick={() => show(at - 1)}>‹</button>
        <button class="btn small" aria-label="Next image" disabled={at >= draft.images.length - 1} onclick={() => show(at + 1)}>›</button>
      </div>
      <a href={image.url} target="_blank" rel="noopener" title="Open the full image"><img class="picture" src={image.url} alt={image.name} loading="lazy" /></a>
      {#key image.id}
        <TrainingMask {image} {fixed} {onmask} supported={supportsMasks(draft.config.base)} />
      {/key}
      {#if candidate && proposal}
        <div class="proposed">
          <span class="muted small">Proposed by {proposal.model} · not applied</span>
          <label class="field"><span>Proposed caption · {image.name}</span>
            <textarea value={candidate.caption} oninput={(e) => oncandidate(image.id, { caption: e.currentTarget.value })}></textarea></label>
          <label class="field"><span>Proposed tags · {image.name}</span>
            <textarea class="short" value={candidate.tags.join("\n")} oninput={(e) => oncandidate(image.id, { tags: tags(e.currentTarget.value) })}></textarea></label>
          <div class="row">
            <button class="btn small primary" onclick={() => resolve(image.id, true)}>Use</button>
            <button class="btn small" onclick={() => resolve(image.id, false)}>Dismiss</button>
          </div>
        </div>
      {/if}
      <fieldset disabled={locked}>
        <div class="pair">
          <label class="field"><span>Short caption</span>
            <textarea value={image.caption} placeholder="Describe this image…" oninput={(e) => onedit(image.id, { caption: e.currentTarget.value })}></textarea></label>
          <label class="field"><span>Detailed caption</span>
            <textarea aria-label="Detailed caption" value={image.detailed_caption ?? ""} placeholder="Add pose, setting, light…" oninput={(e) => onedit(image.id, { detailed_caption: e.currentTarget.value })}></textarea></label>
        </div>
        <p class="muted small">For training: {missingCaption(image) ? "no caption" : captions[at].detailed ? "detailed" : "short"}</p>
        <label class="field"><span>Tags · {image.name} · one per line, for your own sorting</span>
          <textarea class="short" value={image.tags.join("\n")} oninput={(e) => onedit(image.id, { tags: tags(e.currentTarget.value) })}></textarea></label>
      </fieldset>
      <div class="row">
        <span class="muted small grow num">{image.width} × {image.height} · {(image.size / 1024 ** 2).toFixed(1)} MiB</span>
        {#if removing === image.id}
          <span class="bad small">Remove this image?</span>
          <button class="btn small danger" disabled={fixed} onclick={() => { removing = ""; keepFocus(); onremove(image.id); }}>Remove</button>
          <button class="btn small" onclick={() => { removing = ""; keepFocus(); }}>Keep</button>
        {:else}
          <button class="btn small danger" disabled={fixed} onclick={() => { removing = image.id; keepFocus(); }}>Remove image</button>
        {/if}
      </div>
    </section>
  {/if}
</div>

<style>
  .images { display: grid; grid-template-columns: minmax(0, 1fr) minmax(300px, 400px); gap: 18px; align-items: start; }
  .list, .assistant, .editor, .proposed, fieldset { display: grid; gap: 12px; min-width: 0; }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; min-width: 0; }
  .small { font-size: 0.82rem; }
  p { margin: 0; overflow-wrap: anywhere; }
  fieldset { border: 0; padding: 0; margin: 0; }
  .assistant, .proposed { padding: 12px; border: 1px solid var(--accent); border-radius: 8px; background: var(--accent-soft); }
  .messages { margin: 0; padding-left: 18px; }
  .grid { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(auto-fill, minmax(104px, 1fr)); gap: 8px; }
  .grid li { position: relative; aspect-ratio: 1; }
  .tile { position: relative; display: block; width: 100%; height: 100%; padding: 0; border: 1px solid var(--line); border-radius: 8px; background: var(--field); overflow: hidden; }
  .tile[aria-pressed="true"] { outline: 2px solid var(--accent); outline-offset: 1px; }
  .tile img { width: 100%; height: 100%; object-fit: cover; }
  .badge { position: absolute; bottom: 4px; left: 4px; padding: 2px 4px; color: white; background: #000b; font-size: 0.75rem; }
  .tile .dot { position: absolute; right: 6px; bottom: 6px; width: 12px; height: 12px; border: 2px solid rgb(0 0 0 / 0.6); }
  .add { display: grid; place-content: center; border-style: dashed; border-color: var(--line-strong); background: var(--panel); color: var(--muted); font-size: 0.8rem; text-align: center; cursor: pointer; }
  .add:focus-within { outline: 2px solid var(--accent); outline-offset: 2px; }
  .add.off { cursor: default; opacity: 0.5; }
  .send { position: absolute; left: 6px; top: 6px; width: 18px; height: 18px; accent-color: var(--accent); }
  summary { cursor: pointer; margin-bottom: 6px; color: var(--muted); font-size: 0.86rem; }
  .editor:focus { outline: none; } /* it only holds the focus for the keys; it is not a control */
  .editor { position: sticky; top: calc(var(--top) + 16px); padding: 14px; border: 1px solid var(--line); border-radius: var(--radius); background: var(--panel); }
  .picture { display: block; width: 100%; max-height: 42vh; object-fit: contain; border-radius: 8px; background: #000; }
  .pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(130px, 100%), 1fr)); gap: 8px; }
  .pair textarea { min-height: 9em; }
  .short { min-height: 54px; }
  .field, textarea { min-width: 0; }
  @media (max-width: 1100px) {
    .images { grid-template-columns: minmax(0, 1fr); }
    .editor { position: static; }
  }
</style>
