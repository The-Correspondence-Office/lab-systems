<script lang="ts">
  import { TRAINING_MODELS } from "../lib/training-models";
  import { PREVIEW_ASPECTS, previewSize } from "../lib/training-state";
  import type { TrainingConfig } from "../lib/types";

  let { config, change }: { config: TrainingConfig; change: (patch: Partial<TrainingConfig>) => void } = $props();
  const model = $derived(TRAINING_MODELS[config.base]);
  const prompts = $derived(config.preview_prompts ?? []);
  const strengths = $derived(config.preview_strengths?.length ? config.preview_strengths : [1]);
  const size = $derived(previewSize(config));
  const cfg = $derived(config.preview_cfg || model.previewCfg);
  /** "1, 1.4" → [1, 1.4]; text that is not a number stays NaN so validation shows the error. */
  const parseStrengths = (text: string) => text.split(/[\s,]+/).filter(Boolean).map(Number);
  const promptHints = [
    "Describe a familiar subject or style in a scene like your training images…",
    "Try an unseen subject in a novel scene or pose to check generalization…",
    "Describe a scene without text or speech bubbles to check unwanted lettering…",
    'Optionally test exact quoted text, such as a sign reading "Hello"…',
  ];
</script>

<section class="preview-settings">
  <h2>Checkpoint evaluation (optional)</h2>
  <p class="muted">{prompts.length ? "Previews enabled." : "Previews disabled — add a prompt to enable."} Up to 4 prompts, 2000 Unicode characters each. Remove all prompts to disable.</p>
  <details><summary>Evaluation ideas (optional)</summary>
    <p class="muted">Test a familiar concept for learning, an unseen subject for generalization, and unwanted text or speech bubbles. Optionally test exact quoted text. Include the subject or style you want to evaluate; the run adds your trigger.</p>
  </details>
  {#each prompts as prompt, index}
    <div class="prompt">
      <label class="field"><span>Evaluation prompt {index + 1}</span>
        <textarea aria-label={`Evaluation prompt ${index + 1}`} value={prompt}
          placeholder={promptHints[index]}
          oninput={(e) => change({ preview_prompts: prompts.map((p, i) => i === index ? e.currentTarget.value : p) })}></textarea>
      </label>
      <button class="btn small" type="button" onclick={() => change({ preview_prompts: prompts.filter((_, i) => i !== index) })}>Remove prompt</button>
    </div>
  {/each}
  <button class="btn small" type="button" disabled={prompts.length >= 4} onclick={() => change({ preview_prompts: [...prompts, ""] })}>Add prompt</button>
  <label class="field"><span>Preview inference steps · 0 or blank = {model.previewSteps}; otherwise 1–100</span>
    <input aria-label="Preview inference steps" type="number" min="0" max="100" step="1" value={config.preview_steps ?? 0}
      oninput={(e) => change({ preview_steps: e.currentTarget.value === "" ? 0 : e.currentTarget.valueAsNumber })} />
  </label>
  <div class="fidelity">
    <label class="field"><span>Preview CFG · 0 = model default ({model.previewCfg})</span>
      <input aria-label="Preview CFG" type="number" min="0" max="10" step="0.1" value={config.preview_cfg ?? 0}
        oninput={(e) => change({ preview_cfg: e.currentTarget.value === "" ? 0 : e.currentTarget.valueAsNumber })} />
    </label>
    <label class="field"><span>Checkpoint LoRA strengths · up to 3, e.g. 1, 1.4</span>
      <input aria-label="Checkpoint LoRA strengths" value={(config.preview_strengths ?? []).join(", ")} placeholder="1"
        onchange={(e) => change({ preview_strengths: parseStrengths(e.currentTarget.value) })} />
    </label>
    <label class="field"><span>Preview shape</span>
      <select aria-label="Preview shape" value={config.preview_aspect ?? ""} onchange={(e) => change({ preview_aspect: e.currentTarget.value as TrainingConfig["preview_aspect"] })}>
        <option value="">Square</option>
        {#each Object.entries(PREVIEW_ASPECTS) as [aspect, [w, h]]}<option value={aspect}>{aspect} ({w < h ? "portrait" : "landscape"})</option>{/each}
      </select>
    </label>
  </div>
  <p class="muted">Extra inference cost: one no-LoRA baseline per prompt, then {strengths.length} {strengths.length === 1 ? "image" : "images"} per prompt for every saved checkpoint (including the final step). Each extra strength adds one more render per prompt and checkpoint. Comparisons reuse the same prompt, seed and inference settings: {size[0]} × {size[1]} (about {config.resolution}² pixels), CFG {cfg}, checkpoint LoRA {strengths.length === 1 ? "strength" : "strengths"} {strengths.join(" and ")}.</p>
  {#if config.base === "krea2"}<p class="muted">Krea2 RAW previews can differ from Turbo renders and are more expensive than few-step Turbo generation. Krea CFG here is the toolkit value: native CFG + 1 (4.5 = native 3.5). RAW at low CFG looks flat, so a low CFG does not imitate Turbo; strengths and shape still match what you ship.</p>{/if}
  <p class="muted">Evaluation prompts stay in this app and are not sent to the LLM. Save with the dataset; Queue freezes these settings for that run.</p>
</section>

<style>
  .preview-settings, .prompt { display: grid; gap: 8px; min-width: 0; }
  .fidelity { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 8px 12px; }
  .preview-settings { padding: 12px; border: 1px solid var(--line); border-radius: 8px; }
  .field, input, textarea { min-width: 0; }
  p { margin: 0; overflow-wrap: anywhere; }
  .btn { justify-self: start; }
  summary { cursor: pointer; }
</style>
