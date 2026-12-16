<script lang="ts">
  import { PURPOSES, preset, presetConfig, type Purpose } from "../lib/training-guide";
  import type { TrainingConfig } from "../lib/types";

  let { config, images, change }: { config: TrainingConfig; images: number; change: (next: TrainingConfig) => void } = $props();
  let purpose = $state<Purpose>("character");
  const chosen = $derived(PURPOSES.find((p) => p.id === purpose)!);
  const p = $derived(preset(config.base, purpose));
  const next = $derived(presetConfig(config, purpose, images));
</script>

<section class="presets" aria-label="Training presets">
  <h2>Start from a preset</h2>
  <div class="row">
    <label class="field"><span>What do you train?</span>
      <select bind:value={purpose}>{#each PURPOSES as option}<option value={option.id}>{option.label}</option>{/each}</select>
    </label>
    <button class="btn" type="button" onclick={() => change(next)}>Apply preset</button>
  </div>
  <p class="muted">{next.steps} steps ({images ? `${Math.round(next.steps / images)} exposures per image; target ${p.exposures}${next.steps === p.minSteps && images * p.exposures < p.minSteps ? `, raised to the ${p.minSteps}-step minimum for a small set` : next.steps === p.maxSteps ? `, capped at ${p.maxSteps} steps` : ""}` : `target ${p.exposures} exposures per image, counted for 30 images`}) · rank {p.rank} · alpha = rank ·
    learning rate {p.learning_rate} · 1024 px · caption dropout {p.caption_dropout} · save every 250 · evidence: {p.confidence}.
    Name, base, trigger and seed stay. Apply changes the draft only.</p>
  {#if !config.preview_prompts?.length}<p class="muted">Apply also adds 4 evaluation prompts. Each prompt renders once per saved checkpoint and strength{config.base === "krea2" ? " on RAW at 52 steps with CFG" : ""}, which adds GPU time to the run. Remove prompts you do not need.</p>{/if}
  <ul>{#each chosen.advice as line}<li>{line}</li>{/each}</ul>
  {#if config.base === "sft"}
    <p class="note">MOSS: train on Base if you can. In one measured run, training on SFT drew the trigger as text and changed images without the trigger; Base did not. A LoRA trained on Base runs only with MOSS Base in Create today.</p>
  {:else if config.base === "krea2"}
    <p class="note">Krea 2: RAW previews look flatter than Turbo renders. Before you choose a checkpoint, render it on Turbo (8 steps, CFG 1, strength 1.0). If it needs strength 1.5, check the trigger, caption wording and rank before you add steps.</p>
  {/if}
</section>

<style>
  .presets { display: grid; gap: 8px; max-width: 760px; padding: 12px; border: 1px solid var(--line); border-radius: 8px; }
  .row { display: flex; flex-wrap: wrap; align-items: end; gap: 8px 12px; }
  .field { display: grid; gap: 4px; min-width: 0; }
  p, ul { margin: 0; overflow-wrap: anywhere; }
  ul { padding-left: 18px; display: grid; gap: 4px; }
  .note { padding: 8px 10px; border-radius: 6px; background: var(--accent-soft); }
</style>
