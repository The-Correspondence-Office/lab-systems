# Krea 2 RAW LoRA training

**Training → Datasets** supports native Krea 2 RAW (`base: krea2`) alongside MOSS SFT/Base. This is the Krea 2 MMDiT, **not FLUX Krea**. The user selected official RAW training rather than training the installed community Turbo derivatives. Generation retains its existing `dark-beast-3` default and gains explicit official **Krea 2 RAW** / **Krea 2 Turbo** choices.

## Workflow and compatibility

1. Prepare one reviewed caption per image, select **Krea2 RAW**, save the dataset/settings, then explicitly queue training. Optional LLM caption/config proposals still require review → Apply → Save; they never queue automatically or change the selected model family.
2. `krea.train` runs in worker `krea-train`, in the **same single-GPU FIFO** as generation and MOSS training. No independent Toolkit queue or model download occurs at runtime.
3. Open **Runs → Open overview**. The baseline is leftmost, followed by every actual saved checkpoint in numeric step order. Give a checkpoint a nickname, then **Use in Create**. This selects an immutable adapter ID and navigates; generation still requires **Queue**.
4. Managed Krea2 adapters work with every Krea 2 checkpoint offered in Create, including community fine-tunes. Results can vary by checkpoint. **Use in Create** keeps the selected Krea 2 checkpoint; switching from another family selects official Turbo. Prompt/settings are retained, and incompatible existing adapters must be resolved explicitly rather than silently removed. Required triggers are automatically inserted without duplicates.

Datasets, snapshots, matched optimizer/adapter bundles, promotion/renaming, final import, history, cancellation and explicit resume share the [MOSS training lifecycle](moss-training.md#persistence-and-cancellation). Legacy MOSS configs/fingerprints and default behavior remain unchanged. Nicknames never become paths or mutable weight aliases.

For presets, captions, triggers and checkpoint reading, see the [LoRA training guide](../backend/internal/api/docs/training.md) (also served at `/api/docs/training`).

## RAW previews are not Turbo renders

Evaluation runs on the **resident RAW training transformer inside its existing GPU lease**, never a second Turbo model. Omitted/0 `preview_steps` means **52**, with **Toolkit CFG 4.5**, native Euler and an encoded empty negative prompt. Krea's Toolkit pipeline subtracts one from CFG: this matches the [official RAW example](https://huggingface.co/krea/Krea-2-Raw)'s native `--cfg 3.5`. Positive and negative embeddings are cached before the text encoder is unloaded.

RAW uses resolution-dependent scheduling: endpoints `.5` / `1.15`, minimum/maximum resolution `256` / `1280`, no fixed `schedule_mu` (512px square μ = `.58125`). Baseline strength is 0; subsequent previews strictly load the serialized checkpoint at strength 1 and restore live training state. Prompts/seeds/settings otherwise remain fixed. Four prompts and at most 100 saved intervals are supported. RAW CFG requires two denoiser evaluations per step: previews are materially more expensive than Turbo.

Create's official RAW default is **52 steps / CFG 4.5** with encoded empty negative conditioning and the corresponding resolution-derived sampling shift. Official Turbo defaults to **8 / CFG 1**, fixed shift `1.15`. Explicit steps/CFG are preserved; the Krea manifest opts into conditional API defaults for omitted values only. Existing community graphs/defaults are unchanged. A Turbo render can differ substantially from a RAW preview; even matching Toolkit/Comfy settings do not imply bit-identical pixels.

## Offline assets and licenses

Use the exact allowlist in [`deploy/provision-krea2.json`](../deploy/provision-krea2.json) and the [worker contract](../workers/krea-train/README.md). Official Comfy-Org INT8 ConvRot RAW/Turbo repacks are pinned at revision `1171f4dc7e325bf3734586942e737872506c73e1`; both are 13,492,686,496 bytes, totaling about **25.13 GiB** of new weights. Reuse the existing Qwen3-VL FP8 encoder and Qwen-Image VAE only after full size/SHA-256 verification. Do not substitute BF16 weights or community derivatives.

The metadata bundle at `/models/krea2-training/` contains local Qwen config/tokenizers and VAE config, versioned licenses/model cards, Krea AUP/notice, a strict training manifest and richer provenance. Qwen3-VL metadata is pinned at `ebb281ec70b05090aa6165b016eac8ec08e71b17`; Qwen-Image at `75e0b4be04f60ec59a75f475837eced720f823b6`. No Qwen weight shards or Hub cache are required. Runtime forces offline flags before heavyweight imports and verifies assets before starting training.

On the test host, after reviewing and accepting applicable terms:

```sh
python3 deploy/provision-krea2.py --accept-krea-community-license
python3 deploy/provision-krea2.py --verify-only
```

Provisioning stages and fully hashes files before atomic publication. Existing shared weights are reuse-only. A damaged existing bundle fails closed. Original Krea repositories are gated; this approved public repack source is downloadable without credentials, not a license exemption or permission to bypass gates. Krea weights use the **Krea 2 Community License**, not Toolkit's MIT license or Qwen's Apache license. Dataset rights remain separate.

## Runtime and verification

`deploy/build-worker.sh krea-train` derives a separate image from the promoted immutable training runtime digest, with **no package installation or dependency re-resolution**. The build verifies the Toolkit revision, requirements-lock hash and torch `2.13.0+cu130`. `KREA_TRAIN_RUNTIME` may select another digest-pinned promoted copy of that verified environment, never a floating base. MOSS's runtime is not upgraded. See the [worker README](../workers/krea-train/README.md#frozen-container) for exact identities.

Worker port is `18106`; model/snapshot mounts are read-only, persistent run storage read-write. Krea inference also receives the managed `training/loras` mount read-only. Training uses BF16, batch 1, equal rank/alpha, frozen text encoder, cached embeddings/latents, gradient checkpointing and a **linear** timestep policy, without MOSS's block-22 exclusion. The narrow loader preserves native ConvRot weights and strictly converts the original-format Qwen VAE; it does not requantize the model or use a Turbo training assistant.

Static/component tests and image builds are not GPU acceptance. Start at **512px/rank 4**; higher resolution/rank fit and learned quality must not be inferred from a tiny synthetic integration run. This verifies integration, not meaningful training quality.

### Verified on the test host (RTX 4090)

- Both official weights and the reused TE/VAE passed full hash verification; the provisioning repeat `--verify-only` pass used no writes/network. The frozen image built successfully without dependency installation (trainer image ID `07df7da889ee039e9ed3f435c28e2ab34f2350b34478c815ec0cef410b8195d3`).
- A network-disabled, **CPU-only** container strictly loaded the real converted VAE (194 state tensors), text encoder (399 state tensors after vision removal) and both local tokenizers, with no meta parameters remaining. Importing the *entire* upstream diffusion-model package without a GPU hits an unrelated eager Triton device query; the component-only CPU gate avoids that package discovery. The actual training process imports it under the scheduler's GPU lease.
- A two-step synthetic run checked checkpoint previews, promotion and reuse. This was a workflow check, not a training quality comparison.
