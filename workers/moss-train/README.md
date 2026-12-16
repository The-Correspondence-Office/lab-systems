# Headless MOSS trainer

The HTTP process uses Pillow for masked snapshots. The manifest needs only the standard library. Only the isolated child imports
AI Toolkit/torch. Upstream is MIT, fixed at
`14f8f95090689b585093e5aaf48bc1e2e0a67ea4`; the image retains its LICENSE.
No Comfy image, UI/server, hub publishing, user YAML, user paths, or runtime
model downloads. Training and optional checkpoint previews go through the same
`moss.train` child in the GPU queue; previews never launch a second GPU process.

## Subject masks (MOSS SFT and Base)

In Training → Images, select a same-size SAM 3 image mask or draw one. Check the
subject in the overlay: dimensions do not prove it came from the same image.
Apply saves a grayscale PNG in the dataset, independent of the gallery item.
Use upright source images without EXIF rotation. Unmasked images use normal loss.

The worker stages masks outside the image folder, applies the bucket flip, resize
and crop, then averages coverage per 16×16 packed latent cell. Weights have mean
one. A black cell has zero direct loss, but the model still sees the full image.
An empty crop or a skipped mask multiplication stops training. The CPU loss test
can also run the pinned methods with `AI_TOOLKIT_ROOT` set to the Toolkit checkout.

## Runtime prerequisites / verification gate

- Build the independent image on Linux amd64, CUDA 13 driver (upstream requires
  NVIDIA >=580). The test host 4090/615.78.08 satisfies that driver requirement;
  synthetic 512px/rank 4 SFT and Base training, partial-run resume and managed-LoRA inference passed on the test host. Higher-resolution/rank memory use is not benchmarked; see [live acceptance](../../docs/moss-training.md#live-acceptance-on-the-test-host).
- `deploy/build-worker.sh moss-train` builds it. `MOSS_TRAIN_BASE` may pin the CUDA
  base by digest. Torch/vision/audio and critical upstream packages are pinned;
  upstream still has floating transitive dependencies. Preserve/promote the built
  image digest and `/opt/ai-toolkit/LAB_REQUIREMENTS.lock` after verification.
  The independent image built and real Toolkit/MOSS imports passed with the test host GPU access; eager upstream model imports initialize CUDA. See the acceptance record for the image/dependency-freeze identity.
- Read-only `/models` must contain the existing lab files (not newer `_attn` names):
  `diffusion_models/moss_image_{sft,base}_int8_convrot.safetensors`,
  `text_encoders/qwen3.5_9b_int8_convrot.safetensors`, and
  `vae/flux2-vae.safetensors`. Only the selected base is required for submission.
- Provision this additional **offline bundle ahead of time**, not at job startup:

  ```text
  /models/moss-training/
    manifest.json
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
    tokenizer/chat_template.jinja
    qwen/config.json
  ```

  The tokenizer is from `OpenMOSS-Team/MOSS-Image-SFT`; the config is from
  `Qwen/Qwen3.5-9B`. `manifest.json` pins their exact 40-hex hub revisions and SHA-256
  of every file (the template below shows the schema; exact provisioned revisions/hashes are in [setup](../../docs/moss-training.md#provision-the-offline-metadata-bundle)):

  ```json
  {
    "sources": {
      "tokenizer": {"repo":"OpenMOSS-Team/MOSS-Image-SFT","revision":"<40 hex>"},
      "qwen": {"repo":"Qwen/Qwen3.5-9B","revision":"<40 hex>"}
    },
    "files": {
      "tokenizer/tokenizer.json":"<sha256>",
      "tokenizer/tokenizer_config.json":"<sha256>",
      "tokenizer/chat_template.jinja":"<sha256>",
      "qwen/config.json":"<sha256>"
    }
  }
  ```

  The adapter redirects upstream tokenizer/config lookups to this verified bundle.
  Hugging Face/transformers offline flags are enforced before child imports, not
  merely inherited from an operator's environment. No fallback weights are allowed.
- Host `/srv/ssd/lab/training` mounts at `/lab/training`; `snapshots` is overlaid
  read-only. Snapshots are copied into each persistent `runs/<jobid>/dataset` because
  upstream writes latent/text caches beside images. Inference mounts only `loras/`
  read-only at `/opt/ComfyUI/models/loras/lab`.

## Lifecycle and integration

`runs/<jobid>/` holds `run.json`, generated `trainer.json`, `train.log`, the private
working dataset/cache, and checkpoint bundles. `latest.json` atomically selects a
completed immutable adapter + optimizer pair, with fingerprints and content hashes.
Partial saves are never selected; interrupted publication can be retried. Requeue
uses this run; explicit resume copies a verified source pair into the new run and
never modifies the source. Compatibility covers snapshot contents, all config,
weight contents, offline bundle, toolkit revision, network, and optimizer. Resume
restores completed step + weights + optimizer; **not bit-exact RNG/data-loader state**.
Checkpoints are retained (no automatic run/checkpoint deletion); budget disk space
for rank/steps/save interval, especially `save_every=1`.

Native interval saves are disabled. The subclass saves after upstream has advanced
its completed-step counter. Cancellation sends SIGUSR1 only to the trainer, whose
handler only sets a flag. Safe preparation hooks stop without publishing untrained
state; a completed training step saves before stopping. After 25 seconds the parent
kills the process group and reaps its child; scheduler grace must accommodate this
window plus container overhead (the backend default is 30 seconds). Forced interruption preserves the last published
pair. Structured events have a private pipe; stdout/stderr are persistent logs.

Success exports exactly `final.safetensors` in `job.out_dir`. Meta contains `config`,
`dataset` snapshot ID/hash, `base`, `name`, `trigger`, asset identities, toolkit
revision, fingerprint, steps and resume source for the backend's managed registry.
No output is imported on failure/cancellation. Snapshots use the backend contract: `manifest.json` contains
`id,dataset,name,instructions,revision,created,config,images`. Each image contains
`id,name,caption,tags,width,height,size,mime,file,caption_file`, with generated
`images/<id>.<ext>` and `images/<id>.txt` paths (no URL/thumbnail fields). Config must
match the immutable snapshot after defaults. The worker validates the schema,
metadata, IDs, paths, caption bytes, size limits, and snapshot content identity.

Inference resolves only managed generated IDs and manifests, verifies size/checksum,
requires the manifest base to match, and uses the existing JSON-safe `add_trigger`.
Auto/Standard targets SFT; explicit Base/Standard targets Base. Moody, Kromoss and
all turbo combinations are rejected for managed LoRAs. Both matching SFT/Standard and Base/Standard passed synthetic trained-LoRA GPU smoke tests; this is not a training-quality claim. Existing generation graphs
are unchanged when no managed adapter is active.

## Optional checkpoint previews

- `preview_prompts` defaults to `[]` (disabled). Supply at most four nonblank Unicode
  strings, each at most 2,000 code points, with no invalid control characters (CR,
  LF and tab are allowed). The child also checks the actual chat-templated Qwen
  input against its 4,096-token cap and fails rather than silently truncating.
- `preview_steps` defaults to `0`, meaning 50 inference steps; explicit values
  1–100 are accepted, even with previews disabled. Empty prompts and zero steps
  are omitted from normalized config/identity, matching backend marshaling and
  preserving exact old fingerprints. Raw snapshot hashing and adapter version 1
  are unchanged. Preview settings must match the immutable queued snapshot.
- Enabled previews require `ceil(steps / save_every) <= 100`. A baseline at step 0
  uses **no LoRA**, including after resume. Each interval/final checkpoint gets a
  strength-1 preview of its **serialized bf16 adapter**, not live fp32 parameters.
  Temporary adapter loading is checked by a serialized-key/value round-trip, then
  live weights are restored in place without replacing optimizer parameters.
- Inputs are paired: square training resolution, guidance 3, configured inference
  steps, and `(training seed + prompt index) % 2147483648`. The effective prompt
  is unchanged when `trigger.lower() in prompt.lower()`, matching existing Python
  inference; otherwise a nonempty trigger is prefixed as `<trigger>, `. Literal
  `--` text is never passed through Toolkit's flag-parsing constructor.
- Prompt embeddings are cached explicitly **before the text encoder is unloaded**
  and rebuilt on restart. Native sampling remains disabled. Python/NumPy/torch
  RNG, hooks, network multiplier/mode and live LoRA state are preserved around
  previews. Denoising checks cancellation each iteration; the supervisor's 25s
  forced-stop fallback still applies. Errors abort the child, not training in
  potentially corrupted state. A small OOM guard prevents Toolkit's training-step
  OOM skip from advancing the completed-step counter and publishing a false step.

Published sets live at `runs/<jobid>/previews/<step:09d>/`:

```text
000000000/manifest.json  # public fields only
000000000/identity.json  # private: fingerprint, adapter_sha256 (empty at step 0)
000000000/0.png          # through 3.png, one per prompt
```

The public manifest has exactly `step,width,height,inference_steps,guidance_scale,
lora_strength,images`; each image has exactly `prompt,seed,file,sha256`. Files are
bounded to 16 MiB/PNG, 64 KiB/JSON, 101 sets / 404 images, and about 6.33 GiB total
published preview bytes. A whole set is staged, validated/checksummed, fsynced and
renamed before it becomes visible. Numeric directories are immutable and verified
before reuse; abandoned `.partial-*` stages are cleaned on retry. There are no
Toolkit prompt/thumbnail sidecars. Preview deletion/retention is run-level policy,
not automatic worker pruning.

Explicit resume copies verified baseline and published eligible sets via staging,
with fresh files (no symlinks/hardlinks); historical adapter provenance is checked
against matched bundles where present. Retries reuse their own published sets.
A missing preview for the resumed interval/final checkpoint is recovered before
another optimizer step. Even an already-final checkpoint launches the child if
its baseline/final preview is missing. Cancellation saves the matched checkpoint
first, then skips sampling; cancellation-only noninterval saves do not get a
preview. A cancelled/incomplete set is never published and cannot undo a checkpoint.

**Cost / verification gate:** enabled previews add one complete inference per
prompt for the baseline and every saved checkpoint, serially occupying the training
GPU. Token-cache CPU memory, LoRA copy/restore, quantized sampling VRAM, restart
recovery, cancellation latency and paired deterministic pixels still require the
new image's GPU smoke test. Existing training-only GPU acceptance below does not
verify this new sampling adapter. Identical inputs are deterministic settings, not
a promise of bit-identical pixels across different GPU/software builds.

## CPU tests and remaining gate

```sh
cd workers/moss-train
PYTHONPATH=.:../sdk python3 -m unittest discover
```

The suite covers strict config, manifest without torch, snapshots, immutable matched
checkpoint publication/resume, safe trainer hooks, real fake-child supervision,
progress/cancellation/forced cleanup, output/meta, and deployment wiring. Preview
coverage includes old identity/hash fixtures, literal flags, atomic sets/quotas,
copy integrity, cancellation and final-preview recovery. Sampler state/optimizer
checks use CPU torch/NumPy/safetensors when installed (otherwise seven tests skip);
the exact pinned `GenerateImageConfig` is exercised without importing Toolkit when
its source checkout is available via `AI_TOOLKIT_ROOT` or `/tmp/lab-ai-toolkit-upstream`.
The HTTP/manifest process still requires none of these heavy dependencies.
The container build/import check, pinned auxiliary provisioning and scheduler-managed synthetic **512px** SFT/Base training and inference passed, including partial SFT cancellation/optimizer resume. Details are in the [acceptance record](../../docs/moss-training.md#live-acceptance-on-the-test-host). The shared default stays 768px; larger settings are not benchmarked.
