# MOSS LoRA training

The **Training** tab adds browser-owned image/caption datasets and headless [AI Toolkit](https://github.com/ostris/ai-toolkit/) training to the lab's existing GPU queue. It does not run Toolkit's independent UI or queue. The source is pinned to MIT-licensed revision `14f8f95090689b585093e5aaf48bc1e2e0a67ea4`; weights, datasets, checkpoints and credentials remain outside Git.

## Workflow

1. Create a dataset and upload JPEG, PNG or single-frame WebP images. You can select same-basename `.txt` files with the images to import captions. Original names are metadata only. Limits: 100 images, 32 MiB per image, 2 GiB per dataset.
2. Edit **Short** and **Detailed** captions side by side. Select Short, Detailed or Mixed in Images. Review shows how many of each will train. Tags only organize the dataset. Choose SFT or Base, a name, an optional trigger and the bounded training settings. Manual caption/config editing works without an LLM.
3. For short captions and tags, use [local Qwen VL](#local-qwen-vl-captions) if enabled. Optional **remote analysis** uses the remote OpenAI-compatible model configured in Settings. Only the selected dataset images are sent, resized to at most 1024px, in batches of at most eight. Known text-only or missing models are rejected before image submission. Configuration analysis uses all candidate captions and dimensions as **text only**. Images, captions and instructions are task data, not executable configuration.
4. Review/edit the proposal, **Apply**, then **Save**. These are separate from **Queue training**. Cancelling analysis or switching/editing the dataset invalidates stale responses. No suggestion endpoint saves changes or starts GPU work.
5. Queue training explicitly. The server captures an immutable copy of the reviewed image/`.txt` pairs and settings. Later source edits/deletion do not affect a queued run.
6. Follow progress in the shared queue. Use **Runs → Open overview** to compare actual saved checkpoints left to right, with more training toward the right. Name a useful intermediate or final checkpoint and choose **Use in Create**; it also appears under **Saved LoRAs**. This only selects/navigates—generation still requires **Queue**. Managed adapters are checksummed and resolved by immutable ID, never nicknames or arbitrary paths. Their required triggers are inserted automatically, including into layout JSON.

Defaults: 1000 steps, rank 16, learning rate 0.0001, resolution 768, save every 250 steps, seed 42. Valid resolutions are 512/768/1024; rank 4/8/16/32/64; steps 1–20000. A tiny 512px synthetic smoke proves the integration, **not training quality or a good production recipe**. Only matching non-turbo SFT/Base checkpoints are supported for managed adapters; Moody, Kromoss and turbo combinations are rejected rather than guessed.

## Local Qwen VL captions

Use a recent CPU-only build of llama.cpp with Qwen3-VL and JSON schema support. Put a Qwen3-VL-2B-Instruct GGUF (for example Q4_K_M) and its matching vision projector on the Lab host. Use local files, not a download option. Start a dedicated server in the same network namespace as labd. Replace the file names below with your paths:

```sh
llama-server -m /models/qwen3-vl-2b-instruct.gguf --mmproj /models/mmproj.gguf \
  --alias qwen3-vl --host 127.0.0.1 --port 18139 --parallel 1 \
  --n-gpu-layers 0 --no-mmproj-offload --threads 4 --ctx-size 16384
```

Set `LABD_LOCAL_CAPTION_PORT=18139` or add `-local-caption-port 18139` to the labd command. Omit it to disable local captions. To disable remote access too, use `-enhancer-hosts=`. Do not enable enhancer development ports. Only use a trusted local server: labd checks the model alias, not the weights or device. Verify CPU placement in the server log. CPU and RAM are still shared with other work.

Save the dataset and optional instructions. In **Training → Images → Caption suggestions**, select individual images, all images or images without captions. Click **Suggest with local Qwen VL**. Review and edit each result, then use or dismiss it, or apply all to the draft. Save separately. Detailed captions and training settings stay unchanged. Remote settings proposals are a separate action and can send the reviewed captions off the host.

The UI calls the existing `/suggest` endpoint with `"provider":"local"`. Each request has up to eight images and a 30-minute timeout. The server processes one image at a time and rejects concurrent local batches. It sends the selected JPEGs (up to 1024 px), short captions, tags, IDs, dimensions and instructions to loopback only. There is no cloud fallback or job queue. Try fewer images if the CPU is slow. A failed batch stops the proposal without saving partial results.

## Dataset size

The dataset stores the short text in `images[].caption` (also used for `.txt` imports and assistant suggestions), an optional `images[].detailed_caption` and a top-level `caption_mode` (`short` by default, `detailed` or `mixed`). Each caption allows 2000 characters. A PUT that omits either new field keeps its saved value. Send an empty detailed caption to clear it.

Mixed alternates complete pairs in dataset order, starting with short. In every mode a lone caption is used as-is. Images with no caption still show a warning. Each snapshot stores only the selected text in the existing manifest and `.txt` file. Resume and continue use that same text. To compare modes, save and queue a new run with the same settings and evaluation prompts.

See the [LoRA training guide](../backend/internal/api/docs/training.md) (also served at `/api/docs/training`) for researched presets per purpose, caption rules and how to read checkpoints. Start with **20–40 well-curated images** rather than filling the 100-image limit. As general LoRA heuristics (not MOSS-specific guarantees), 15–30 varied images can be a useful first subject/character experiment; a style often benefits from 30–80 images spanning different subjects. Remove blurry images, watermarks and near-duplicates. Vary framing, angle, lighting and background, and caption attributes that should remain changeable.

## Checkpoint comparisons

Optional **evaluation prompts** compare the base model without a LoRA against each saved training checkpoint, not against different base-model options. Use a few fixed prompts: one familiar scene, one new composition, and optionally a scene that tests whether the style/subject generalizes. These are evaluation inputs, not extra training captions.

Previews are disabled until prompts are added. Save up to four prompts with the training settings before queuing. **Preview inference steps** defaults to 50 (1–100 allowed). By default each pair uses the same effective prompt **including the trigger**, seed, square training resolution, inference steps and CFG 3, and only adapter strength changes: 0 for the baseline and 1 for the checkpoint. Optional **Preview CFG**, **Checkpoint LoRA strengths** (up to 3, e.g. 1 and 1.4) and **Preview shape** (2:3 to 16:9, about the same pixel count) bring previews closer to how you generate; each extra strength adds one render per prompt and checkpoint. Prompt seeds are the training seed plus the zero-based prompt index, wrapping at 2147483648.

The baseline is generated once and reused. Checkpoint images are generated automatically after completed save intervals and at the final step, within the training job's existing GPU slot. This adds inference time to every save interval; it does not create a second GPU queue. Enabled previews allow at most 100 checkpoint intervals per run, so increase **Save every** for very long runs. Use **Runs → Open overview** for baseline/checkpoint columns and aligned prompt rows. The comparison scrolls horizontally inside the view, including on mobile; missing previews are distinct from missing checkpoints.

Published image sets persist under `runs/<job>/previews/`, separate from gallery media. Cancellation prioritizes the safe checkpoint and skips new sampling; an interrupted image set is never displayed as complete. Preview prompts/settings are frozen with the queued snapshot, and LLM configuration proposals preserve them without sending those prompts to the remote model.

A useful checkpoint is not necessarily the last one: look for subject/style fidelity **and** whether novel scenes still work. Increasing similarity to training images alone can indicate memorization. Tiny smoke runs below verify plumbing, not learning quality.

## Persistence and cancellation

Data lives under `/srv/ssd/lab/training/` on the test host:

- `datasets/<id>`: independently owned source images/captions; gallery pruning does not touch them.
- `snapshots/<id>`: immutable queued training inputs.
- `runs/<job>`: private dataset/cache, trainer configuration/log and immutable matched adapter/optimizer checkpoints, outside disposable job work.
- `loras/<id>.safetensors` and `.json`: managed final adapters, with SHA-256, base/config, source snapshot and job association. These are not gallery media.

**Free GPU** gives training a bounded cancellation window before stopping the container and retaining the last completed checkpoint. The queue remains paused until explicitly resumed. Explicit **Resume** on a finished interrupted run validates and copies checkpoint state into a new job without modifying the old run. This restores step, weights and optimizer, **not bit-exact RNG/data-loader replay**. Ordinary **Run again** starts fresh from the same snapshot/settings. Checkpoints are retained without automatic pruning; small save intervals and large ranks can consume substantial disk.

## Provision the offline metadata bundle

Keep the exact existing [MOSS model files](moss-image.md#model-setup-on-the-test-host): the older `moss_image_{sft,base}_int8_convrot.safetensors`, `qwen3.5_9b_int8_convrot.safetensors` and FLUX.2 VAE. Do not rename newer `_convrot_attn` files into place or silently download full-precision replacements.

Training additionally requires these **metadata/tokenizer files only** beneath `/srv/ssd/lab/models/moss-training/`:

| Destination | Repository / immutable revision | Bytes | SHA-256 |
|---|---|---:|---|
| `tokenizer/tokenizer.json` | `OpenMOSS-Team/MOSS-Image-SFT` / `f972bd4b4b9e3852133cc5da954d87bc32cd8fb9` | 19989325 | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `tokenizer/tokenizer_config.json` | same | 1123 | `bee8eba30f0eb4af73c0fe2cd06d0f89b657d7819941c438157ec42f7c80ea87` |
| `tokenizer/chat_template.jinja` | same | 7756 | `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` |
| `qwen/config.json` | `Qwen/Qwen3.5-9B` / `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 3126 | `d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05` |

Download only these allowlisted files with `huggingface_hub.hf_hub_download` at the revisions above. Copy Qwen's root `config.json` into `qwen/config.json`. Create `manifest.json` with `sources.tokenizer` / `sources.qwen` objects containing `repo` and `revision`, plus `files` mapping the four relative destination paths to the SHA-256 values above. See [the worker contract](../workers/moss-train/README.md) for its exact shape. The adapter redirects upstream metadata lookups to this verified local bundle, so an HF cache layout is not required. Runtime enforces Hub/Transformers offline mode before imports; there are no startup downloads or hub publishing.

## Build and verify

`deploy/build-worker.sh moss-train` builds an independent CUDA13 image, not a ComfyUI environment. The installer creates the training directories and mounts snapshots read-only, persistent runs read-write, and managed LoRAs read-only for MOSS inference. Never bind a user's arbitrary directory from a request. The worker has its own local port and uses the same FIFO scheduler as generation.

```sh
scripts/test-all.sh
(cd frontend && npm run build)
(cd backend && go vet ./... && go build ./cmd/labd)
deploy/install.sh update
```

CPU suites cover config/data validation, immutable snapshots and artifacts, checkpoint supervision, managed inference graphs, LLM strict JSON and proposal-state transitions. They cannot establish CUDA dependency compatibility, old ConvRot backprop support, 24GB fit, or real inference reuse. Runtime acceptance must cover a scheduler-managed synthetic 512px training run, cancellation/resume, final artifact download and matching trained-LoRA generation without changing user jobs or resuming a paused queue.

The independent trainer image built on the test host and passed the real Toolkit/MOSS imports with Torch `2.13.0+cu130` and the RTX4090 driver. Image ID: `cce488c7acefd10f7f460a0051479e8acfc00f1abe95dfc5a28e6899e8210cc4`; the image retains `/opt/ai-toolkit/LAB_REQUIREMENTS.lock` (SHA-256 `7d0de2d3abe61a85f0349e4e6974b326997d535151979d7e5d087892f49ef911`). Upstream eager model imports initialize CUDA, so a CPU-only heavy-import check is insufficient; the manifest remains CPU-only. The runtime checks for the initial training/reuse feature below passed on this image; the checkpoint-preview image is recorded in its separate acceptance section.

## Live acceptance on the test host

Short synthetic runs tested training, cancellation, resumption and checkpoint reuse. These runs did not establish quality on a real dataset. See `/api/docs` for the API workflow.
