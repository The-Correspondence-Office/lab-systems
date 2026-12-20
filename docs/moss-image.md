# MOSS Image

The lab's `moss.t2i` kind runs **MOSS Image SFT** by default, with four optional [turbo LoRA profiles](https://civitai.red/models/3006599/moss-image-turbo-loras?modelVersionId=3414934), Moody MOSS Mix and Kromoss checkpoints, and three style LoRAs. Standard SFT uses the official Comfy-Org INT8 ConvRot diffusion model and Qwen3.5 9B text encoder, plus the FLUX.2 VAE. The Base turbo profiles use the matching Base checkpoint instead. Weights stay outside Git and the container image.

## Tileable textures

In Create, select MOSS Image and enable **Tileable** under Advanced. Describe the surface and lighting. For example: "Dense green grass, overhead photograph, even diffuse daylight, uniform scale, blades in sharp focus." Check the result in the 3×3 preview.

Both passes use the same model, adapters and prompt. The second pass repairs the joins before decoding. This takes about twice the sampling time. `tile_axes` selects both directions (`xy`), left/right (`x`) or top/bottom (`y`). `seam_percent` sets the total band width as a percentage of each dimension, rounded to latent cells. `repair_strength` sets denoising strength. Try less than 1 to retain more original detail.

## Model setup on the test host

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), then download these three files into the existing shared models folder:

```bash
models=/srv/ssd/lab/models
hf download Comfy-Org/MOSS-Image \
  diffusion_models/moss_image_sft_int8_convrot.safetensors \
  text_encoders/qwen3.5_9b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --revision 24147db865fcdc207270f844777587223fed8d6e \
  --local-dir "$models"
```

Allow about **15.5 GB** of disk space for the weights. These are the ComfyUI-format files, not the original Diffusers model directories. The worker checks exact file sizes to reject missing/partial downloads; use the SHA-256 values below to verify integrity if needed.

| Path under `models/` | Bytes | SHA-256 |
|---|---:|---|
| `diffusion_models/moss_image_sft_int8_convrot.safetensors` | 5413698958 | `b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f` |
| `diffusion_models/moss_image_base_int8_convrot.safetensors` (optional) | 5413698958 | `f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f` |
| `text_encoders/qwen3.5_9b_int8_convrot.safetensors` | 9748121532 | `32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a` |
| `vae/flux2-vae.safetensors` | 336211292 | `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3` |

The upstream weights and inference code use Apache-2.0. Keep the upstream license notices when redistributing weights; the lab downloads them separately rather than vendoring them.

## Optional turbo assets

With model selection set to **Auto**, install only the profiles you need. The SFT checkpoint is used for standard, `sft-4step`, and `sft-8step`; `base-8step` and `dmd2-8step` select **Base**, not SFT. The explicit Kromoss checkpoint selection also supports `dmd2-8step` (see below). Download Base from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) at revision `24147db865fcdc207270f844777587223fed8d6e` into `models/diffusion_models/moss_image_base_int8_convrot.safetensors`. It is 5413698958 bytes (SHA-256 in the table above).

The following are **full-precision LoRAs**, placed under `models/loras/`; do not use quantized or alternative `lora_latest` weights. The SFT 4-step v2 and Kromoss DMD2 files match the linked Civitai versions by SHA-256; the other two correspond to the SFT/Base 8-step variants. All four variants are offered in the [Apache-2.0 Civitai release](https://civitai.red/models/3006599/moss-image-turbo-loras?modelVersionId=3414934).

| Profile / destination under `models/loras/` | Source repository / revision / source filename | Bytes | SHA-256 |
|---|---|---:|---|
| `sft-4step` · `moss/moss_image_sft_4step_v2.0.safetensors` | [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) · `2ded95c37a029360245926fe72e475e30039bbfb` · `moss_image_sft_4step_v2.0.safetensors` | 1189176752 | `154c7f1455c3bf9925945c2f1ea2e4f09d0d0c67256081384a094b2b585f913f` |
| `sft-8step` · `moss/MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors` | [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) · `f95df83b5e90ae91ea412434b3f9b7f1c8c6314f` · `lora.safetensors` | 1189176800 | `4abb14e39c1a59018907581e609f43616ec6810126144ec2b1d2e6f8969628fe` |
| `base-8step` · `moss/MOSS_Image_Base_8_steps_dmd_v0.1.safetensors` | [lodestones/MOSS-Image-Base-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-Base-8-steps-dmd) · `da05cb3b52899179e2bb5f7efe1058fefcbae21b` · `lora.safetensors` | 1189176800 | `f0e6cd07f222dfaea798afe3b796e2c2995cadfd44ad56e02ca616f0467aec28` |
| `dmd2-8step` · `moss/lodestones-8-steps-dmd2-lora.safetensors` | [lodestones/Kromoss](https://huggingface.co/lodestones/Kromoss) · `7f9bb7b06d7b6c27d294b0bab5a2b3056c379279` · `8-steps-dmd2-lora.safetensors` | 1189176800 | `7683fe1fb51f73f5d690f24dd6b7f46f31ab9a9873729a854ac5c9a420ffe6f2` |

Example: `hf download lodestones/Kromoss 8-steps-dmd2-lora.safetensors --revision 7f9bb7b06d7b6c27d294b0bab5a2b3056c379279 --local-dir /tmp/moss-kromoss` and copy the file to `$models/loras/moss/lodestones-8-steps-dmd2-lora.safetensors`. Repeat for desired profiles using the table's revisions and filenames; verify SHA-256. Standard availability requires only the original three files. A selected turbo job checks its matching checkpoint, LoRA and shared encoder/VAE by exact byte size, and rejects partial downloads.

## Optional checkpoints and style LoRAs

The exact requested Civitai versions are used, not similarly named Krea/Qwen/Flux assets or Moody's earlier Alpha Turbo. Place checkpoints in `models/diffusion_models/` and styles in `models/loras/moss/`. All use the existing MOSS text encoder and VAE.

| Selection / filename | Exact version | Bytes | SHA-256 |
|---|---|---:|---|
| Moody MOSS Mix V1 · `Moody-Moss-Mix-V1-25STEPS-CFG3_00001__clean-int8_convrot.safetensors` | [3414956](https://civitai.red/models/3007871/moody-moss-mix-free-download?modelVersionId=3414956), file 3307706 | 5088901904 | `68bc68c1c30ed7c222d721493629b2a42ec31893071aa395549001149b6fdfcf` |
| Kromoss V1 · `kromoss_int8_convrot.safetensors` | [3414974](https://civitai.red/models/3009368/kromoss?modelVersionId=3414974), file 3307736 | 5413725960 | `a01d53e5e9d43e43129aa5c0ebe8255c2014d1389624c612a023d7f32e40fe92` |
| Lenovo UltraReal · `lenovo_moss.safetensors` | [3410543](https://civitai.red/models/1662740/lenovo-ultrareal?modelVersionId=3410543), file 3302604 | 64527960 | `f28ab12e33e60146c8740a86730385cf5ba488e9f6eda50b14383d6ddbf300fb` |
| NiceGirls UltraReal V2 · `nicegirls_v2_moss.safetensors` | [3410486](https://civitai.red/models/1862761/nicegirls-ultrareal?modelVersionId=3410486), file 3302540 | 64527976 | `544264014d2712bc812c78920ae8480c8bfa0826736309d6b428ecce55783b5c` |
| 2000s Analog Core · `hi8_v2_moss.safetensors` | [3415542](https://civitai.red/models/1134895/2000s-analog-core?modelVersionId=3415542), file 3308408 | 64527960 | `70c810d467a240de6f099ad98e8a1c42b0c7094dfc7964d7c0ffd1c7147a39b7` |

Download a specific file using the Civitai page's download link (`/api/download/models/<version>?fileId=<file>`); verify SHA-256 before renaming a `.part` download into place. Moody requires a Civitai-authenticated download, as does its [paired 25-step workflow](https://civitai.red/models/3007984/moody-moss-minimal-workflow?modelVersionId=3414985). The authenticated workflow has now been inspected: version **3414985**, file **3307770**, SHA-256 `59f3b22e25f20d74277411573a944d43c62fab0bf63d692ee9945880ad34dc0f`. Its active core uses **25 steps / CFG 3 / ER SDE / simple**, a negative `CLIPTextEncode`, **no SLG**, and no extra `ModelSamplingSD3`. Its LoRA node is bypassed (mode 4). Moody remains restricted to the standard profile; it is not the older baked-in Turbo variant.

The lab uses the exact requested **INT8 ConvRot** alternative above; the author's example loads **FP8**. The author's `KSamplerAdvanced` runs from step 0 to step 25 of 25, translated here to a full-pass `KSampler` with **denoise 1**. The lab retains native **128-channel `EmptyFlux2LatentImage`**, the native MOSS text encoder/FLUX.2 VAE, and default attention. It does not copy the workflow's four-channel `EmptyLatentImage`, attention override, UI/custom-node helpers, resource annotations, seed helpers or author-specific saving. This matches the inspected core sampling settings, **not a bit-exact reproduction of the full author workflow**. Neither the workflow JSON nor weights are vendored.

Kromoss supports standard **50 steps / CFG 3**, or **8 steps / CFG 1** with the existing `dmd2-8step` adapter. Its [upstream README](https://huggingface.co/lodestones/Kromoss) explicitly documents that adapter's transfer to Kromoss. Other turbo/checkpoint pairings are not offered. The requested Civitai Kromoss file differs in hash and size from the earlier Hugging Face revision used for the DMD2 adapter; do not substitute that revision's checkpoint and expect the size check to pass.

Style strengths default to **Lenovo 0.7**, **NiceGirls 0.6**, **Analog Core 0.7**, using the exact MOSS versions' suggested strengths. Each is adjustable from 0–3; 0 is off. Styles can be stacked in selection order before the turbo adapter or standard guidance, or directly into Moody's sampler without SLG. Lenovo automatically adds **`l3n0v0`**, and Analog Core adds the model card's recommended **`v8s`**; existing trigger text is not duplicated (case-insensitive). NiceGirls has no required trigger. The saved effective prompt includes these additions. Analog's MOSS version lists no trained words, but its shared card explicitly recommends `v8s`; warnings/settings for other architectures on that card are not assumed to apply to MOSS.

These optional assets do not disable the default generator when absent. A selected job validates only its resolved checkpoint, shared encoder/VAE and active adapters by exact size. Licenses differ: Moody's Civitai card restricts derivatives and commercial uses; Kromoss upstream is Apache-2.0, while its Civitai permissions differ. The style cards also carry their own permissions. Consult the linked exact releases before redistribution or commercial use; the lab does not relicense or redistribute weights.

## Build and deploy

The installer builds the ComfyUI base first. See [setup limits](setup.md#limits).

For an existing installation with MOSS already configured, rebuild just its worker on the test host:

```bash
cd ~/lab-systems
deploy/build-worker.sh moss
```

MOSS needs native ComfyUI support introduced in `e087d8f6cb7c6cdb11b59dc7c9bf17c79f8d877d`. It runs on the shared ComfyUI base (`workers/comfy/Containerfile`), which is newer. No MOSS plugin or custom nodes mount is required. The installer builds the shared ComfyUI image from a public NVIDIA CUDA base.

## Generate

Choose **MOSS Image · text to image** in the lab. The manifest supplies the UI controls and API validation automatically; no separate frontend/backend registration is needed.

- **Prompt:** English natural language, booru-style tags, or a MOSS layout JSON pasted as plain text. Quote the exact text to render and use line breaks to control grouping. MOSS supports up to 4096 tokens; the lab's 16000-character request limit is not a token counter, so keep prompts within the upstream token limit.
- **Model:** `auto` preserves each profile's original SFT/Base pairing; explicit `base` uses Base with Standard only; optional mixes are `moody-moss-v1` and `kromoss-v1`. Older jobs without a model use `auto`.
- **Profile:** `standard` by default (also the behavior for older jobs without a profile). Turbo choices: `sft-4step`, `sft-8step`, `base-8step`, `dmd2-8step`. Moody supports standard only; Kromoss supports standard or DMD2.
- **LoRAs:** Lenovo UltraReal, NiceGirls UltraReal and 2000s Analog Core, with per-style strengths and automatic required triggers. Older jobs without `loras` use none.
- **Trained LoRAs:** explicitly select managed adapters from native Training. Auto/Standard accepts SFT, Base/Standard accepts Base; required triggers are automatic. Turbo/mixed-checkpoint pairings are rejected.
- **Negative prompt:** usable with standard; turbo requires empty text (CFG 1 has no negative branch).
- **Dimensions:** presets at approximately **0.5, 1 and 2 MP** for **1:1, 4:3, 3:4, 3:2, 2:3, 16:9 and 9:16**. Width and height remain manually editable: 512–2048 on each side, in multiples of 16; default 1024 × 1024. Around 1–2 megapixels is recommended. For layout JSON, its coordinates must match the generation dimensions.
- **Steps:** standard Auto/SFT and Kromoss default to 50; Moody defaults to 25 in the UI, editable from 1–100. Turbo `sft-4step` defaults to 4, adjustable 4–8 (try 6–8 above 1024 × 1024); `sft-8step` is fixed at 8; Base 8-step and DMD2 default to 8, adjustable 4–8.
- **CFG:** standard 3 by default, editable from 0–20 (try 3–6 for shorter prompts); all turbo profiles require 1.
- **Seed:** `-1` picks a new seed; the lab saves the resolved seed for reuse. Count queues separate jobs through the usual lab controls.

Standard **Auto/SFT and Kromoss sampling is unchanged**: **Euler / sgm_uniform**, native **shift 5 (multiplier 1)**, with negative-branch skipping at layer 22 over the full sampling interval. Selected **Moody** instead uses **ER SDE / simple**, the same native shift, and **no skip-layer guidance**; its model flows directly from the checkpoint or ordered active style chain into the sampler. Turbo remains a single model-only LoRA at strength 1, **Euler / simple**, native shift 5 and CFG 1, without skip-layer guidance. `sft-8step` uses the Civitai LoRA-only compatibility route: its [upstream README](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) also recommends loading the LoRA directly at strength 1 in ComfyUI, but describes a distinct data-space sampler for full reproduction; this mode is **not** that exact data-space inference. Do **not** copy the plugin workflow's `ModelSamplingSD3` node into a native workflow: it uses a different timestep multiplier.

API clients must explicitly request Moody's recommendation with `{"prompt":"a portrait","model":"moody-moss-v1","steps":25,"cfg":3}`; omitting `steps` keeps the backwards-compatible top-level default of 50. API clients setting a turbo profile must explicitly supply compatible steps and CFG 1 (the backend applies only top-level schema defaults, which remain 50/3 for backwards compatibility); for example, `{"prompt":"a poster","profile":"sft-4step","steps":4,"cfg":1,"negative_prompt":""}`. The UI updates steps/CFG and clears the negative prompt on profile switches via the manifest's `allOf` rules. Progress, cancellation, worker switching and idle GPU release use the shared ComfyUI helper and lab scheduler.

This integration is **text to image only**: no reference images, image editing or control adapters. Besides the fixed turbo/style catalog, [native MOSS training](moss-training.md) adds managed, checksummed SFT/Base LoRAs with explicit selection and matching non-turbo checkpoint validation. Arbitrary uploaded LoRAs are not supported. MOSS outputs can still be sent to Qwen editing or H3 video through the gallery's existing “Use as input” actions.

## Enhance prompt

**Enhance prompt** uses the existing remote OpenAI-compatible model configured in Settings. It is manual: review/edit the result, use **Undo** to restore the original, and queue generation separately. It does not change model, LoRAs, dimensions or sampling settings, and does not upload reference images for MOSS.

The guidance adapts the [official OpenMOSS enhancer skill](https://github.com/OpenMOSS/MOSS-Image/tree/52b87fca23acedc399d062d593bec388aee9926a/skills/moss-image-prompt-enhancer), pinned locally with Apache-2.0 attribution. Ordinary scene requests become plain caption prompts; posters, precise text placement and controlled layouts can become compact MOSS layout JSON. The remote model drafts top-left absolute pixel boxes; a local Go compiler validates the schema and converts coordinates deterministically to the model's centered `abs_centralized` / `yxyx` format. No upstream shell/filesystem agent or Python compiler is executed.

Existing absolute or compiled layout prompts can be enhanced again: the server restores absolute draft coordinates before sending them to the LLM. Layout width/height must match the current generation dimensions (default 1024 × 1024); explicit mismatches fail instead of silently rescaling. Keep the same dimensions when using a compiled layout, which omits width/height. Exact text and line breaks are preserved by compilation; review the LLM's wording as usual. Selected styles insert required triggers into `summary.caption` rather than corrupting layout JSON with a text prefix.

The final caption or compiled layout is limited to **16000 Unicode characters**, not 16000 bytes or the length of its escaped draft. MOSS's separate **4096-token** model limit still applies; the enhancer does not run a tokenizer. Invalid remote drafts fail without replacing the current prompt. Other generators retain their own rules and plain-text response protocol.

## Verification

```bash
scripts/test-all.sh
(cd frontend && npm run build)
(cd backend && go build ./cmd/labd)
```

The MOSS tests build workflows without GPU dependencies, check required asset sizes, and load the actual Python manifest in backend validation and frontend form tests. They do not prove CUDA inference or VRAM fit. After deployment, run one 1024 × 1024 generation, check progress and the saved image, and switch to an existing generator to verify on-host operation.

## Sources

- [OpenMOSS repository and release guidance](https://github.com/OpenMOSS/MOSS-Image)
- [OpenMOSS user guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md)
- [Native ComfyUI support and plugin migration notes](https://github.com/OpenMOSS/MOSS-Image/blob/main/comfyui/README.md)
- [Comfy-Org repackaged models](https://huggingface.co/Comfy-Org/MOSS-Image)
