# Native Krea2 RAW LoRA training

`worker/image=krea-train`, `kind=krea.train`, `base=krea2`. This is native Krea2,
**not FLUX Krea**, and only the official RAW checkpoint. No Turbo backbone,
assistant adapter, arbitrary paths/configuration, hub upload, or runtime downloads.
The HTTP/manifest process is standard-library-only. Training and previews share
the resident RAW model in the existing training child / scheduler GPU lease.

## Offline provisioning contract

Provision `/models/krea2-training/manifest.json` using
[`manifest.example.json`](manifest.example.json). Replace the three license
placeholders with their actual positive byte sizes and SHA-256s. The manifest has
exactly `sources` and `files`; sources must equal the pinned repos/revisions in the
example. `files` must contain **exactly** these nine relative paths, each mapping
to `{"size": <bytes>, "sha256": "<64 lowercase hex>"}`:

```text
qwen3vl/config.json
qwen3vl/tokenizer.json
qwen3vl/tokenizer_config.json
qwen3vl/vocab.json
qwen3vl/merges.txt
qwen-image/vae/config.json
licenses/krea2-LICENSE
licenses/qwen3vl-LICENSE
licenses/qwen-image-LICENSE
```

The six metadata identities are fixed in code (not operator-selectable); license
contents are checksum-verified against the provisioned manifest and included in
resume identity. Review the supplied model licenses before use; presence/checksum
validation is not a legal-use determination. No symlinks or alternate/discovered
weights are accepted. Required weights, separately provisioned read-only:

| `/models/` path | bytes | SHA-256 |
|---|---:|---|
| `diffusion_models/krea2_raw_int8_convrot.safetensors` | 13492686496 | `5585a4a38c4bcfb6fde2d480a4aa6edf7f665721ebde56d30662c35a45f5fa5c` |
| `text_encoders/qwen3vl_4b_fp8_scaled.safetensors` | 5242467968 | `54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094` |
| `vae/qwen_image_vae.safetensors` | 253806246 | `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f` |

Run preparation checks full fixed weight hashes before starting the child, not
only filenames/lengths. HTTP availability/submission checks verify lengths and the
small metadata bundle without repeatedly streaming ~19 GB through the server. Assets,
metadata/license manifest, explicit loader `krea2-native-comfy-convrot-v1`, snapshot,
config and pinned Toolkit revision all enter the run fingerprint. MOSS's old
asset/fingerprint format and defaults are unchanged.

## Narrow runtime adapter

Pinned Toolkit: `14f8f95090689b585093e5aaf48bc1e2e0a67ea4`. The only native-model
overrides are local auxiliary loaders:

- Both Qwen tokenizers load from `qwen3vl/`. `Qwen3VLTextEncoder.load_model` gets
  the exact TE file, local `config_path`, and `subfolder=''`; upstream Comfy key
  conversion, tied `lm_head`, FP8 loading, and vision-tower removal are retained.
- The original Wan-format VAE keys (`conv1`, `conv2`, `decoder.head`, etc.) pass
  through pinned diffusers `convert_wan_vae_to_diffusers`, then strict key/shape
  assignment into `QwenImageVAE` constructed from local `qwen-image/vae/config.json`.
- Transformer loading is untouched: native unprefixed RAW tensors and prequantized
  int8 tensorwise ConvRot (groupsize 256), `qtype=convrot8`, without normalization,
  fabricated markers or re-quantization. TE `qtype_te=float8_e4m3fn` matches its
  shipped backend. Only the local subclass is registered for model discovery.
- Offline flags are forced before heavy child imports. The pinned upstream still
  has eager Python imports; restricting discovery does not claim to remove those.

Shared MOSS hooks retain supervision, matched immutable adapter/optimizer saves,
strict resume, atomic preview publication/copy, progress, and cancellation. Success
exports only `final.safetensors` with native base/assets in metadata. Explicit
resume copies a verified pair and previews without modifying the source. Resume
restores optimizer + completed step, **not bit-exact RNG/dataloader replay**.

Training defaults retain bounded public config: batch 1, bf16, LoRA alpha = rank
unless `alpha` is set, frozen TE, cached latents/embeddings, unloaded TE, gradient checkpointing,
AdamW/constant LR, **linear** timestep sampling. No MOSS `layers.22.` exclusion.
Native Toolkit interval saves/sampling are disabled in favor of the shared hooks.

## Preview semantics

At most four prompts / 100 saved checkpoints; baseline strength 0, published bf16
adapter strength 1. Prompts include the same trigger insertion as shared previews;
positive **and encoded empty negative** embeddings are cached before TE unload.
Validation uses the actual upstream prefix + prompt and separately tokenized
suffix, without truncation. The 512-token conditioning budget includes the suffix
and removes only the 34-token prefix; hidden taps remain `2,5,...,35`.

`preview_steps=0` means **52**, Toolkit guidance **4.5**, which native Krea subtracts
one from to get official CFG **3.5**. Previews use native Euler on the same resident
RAW transformer: `schedule_y1=.5`, `schedule_y2=1.15`, `schedule_min_res=256`,
`schedule_max_res=1280`; **`schedule_mu` is absent**, so mu at 512 square is `.58125`.
RNG, optimizer parameter identity/moments, live weights/gradients, modes, hooks and
adapter multiplier are preserved by the shared sampler. Cancellation is checked
per denoising step; incomplete sets never publish or undo a saved checkpoint.

## Frozen container

Build context is `workers/`, Containerfile `krea-train/Containerfile`.
`TRAIN_RUNTIME` defaults to the verified immutable base:

```text
localhost/lab-training-runtime@sha256:45109e191df4bedce943e6be325fa90e520a87343366fa28fa08d377e96cf798
```

Image ID: `5bad9447fbc6eb45e08d7a3806ed921a5d6697504a86b61304065a1a161e4799`.
This is the retention copy (`localhost/lab-training-runtime:20261024`) of the verified MOSS trainer image. `FROM` names it and not `lab-worker-moss-train`, because a new build of the MOSS trainer removes that digest from its repository.
An override must also be a digest-pinned promoted copy of this runtime. The build
checks Toolkit revision, torch `2.13.0+cu130`, and requirements-lock SHA-256
`7d0de2d3abe61a85f0349e4e6974b326997d535151979d7e5d087892f49ef911`.
No package installation or dependency resolution occurs. Existing upstream/license
files and installed environment are inherited. Local Podman digest resolution
and the image build have been verified; see the
[live acceptance evidence](../../docs/krea2-training.md#verified-on-the-test-host-rtx-4090).

## Tests and verification

From repo root:

```sh
PYTHONPATH=workers/moss-train:workers/sdk python3 -m unittest discover -s workers/moss-train
PYTHONPATH=workers/krea-train:workers/moss-train:workers/sdk python3 -m unittest discover -s workers/krea-train
```

CPU tests cover strict assets/config, torch-free manifest, native local loader
calls, exact upstream TE conversion/template/hidden taps, scheduler/CFG, shared
sampler state restoration/adapter roundtrip/cancellation, fake-child lifecycle,
resume/final-preview recovery, and container pin/no-install guards. CPU sampler
tests require optional torch/NumPy/safetensors; source-method tests require the
pinned checkout at `AI_TOOLKIT_ROOT` (default `/tmp/lab-ai-toolkit-upstream`). They
do not import the heavyweight Toolkit runtime or allocate real model weights.

Live verification on the test host also covered actual offline CPU component loading,
the image build, scheduler-managed 512px/rank 4 training with resident RAW
52-step previews, and named intermediate inference on official RAW/Turbo.
See [current acceptance evidence and remaining limits](../../docs/krea2-training.md#verified-on-the-test-host-rtx-4090).
Higher settings, peak VRAM, long-run quality and live cancellation/resume
benchmarks remain unmeasured; the synthetic run verifies integration, not quality.
