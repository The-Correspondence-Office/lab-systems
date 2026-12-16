# FLUX.3 Klein base LoRA training

`worker/image=flux3-train`, `kind=flux3.train`, `base=flux3`. Trains on the
undistilled Klein base; use the LoRAs with the distilled Klein in `workers/flux3`.
Same shared lifecycle as `krea-train` (MOSS hooks, frozen runtime, no downloads).

## Weights

From [black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)
at `09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51` (gated, FLUX Kommunity License), under `/models`:

| path | bytes | SHA-256 |
|---|---:|---|
| `diffusion_models/flux3-image-klein-base-int8-convrot.safetensors` | 5807427339 | `8949ecfc1bf3871b08be02cf43ec7276a4914e1a86eade6b5eb8f4204426bc92` |
| `text_encoders/qwen3vl_4b_int8_convrot.safetensors` | 4858559240 | `32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c` |
| `vae/flux2-vae.safetensors` | 336211292 | `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3` |

Availability checks sizes; run preparation checks the full hashes.

## Offline bundle

`/models/flux3-training/manifest.json` has exactly the content of
[`manifest.example.json`](manifest.example.json): the Qwen3-VL-4B-Instruct config,
tokenizer and processor files from `Qwen/Qwen3-VL-4B-Instruct@ebb281ec`
(byte-identical to `text_encoder/` in the gated base package) plus three license
files. Sizes and hashes of the eight metadata files are fixed in code.

The base package `config.json` is not needed: Toolkit then uses its canonical
Klein layout, and the strict import of the pinned DiT checks it.

## Toolkit adapter

Pinned Toolkit `14f8f950`, arch `flux3`. `flux3_model.py` overrides only:

- `_load_package_config` returns `None` (no hub lookup).
- `_load_text_encoder` loads the TE file with config and processor from the bundle.
  The int8 ConvRot embedding needs one fix: upstream copies it into the tied
  `lm_head` as an int8 tensor and the strict load fails. We tie `lm_head` to the
  imported bf16 table instead.

The DiT path goes straight to the file (no ComfyUI-name resolution), the VAE
comes from `model_kwargs.ae_path`. Both DiT and TE ship int8 ConvRot, so
`qtype`/`qtype_te` are `convrot8` and nothing is requantized. Timesteps use
Toolkit's FLUX.3 default `shift` (static shift 6.93).

Saved LoRA keys: `diffusion_model.<block>.<q_proj|k_proj|v_proj|mlp_in|attn_out|mlp_out>.lora_A/B.weight`
for the blocks only. ComfyUI 0.46.3 maps `q/k/v_proj` onto the fused `qkv` of the
int8 files.

## Previews

Cached prompt and negative embeddings, encoded before the TE unloads. The negative
is re-encoded at the prompt's 80-token pad window, as upstream does with a loaded TE.
Defaults come from the shared `PREVIEW_DEFAULTS` table; BFL's base settings are
50 steps, guidance 3.5 (direct CFG, no offset).

## Tests

```sh
cd workers/flux3-train && PYTHONPATH=.:../moss-train:../sdk python3 -m unittest discover
```
