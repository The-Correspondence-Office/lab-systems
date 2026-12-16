# Z-Image Turbo LoRA training

`worker/image=zimage-train`, `kind=zimage.train`, `base=zimage`. Trains a LoRA for
Z-Image Turbo through Ostris's de-distill training adapter (v2). The lifecycle
(snapshots, checkpoints, resume, previews, supervision) is the shared MOSS one;
this directory adds only the contract, two local loaders and prompt validation.

## How the adapter works

Toolkit arch `zimage` (pinned ai-toolkit `14f8f950`) merges the adapter into the
bf16 Turbo weights, then quantizes the transformer to `convrot8`. Training sees
the de-distilled model. Previews switch the adapter on with multiplier -1, so
they show Turbo + the trained LoRA. The exported LoRA is for plain Turbo.

Config: `quantize=true`, `qtype=convrot8`, `quantize_te=false` (bf16 embeddings,
cached once, encoder then unloaded), `low_vram=true`, `timestep_type=weighted`
(upstream `zimage:turbo` default). Previews default to 8 steps and Toolkit CFG 1
(no CFG), like the generation worker.

Saved keys use the Comfy prefix, for example
`diffusion_model.layers.0.attention.to_q.lora_A.weight` (PEFT `lora_A`/`lora_B`,
no alpha: the Toolkit forces alpha = rank for this arch, so `alpha` has no effect).
ComfyUI maps these onto the fused `qkv` weights of its Z-Image model.

## Weights (read-only under `/models`)

| path | bytes | SHA-256 |
|---|---:|---|
| `diffusion_models/z_image_turbo_bf16.safetensors` | 12309866400 | `2407613050b809ffdff18a4ac99af83ea6b95443ecebdf80e064a79c825574a6` |
| `text_encoders/qwen_3_4b.safetensors` | 8044982048 | `6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a` |
| `vae/ae.safetensors` | 335304388 | `afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38` |
| `loras/zimage-training/zimage_turbo_training_adapter_v2.safetensors` | 340194488 | `20a541d3e016ab8de0da076321b48b6cd9b3ffd072d9df830a068220ab2265f6` |

The first three come from `Comfy-Org/Z-Image-Turbo` `split_files/`, the adapter
from `ostris/zimage_turbo_training_adapter`. Availability checks compare sizes;
run preparation hashes all four.

## Offline bundle

`/models/zimage-training/manifest.json` has exactly `sources` and `files`, like
[`manifest.example.json`](manifest.example.json). The seven metadata files are
pinned in code; the three license files (model cards that declare apache-2.0,
the repos have no LICENSE file) are checksummed from the manifest.

```text
transformer/config.json  text_encoder/config.json  vae/config.json
tokenizer/{tokenizer.json,tokenizer_config.json,vocab.json,merges.txt}
licenses/{z-image-turbo,comfy-z-image-turbo,zimage-training-adapter}-README.md
```

Metadata comes from `Tongyi-MAI/Z-Image-Turbo` at `f332072a`, fetched with
`https://huggingface.co/<repo>/resolve/<revision>/<path>`.

`extras_name_or_path` points at the bundle. Upstream then reads the transformer
config and tokenizer from it. `zimage_model.py` replaces two loaders, because we
have Comfy single files and not diffusers folders:

- Text encoder: `qwen_3_4b.safetensors` with `text_encoder/config.json`; the tied
  `lm_head` the file omits is set to `embed_tokens`.
- VAE: Flux `ae.safetensors` keys go through diffusers
  `convert_ldm_vae_checkpoint`, then a strict load into `vae/config.json`.

Discovery is limited to `ZImageModel`. Offline flags are set before any heavy import.

## Tests

```sh
cd workers/zimage-train && PYTHONPATH=.:../moss-train:../sdk python3 -m unittest discover
```

Build: `deploy/build-worker.sh zimage-train` (context `workers/`).
