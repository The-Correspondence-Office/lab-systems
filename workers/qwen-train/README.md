# Qwen-Image 2.1 LoRA training

`worker/image=qwen-train`, `kind=qwen.train`, `base=qwen2`. Trains a LoRA on the
official Qwen-Image 2.1 base (not Turbo) with the pinned AI Toolkit arch
`qwen_image_2`. Text-to-image only: no control images, no turbo training adapter.
Lifecycle, checkpoints, previews, resume and cancellation are the shared MOSS code;
see [krea-train](../krea-train/README.md) for how that works.

## Weights

The same Comfy-Org files the `qwen` generation worker uses
(`Comfy-Org/Qwen-Image-2.1` at `9a44dbdb47cefd046be9c0a13476192f34c8db8e`):

| `/models/` path | bytes | SHA-256 |
|---|---:|---|
| `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` | 7256783064 | `cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d` |
| `text_encoders/qwen3vl_8b_int8_convrot.safetensors` | 9350798360 | `8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f` |
| `vae/qwen_image_2.1_vae_bf16.safetensors` | 675509688 | `bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9` |

Availability checks compare sizes; run preparation hashes the full files.

## Offline bundle

`/models/qwen2-training/` holds the small files from `Qwen/Qwen-Image-2.1` at
`d26bb61231c349cf6b7896fa83353113880e1ba3`, at the same paths as in that repo, plus
its license. [`manifest.example.json`](manifest.example.json) is the exact
`manifest.json`. To provision it, download each listed path from
`https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/<revision>/<path>`
(`licenses/qwen-image-2.1-LICENSE` is `LICENSE`) and copy the example next to them.
The license is the Qwen Research License (non-commercial).

## Loader

`qwen_model.py` replaces only `QwenImage2Model.load_model`. Upstream falls back to
the hub repo for configs and loads the text encoder and VAE from it; here each
Comfy file loads as a single file with its config from the bundle, through the
same upstream component classes (key conversion and int8 import unchanged).
`qtype`/`qtype_te` `convrot8` match the shipped int8 files, so nothing is requantized.
Previews use one scheduler on the model's pipeline, so the Toolkit step hook can
cancel them per denoising step. Only this subclass is registered for discovery.

Previews default to the official 40 steps at CFG 1 (`qwen2` in `PREVIEW_DEFAULTS`).
Saved LoRA keys look like `diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight`.

## Tests

```sh
cd workers/qwen-train && PYTHONPATH=.:../moss-train:../sdk python3 -m unittest discover
```

The upstream drift test needs the pinned Toolkit at `AI_TOOLKIT_ROOT`.
