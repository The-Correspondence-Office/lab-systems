# FLUX.3 Image Klein Distilled INT8

This worker runs native ComfyUI nodes. It needs no custom nodes or hosted API.

- `flux3.t2i`: prompt to one image. The canvas defaults to 1024 × 1024. Width and height must be multiples of 16, from 256 to 2048.
- `flux3.edit`: prompt plus 1–4 ordered images in `images`. In the prompt, use `<ref_image_0>` for the first image, `<ref_image_1>` for the second, and so on. Describe the result you want. The node scales each reference to about 1 MP, and the first resized reference sets the output canvas. Four is a worker limit, not a ComfyUI node limit.
- Both use Euler / simple, CFG 1, denoise 1, and 4–16 steps (default 16). No masks, bounding boxes, or spatial editor.

The graph uses the direct-prompt path from the [ComfyUI guide](https://docs.comfy.org/tutorials/flux/flux-3-klein) and the upstream distilled [text-to-image](https://github.com/Comfy-Org/workflow_templates/blob/85984c2b1ee8c0aa39179bf122a7d01fa1b21c09/templates/image_flux3_klein_distilled_t2i.json) and [edit](https://github.com/Comfy-Org/workflow_templates/blob/85984c2b1ee8c0aa39179bf122a7d01fa1b21c09/templates/image_flux3_klein_distilled_image_edit.json) templates. Text-to-image uses the sampler settings exposed by the outer subgraph, not the inner saved widget values. Edit sends the same ordered references to the positive and zeroed negative conditioning through `ReferenceMultiLatent`. No layout boxes means `Flux3LayoutPrompt` would return the prompt unchanged. The optional Qwen3.5 9B prompt upsampler is omitted from both graphs. Do not install `qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors` for this worker.

## Models

Put these exact files from the gated [Black Forest Labs repository](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) under `/opt/ComfyUI/models` (or the model directory configured in ComfyUI and `MODELS_DIR`). The operator must arrange access under the FLUX Kommunity License. The worker does not fetch models. Availability checks the file sizes from the public repository metadata:

| Path relative to the models directory | Bytes |
| --- | ---: |
| `diffusion_models/flux3-image-klein-int8-convrot.safetensors` | 5,827,874,779 |
| `text_encoders/qwen3vl_4b_int8_convrot.safetensors` | 4,858,559,240 |
| `vae/flux2-vae.safetensors` | 336,211,292 |

## Separate base

Use ComfyUI stable `v0.41.1`, commit `45bf90d1c91eecd782643346dcfb73cb0017667f`. This tag has the native FLUX.3 model and loader, `ReferenceMultiLatent`, and the INT8 ConvRot support. Its requirements pin `comfy-kitchen==0.2.37`, which has a CUDA INT8 path for Ada. This is a source check, not a run on an RTX 4090. Start with a 1024 × 1024 text-to-image job and a one-reference edit when testing on the 4090.

This worker requires the local ComfyUI base. See [setup limits](../../docs/setup.md#limits). The weights are gated, so install them by hand in the models folder before the first job. To build only this image on the host, run `deploy/build-worker.sh flux3`.

## CPU tests

```sh
PYTHONPATH=workers/sdk:workers/comfy python3 -m unittest discover -s workers/flux3 -v
```

The tests use a fake ComfyUI client and sparse files. They check the worker contract, API graph wiring, model availability, input order, seed, and staging cleanup. They do not load models or run inference.
