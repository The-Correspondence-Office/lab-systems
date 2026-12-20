# MiniMax-H3-Image (pruned INT8)

This worker runs native ComfyUI nodes. The worker image includes the Lab tiling node. No hosted API is needed.

- `h3image.t2i`: prompt to one image. Width and height are multiples of 32 from 512 to 6272, at most 20 MP together. The default is 2048 × 2048 (4 MP); the form offers each aspect at 4 MP and at 16 MP. The model card gives 4 MP to 20 MP as the working range and 16 MP as the best area.
- `h3image.edit`: prompt plus 1–8 ordered images in `images`. In the prompt, use `<Picture 1>` for the first image, `<Picture 2>` for the second, and so on. The first picture is the one to edit and sets the aspect ratio; `megapixels` (1–16, default 4) sets the output area. The model takes up to 16 references; eight is a worker limit.
- Both use Euler / simple, 6 steps, CFG 1, denoise 1. The checkpoint is distilled to exactly this, so there is no steps parameter and no negative prompt.

The graphs follow the upstream [text-to-image](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_t2i.json) and [edit](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_edit.json) templates from the [ComfyUI guide](https://docs.comfy.org/tutorials/image/minimax/minimax-h3-image), without the prompt expander node: the prompt reaches the model as typed. The model expects a detailed English description of the whole image, so short prompts give weaker results. For that, the form has the Enhance button: labd sends the prompt to the configured LLM with the official MiniMax-H3-Image-PE instructions (`backend/internal/enhancer/rules/README.md`) and the user reviews the result. The canvas stays as set; the expander does not pick the aspect ratio.

For `h3image.t2i`, set `tileable: true` to repair seams in a second pass with the same prompt. Use `tile_axes` (`xy`, `x` or `y`) and `seam_percent` (default 12.5). H3 uses fixed denoise 1 for both passes. Leave space for wrapped borders below the size limits. Start at 2048 × 2048.

## Models

Put these files under `/opt/ComfyUI/models` (the models folder on the host). The worker does not fetch models. Availability checks the exact file sizes.

| Path relative to the models directory | Bytes | Source |
| --- | ---: | --- |
| `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` | 20,979,314,802 | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) |
| `vae/minimax_h3_image_vae_fp16.safetensors` | 1,168,505,312 | same |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15,687,142,551 | same; already installed for the H3 video worker |

```sh
hf download Comfy-Org/MiniMax-H3-Image diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  vae/minimax_h3_image_vae_fp16.safetensors --local-dir /srv/ssd/lab/models
```

The upstream templates use the INT8 text encoder (27 GB). This worker uses the NVFP4 file from the same repository because it is on the host already and fits the 24 GB card better.

The weights are under the MiniMax-H3-Image Community License.

## Separate base

`deploy/build-worker.sh h3image` builds its own base image from ComfyUI `v0.45.6`, commit `45eb6e6f954a532760b2226873a8c1a131043abd`. Native support for the model came with 0.45.0; the shared base for Qwen, H3 video and Krea stays on its older pin.

## CPU tests

```sh
PYTHONPATH=workers/sdk:workers/comfy python3 -m unittest discover -s workers/h3image -v
```

The tests use a fake ComfyUI client and sparse files. They check the worker contract, the graph wiring, model availability, input order and seed. They do not load models or run inference.
