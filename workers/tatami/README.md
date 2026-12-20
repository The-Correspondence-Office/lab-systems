# Tatami material maps

Worker `tatami`, kind `tatami.material`. Supply one still texture in `image`. Use a flat, evenly lit view from above. Start with 1024 x 1024 pixels. The graph uses the input directly, without a resize step. Use dimensions divisible by 16 to avoid latent rounding.

Set `periodic: true` for a texture that already tiles. This wraps attention and VAE encoding and decoding on both axes. The default is `false` so unrelated edges do not mix.

The worker returns five images in this order:

1. `basecolor.png` (8-bit sRGB)
2. `normal.png` (8-bit RGB, normalized vectors)
3. `height.png` (16-bit grayscale, relative height)
4. `roughness.png` (8-bit grayscale)
5. `ao.png` (8-bit grayscale, ambient occlusion)

## Setup

From the repository root, with the Hugging Face `hf` CLI and the local `localhost/lab-worker-comfy:latest` base image:

```sh
workers/tatami/download.sh /srv/ssd/lab/models
deploy/build-worker.sh tatami
```

The download selects only the 12 safetensors files (29.8 GB) from [Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami). Keep the `diffusion_models`, `loras`, `embeddings` and `vae` subdirectories. The worker checks file sizes and native nodes before it accepts jobs. It does not download weights at runtime.

Catalogue settings: `gpu = true`, `mounts = ["/srv/ssd/lab/models:/opt/ComfyUI/models:ro"]`. No training or custom node mount is needed.

The shared ComfyUI v0.46.3 lacks `SeamlessTiling` and `SeamlessTilingVAE`. Only this image installs [ComfyUI v0.49.0](https://github.com/Comfy-Org/ComfyUI/tree/v0.49.0) and its requirements, with the base image's Torch constraints.

## Workflow and tests

The [upstream image-to-material graph](https://github.com/Comfy-Org/workflow_templates/blob/0805a5fd8701985515e2893b040d670e897ebdcd/templates/image_tatami_i2mat.json) uses Qwen Image Edit 2509 INT8 ConvRot with five independent Tatami LoRAs. Each uses image-to-image velocity, shift 1.73, no noise and one Euler step from sigma 0.5 to 0. No text encoder or extra Marigold LoRAs are needed.

Basecolor and roughness share the albedo VAE and conditioning. Height and AO share the depth log-stage2 VAE and depth conditioning. Normal uses the normals pair. Only basecolor, normal and height use Marigold post-processing. The other maps go directly from the decoder to grayscale PNG.

```sh
PYTHONPATH=workers/sdk:workers/comfy python3 -m unittest discover -s workers/tatami -v
```

These CPU tests use a fake ComfyUI client. For a GPU check, submit a 1024 x 1024 tileable image with `{"periodic":true}`. Check the file order and bit depths above and inspect each map repeated in a 2 x 2 grid.
