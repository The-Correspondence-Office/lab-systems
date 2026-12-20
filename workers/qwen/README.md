# Qwen Image 2.1 worker

## Make tileable (`qwen.tileable`)

The same controls work with `krea.tileable`, `moss.tileable` and `zimage.tileable`.

`POST /api/jobs` example with all defaults:

```json
{
  "kind": "qwen.tileable",
  "inputs": {"images": [{"item": 12}]},
  "params": {"axes": "xy", "width": 64, "feather": 16, "prompt": "", "strength": 1, "seed": -1}
}
```

Supply one image without a role. Each side must be 128 to 4096 pixels after
EXIF orientation. The job returns one PNG at that size. All six parameters
are optional. No other parameters are accepted.

- `axes`: `x` joins left and right, `y` joins top and bottom, `xy` joins both.
- `width`: even integer, 8 to 1024 pixels. Must be smaller than each selected
  dimension. Each edge gets half this width, including the feather.
- `feather`: integer, 0 to half the width. Fade the repair inside each band
  toward the unchanged area. Use 0 for a hard cut.
- `prompt`: describe the surface, not the repair. For example: "Red clay bricks, pale mortar, flat lighting."
- `strength`: number, 0 to 1. Opacity of the repair, not sampler denoise.
  At 0 the source pixels stay unchanged.
- `seed`: integer, -1 for random or 0 to 9223372036854775807 for a fixed seed.

The worker shifts each selected axis by half a tile and adds 64 pixels of
wrapped context on each side. It removes the pixels under the mask before VAE encoding.
The sampler starts with full noise in the masked region. It uses the surrounding
texture as context, without a visual mask or an edit reference. Qwen uses the
official checkpoint (RED if only RED is installed), 40 steps and CFG 1.

For `xy`, each arm of the cross reaches the opposite borders of the shifted
tile. The worker blends the generated overlaps at positions one tile apart
before it crops and reverses the shift. It composites only inside the bands.
Pixels outside the bands match the decoded, oriented 8-bit RGB or RGBA source
exactly. Alpha stays unchanged everywhere. The model determines how well the
texture continues across the join.

Run CPU tests from `workers/qwen` with Pillow installed:

```sh
PYTHONPATH=../sdk:../comfy python -m unittest discover
```
