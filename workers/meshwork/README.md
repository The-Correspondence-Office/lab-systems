# Mesh tools

CPU worker for `lab-mesh`. Uses glTF Transform and meshoptimizer (WASM).
No GPU, Blender, model weights or network access needed at runtime.

## Setup

From `workers/meshwork`, use Python 3.11+ and Node.js 24:

```sh
npm ci --ignore-scripts --no-audit --no-fund
export PYTHONPATH=../sdk
python3 -m unittest -v
python3 meshwork.py manifest
python3 meshwork.py serve 8000 /lab/work
```

Linux image, from the same directory (build context is `workers`):

```sh
podman build -f Containerfile -t meshwork ..
```

## Jobs

All kinds use form `meshwork`, one `mesh` input and GLB mesh outputs.
The worker never edits the input. For example, put the source at
`/lab/work/1/in/model.glb` and POST this JSON to the SDK `/jobs` endpoint:

```json
{"id":1,"kind":"meshwork.lod","inputs":{"mesh":[{"file":"in/model.glb"}]},"params":{"levels":3,"ratio":0.5}}
```

Read `GET /jobs/1` for progress, outputs and `meta`. The textured test grid
has 200 triangles. This job produced 100, 50 and 25 triangles in
`out/lod-1.glb` through `out/lod-3.glb`. All three kept the source PNG.

- `meshwork.inspect`: byte-for-byte copy with diagnostics.
- `meshwork.reduce`: keep `ratio` (default 0.5) or specify `target_faces`
  above zero for an approximate total triangle count.
- `meshwork.lod`: generate `levels` (1–5, default 3) independent files.
  Level n targets `ratio` raised to n, relative to the source.
- `meshwork.material`: set PBR `metallic` and `roughness` factors (0–1,
  -1 keeps the current value) and `sides` (`keep`, `single`, `double`).
  `material_index` is zero-based; -1 edits all, including implicit materials.
  Factors multiply texture values. This does not rewrite image pixels.

Single outputs are `mesh.glb`. Both reduction modes use `error` (maximum
relative geometry error, default 0.05) and `lock_border` (default false).
Reduction works per primitive. Seams, borders, small parts and error limits
can prevent reduction or give equal LODs. UVs follow retained vertices;
there is no texture baking or guarantee against distortion.

## Diagnostics and limits

`meta.source` and ordered `meta.outputs` report bytes, meshes, primitives,
vertices, triangles, materials, textures, zero-area triangles, boundary and
non-manifold edges, missing normals, missing UVs, tiled UV vertices (outside
0–1) and zero-area UV triangles. Counts use primitive-local attributes, not
scene instances. Edge counts use indices, so seams and unindexed triangles
can appear open. UV checks use TEXCOORD_0 only. Tiling can be intentional.

Use GLB 2.0 triangle lists with embedded images and buffers. External files,
Draco, meshopt compression and unknown declared extensions are not supported.

## Apply Tatami maps

`meshwork.texture` requires one GLB and one `basecolor` image. Add up to
one image each for `normal`, `roughness` and `ao`. Use PNG, JPEG or WebP.
The worker embeds the supplied maps as PNGs in `out/mesh.glb`. Do not send
height maps.

```json
{
  "id": 2, "kind": "meshwork.texture",
  "inputs": {
    "mesh": [{"file": "in/model.glb"}],
    "basecolor": [{"file": "in/basecolor.png"}],
    "normal": [{"file": "in/normal.png"}],
    "roughness": [{"file": "in/roughness.png"}],
    "ao": [{"file": "in/ao.png"}]
  },
  "params": {"material_index": 0}
}
```

`material_index` selects one material by its zero-based GLB index. The
default `-1` selects all materials and creates a nonmetallic material for
primitives without one. Each selected primitive must have `TEXCOORD_0`.
The worker does not generate UVs. New maps use those UVs without a texture
transform. Existing optional maps stay in place if you omit their inputs.

- Base color is sRGB with a white factor. The material keeps its alpha mode.
- Use a tangent-space glTF (+Y) normal map. Normal scale resets to 1.
- Use grayscale or the red channel for scalar maps. Roughness replaces the
  metallic-roughness texture: green holds roughness, blue is zero. The
  roughness factor is 1 and the metallic factor is 0.
- Occlusion uses red in a separate texture with strength 1. It need not
  have the same dimensions as roughness.
