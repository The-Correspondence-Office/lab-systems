# Rigging

Lab builds the CPU version by default. Use `UNIRIG=1 deploy/build-worker.sh rigging` for the GPU version. Add GPU access and mount the weights at `/models:ro` when you enable UniRig.

Build from `workers/` on Linux x86-64. Run the download once with `curl` and `sha256sum`.

```sh
./rigging/download.sh "$PWD/models/rigging"
podman build -t lab-rigging -f rigging/Containerfile .
podman run --rm --network=none lab-rigging manifest
```

Mount that directory read-only at `/models` and mount the SDK job directory at `/lab/work`.
Use one NVIDIA GPU. The default command is `serve`. No token, model cache, display or
runtime install is needed. The image does not contain checkpoints.

- `rigging.humanoid`: approximate 22-joint rig for a front-facing upright human with separated arms and legs. No learned weights. Inspect the result before using it for production.
- `rigging.kimodo`: same inputs as retarget, with a `kimodo.motion` scene. Combines the neck links. Fingers and facial joints are not mapped.
- `unirig.rig`: one static GLB 2.0 `mesh` with embedded buffers and textures. `seed`
  defaults to 12345. Two separate prediction processes use a proxy of up to 50,000
  faces. UniRig transfers the skeleton and four weights per vertex to the original
  mesh through Blender. `rig.glb` is the reusable mesh, not the proxy or a preview.
  Blender may change materials. Inspect `meta.joint_names` before mapping motion.
- `rigging.retarget`: one skinned `mesh` and one `motion` scene from `gvhmr.capture`.
  Reads `motion.bvh` directly from the ZIP. Writes `animated.glb` with a new GVHMR
  animation. It keeps existing mesh buffers, textures, skin and inverse bind matrices.
  No model or GPU is needed for this job. The source clip is not an input.

Use a Y-up humanoid in a matching rest pose with one skin and TRS nodes. Names from
`fdanyone/capture.py` and `mixamorig:` names match automatically. Articulation-XL often
produces generic names. Inspect the hierarchy in Blender and supply a JSON **string**
that maps BVH labels to the actual joint names, for example:

```json
{"joint_map":"{\"Hips\":\"bone_0\",\"Spine\":\"bone_4\"}","travel_scale":1}
```

Map Hips and at least one other joint. Only mapped joints receive rotation tracks.
Check `meta.mapped` for coverage. The worker converts local ZXY angles to bind-frame
quaternions, keeps source timing and uses hip travel from frame zero in metres.
Set `travel_scale` to 0 for motion in place. This does not infer anatomy, change
rest pose, solve foot contact or correct a different forward axis.

## Selection and resource limits

[UniRig](https://github.com/VAST-AI-Research/UniRig) and its public
[checkpoints](https://huggingface.co/VAST-AI/UniRig) list MIT. Keep third-party
terms with the image: the Michelangelo files have GPL-3.0-or-later headers and
Blender is GPL. The image creates an OPT architecture config locally, without
Meta OPT weights. Only the two Articulation-XL checkpoints are downloaded
(5.82 GB total). Allow extra SSD space for the CUDA image and job intermediates.
Upstream lists 8 GB minimum for generation. Peak VRAM on a 24 GB RTX 4090 is not
measured. Linux wheels exist for CPython 3.11, torch 2.6/cu124, FlashAttention,
PyG extensions, spconv and bpy. Open3D replaces display-dependent voxel rendering.

[Puppeteer](https://github.com/Seed3D/Puppeteer) and its public
[weights](https://huggingface.co/Seed3D/Puppeteer) list Apache-2.0. A diverse-pose
skeleton plus depth-1 skin pair is about 6.1 GB. Its install uses Python 3.10,
torch 2.1.1/cu118, FlashAttention, PyTorch3D and xformers. No peak VRAM result
was verified. UniRig provides a direct transfer back to the input GLB and avoids
that older stack. Neither option needs the training dataset for rigging.

## Tests

From `workers/`, run `python -m unittest discover -s rigging` with NumPy and SciPy.
For the offline integration test, mount a static textured asset at `/sample.glb`:

```sh
podman run --rm --network=none --device nvidia.com/gpu=all \
  -v "$PWD/models/rigging:/models:ro" -v "$PWD/sample.glb:/sample.glb:ro" \
  -e RIG_TEST_GLB=/sample.glb --entrypoint python lab-rigging \
  -m unittest test_rigging.TestRigging.test_gpu
```

Start from a cutout without a floor or background. Keep both hands clear of the hips. The approximate rig separates welded sleeve triangles; inspect the seams. If the person faces away, set `yaw` to 180. For the optional motion test, set `RIG_PILOT` to the source GLB and `RIG_CAPTURE` to a 121-frame GVHMR ZIP.
