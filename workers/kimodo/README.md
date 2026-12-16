# Kimodo text to motion

`kimodo.motion` (form `kimodo`, output `scene`) takes one English prompt and no input files.
Download `scene.zip` for four files at the ZIP root:

- `motion.bvh`: 77-joint SOMA skeleton, standard T-pose, Y up, centimetres. Hips carries translation. Local rotation channels use ZXY order.
- `skeleton.mp4`: H.264 at 640 x 640, 30 fps. `preview.jpg` shows the first frame.
- `scene.json`: `fps`, `frame_count`, `joints`, `parents` (root = -1) and `units`, as in 4DAnyone capture. The skeleton differs from its 22-joint rig. Retarget before using another rig.

## Install and blockers

The [Kimodo code](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/LICENSE) is Apache-2.0.
[Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2/blob/main/LICENSE) uses the NVIDIA Open Model License, which permits commercial use.
Lab uses [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and the [Qian2501 projection](https://huggingface.co/Qian2501/kimodo-qwen3-projection), both marked Apache-2.0. This experimental replacement maps mean-pooled prompt features into the conditioning space of the original encoder. It does not require a Llama checkpoint.

From the repository root on Linux x86-64 with `uv`, Podman and NVIDIA CDI:

```sh
d=/absolute/path/to/kimodo
workers/kimodo/download.sh "$d"
deploy/build-worker.sh speech  # if the base image is absent
deploy/build-worker.sh kimodo
mkdir -p "$PWD/work"
podman run --rm --name kimodo --device nvidia.com/gpu=0 --network=none \
  -v "$d:/models:ro" -v "$PWD/work:/lab/work" localhost/lab-worker-kimodo:latest
```

Building the image and fetching public weights need internet. Inference runs offline. The model directory must be trusted: Kimodo loads the local Hydra config. Target: one 24 GB RTX 4090, one sample, BF16 text encoder. The worker releases Qwen before loading the motion model.

## Test request

From another terminal, use the container's loopback interface:

```sh
podman exec kimodo curl -s localhost:8000/availability
podman exec kimodo curl -s localhost:8000/jobs -H 'Content-Type: application/json' -d '{
  "id":1,"kind":"kimodo.motion","inputs":{},
  "params":{"prompt":"A person walks forward and stops.","duration":3,
            "seed":42,"steps":100,"path":"[[0,0,0],[89,0,2]]"}}'
podman exec kimodo curl -s localhost:8000/jobs/1
# When done:
unzip -l work/1/out/scene.zip
```

## Controls

`prompt` is required (1–300 characters). `duration` is 1–10 seconds (default 5), rounded to the nearest frame. `steps` is 10–200 (default 100). `seed` is 0–2147483647 (default 42).

`path` and `poses` are optional **JSON strings**. Omit them for text alone. Use increasing, zero-based frame numbers. Coordinates are metres, from -50 to 50. These are generation constraints, not exact playback commands.

- `path`: `[frame,x,z]` rows control the smoothed root on the ground. Give sparse waypoints or one per frame.
- `poses`: up to 32 `[frame,[x,y,z],rotations]` rows. Each pose also sets the root, so omit path points at those frames. Supply 30 local axis-angle vectors in radians (each component within ±6.284), not BVH Euler angles. Use [SOMASkeleton30 order](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/kimodo/skeleton/definitions.py#L206-L237), not the 77 output joints. For a T-pose at frame 0, set `params['poses'] = json.dumps([[0, [0, 1, 0], [[0, 0, 0]] * 30]])` in Python.

No prompt timeline, uploaded poses, end-effector constraints or mesh output.

CPU tests need Python, NumPy, SciPy, Pillow and FFmpeg with libx264:

```sh
cd workers/kimodo
PYTHONPATH=../sdk python3 -m unittest -v
```
