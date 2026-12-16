# Wan Animate movement transfer

`wananimate.animate` takes one `image` (character) and one `video` (performance).
Use a single centered person with a visible face and similar framing in both.
Use MP4/MOV or WebM/MKV at a constant 8–60 fps, up to 1080p and 2 seconds.
The output is a silent 16 fps H.264 MP4. The worker pads the image to 384×640,
512×512 or 640×384. Optional settings: `prompt`, `steps` (1–30, default 20)
and `seed` (default 42). This is animation, not background replacement.

## Install

From the repository root, with `uv` and the Lab speech image installed:

```sh
d=/absolute/path/to/wananimate
workers/wananimate/download.sh "$d"
deploy/build-worker.sh wananimate
```

Mount `$d` read-only at `/models`. Build and download need network access.
Jobs use local files only. The SDK entry point accepts `manifest` and `serve`.
This directory does not register the worker in the Lab deployment.

Both public Wan repositories specify Apache-2.0. The pinned downloads total
84.81 GB (79 GiB), excluding the image and caches:

- [Wan2.2-Animate-14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B-Diffusers): 82.26 GB, including UMT5, CLIP, tokenizer, scheduler and VAE.
- [ViTPose-H WholeBody](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/main/process_checkpoint/pose2d/vitpose_h_wholebody.onnx): 2.55 GB. The ONNX graph needs all external tensors. Wan's [pose code](https://github.com/Wan-Video/Wan2.2/tree/main/wan/modules/animate/preprocess) uses the full frame without the AGPL-3.0 YOLOv10 detector. It runs on CPU before generation. The worker retargets the skeleton and crops faces without Flux or SAM.

The BF16 transformer alone exceeds 24 GB. The worker transfers two blocks at
a time, releases T5 after prompt encoding and tiles the FP32 VAE. This trades
speed for memory. Peak GPU and host memory on the test host are not yet measured.

## Tests

```sh
PYTHONPATH=workers/sdk python3 -m unittest discover -s workers/wananimate -v
```

For real inference without network access, put `character.png` and `motion.mp4`
in `$fixtures`. The test uses two steps to check execution, not visual quality.

```sh
podman run --rm --network=none --device nvidia.com/gpu=all \
  -v "$d:/models:ro" -v "$fixtures:/inputs:ro" -e WAN_TEST_INPUTS=/inputs \
  -v "$PWD/workers/wananimate/test_worker.py:/worker/test_worker.py:ro" \
  --entrypoint python localhost/lab-worker-wananimate:latest \
  -m unittest -v test_worker.TestWorker.test_offline_cuda
```
