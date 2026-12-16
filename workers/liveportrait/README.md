# LivePortrait · animate

**Non-commercial research only.** [LivePortrait's license](https://github.com/KwaiVGI/LivePortrait/blob/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/LICENSE)
is MIT with a separate warning about InsightFace. The [official weights](https://huggingface.co/KlingTeam/LivePortrait/tree/82a4fa6735ca58432b6ce39301b4b9ee066dea47)
are public and tagged MIT, but the [InsightFace restriction](https://github.com/deepinsight/insightface/tree/master/python-package#license)
applies to both buffalo_l files: `det_10g.onnx` (face detection) and
`2d106det.onnx` (landmarks). Replace both before commercial use.

## Install

From the repo root, with the speech base image available:

```sh
workers/liveportrait/download.sh /path/to/liveportrait
deploy/build-worker.sh liveportrait
```

The downloader needs curl and about 659 MB. Use a dedicated directory.
Mount it read-only at `/models` and give the worker a CUDA GPU. The image
contains the official human inference code. Jobs need no internet access.
The worker checks all eight files before starting inference. The upstream
pipeline keeps the clip in memory. Peak RAM and VRAM are not measured.

## POST /api/jobs

```json
{
  "kind": "liveportrait.animate",
  "inputs": {"source": [{"item": 12}], "driving": [{"item": 34}]},
  "params": {"animation_region": "all", "driving_multiplier": 1.0}
}
```

Use a PNG, JPEG or WebP portrait (32 MiB max) and an MP4, MOV, MKV or WebM
clip (128 MiB max). Use one clear face in each. Start with a neutral pose.
Inputs are scaled down to fit 1024 × 1024. Motion is sampled at 25 fps
(2–250 frames, up to 10 seconds). `animation_region` selects `all` (default),
`pose`, `exp`, `eyes` or `lip`. `driving_multiplier` sets strength from 0 to 2
(default 1). The result is one silent H.264 MP4, `animation.mp4`. This transfers
facial motion, not full-body motion or lip sync from audio. The worker deletes
the temporary motion template and comparison video.

## Tests

```sh
cd workers/liveportrait
PYTHONPATH=../sdk python3 -m unittest -v
```

The media test uses FFmpeg, FFprobe, synthetic frames and a stand-in for
inference. It does not need model files or a GPU.
