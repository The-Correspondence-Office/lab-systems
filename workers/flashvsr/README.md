# FlashVSR+ Turbo

`flashvsr.upscale` accepts one video and returns `upscaled.mp4`. The scale is 2 (default) or 4. The seed defaults to 1. No Lab registration or frontend changes are included.

The [upstream code](https://github.com/OpenImagingLab/FlashVSR_Plus/blob/b515ffc6dba57fdc9ad84c66cadd87d05f27590a/LICENSE) and the [public model card](https://huggingface.co/ruchangyao/FlashVSR_plus) specify Apache-2.0. The image includes the upstream prompt tensor. The downloader needs `uvx`, no account or token. It fetches only Turbo and TCDecoder (7.02 GB total). Keep space for the image and three temporary videos, including a lossless padded input.

## Setup and offline test

From the repo root on Linux x86-64 with NVIDIA CDI and a CUDA 12.4 compatible driver:

```sh
d="$HOME/models/flashvsr"
work="$HOME/flashvsr-work"
workers/flashvsr/download.sh "$d"
podman build -t lab-worker-flashvsr -f workers/flashvsr/Containerfile workers
podman run --rm --network none lab-worker-flashvsr manifest
mkdir -p "$work/1/in"
cp clip.mp4 "$work/1/in/clip.mp4"
podman run --rm --network none --device nvidia.com/gpu=all \
  -v "$d:/models:ro" -v "$work:/lab/work" lab-worker-flashvsr
```

Use `podman exec` from another terminal with the running container ID. These requests use the SDK loopback server, not the Lab frontend API:

```sh
podman exec -i CONTAINER_ID python - <<'PY'
from urllib.request import urlopen
import json, time
base = 'http://127.0.0.1:8000'
print(urlopen(base + '/availability').read())
job = {"id":1,"kind":"flashvsr.upscale","params":{"scale":2,"seed":1},
       "inputs":{"video":[{"file":"in/clip.mp4"}]}}
print(urlopen(base + '/jobs', json.dumps(job).encode()).read())
while True:
    status = json.load(urlopen(base + '/jobs/1'))
    print(status, flush=True)
    if status['state'] != 'running': break
    time.sleep(5)
PY
ffprobe -hide_banner "$HOME/flashvsr-work/1/out/upscaled.mp4"
```

Start with a 5-second 640 x 360 motion clip with sound. Expect 1280 x 720, the same frame rate and audio in sync. Check edges and motion. Then try 1920 x 1080 at 2x and record peak VRAM with `nvidia-smi`. The 24 GB target uses upstream Triton attention, serial TinyDecoder, automatic cache offload and incremental decoding every four latents. The first run compiles kernels.

## Limits

- Maximum output 3840 x 2160 or portrait. The worker pads to multiples of 128 before inference and removes padding after it. No tiling or smaller fallback on GPU memory errors.
- Use square-pixel SDR clips up to 120 fps. Variable frame rates become constant at the average rate. Output is 8-bit H.264. AAC tracks are copied; if any track uses another codec, all audio is encoded as AAC. No subtitle or chapter support is intended.
- CPU tests use FFmpeg and FFprobe with an inference stand-in: `cd workers/flashvsr && PYTHONPATH=../sdk python -m unittest`.

Trim clips to 30 seconds or less before upscaling.
