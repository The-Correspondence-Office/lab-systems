# RIFE · interpolate

`rife.interpolate` makes an H.264 MP4 from one video. `factor` is 2 (default) or 4.
By default it multiplies the frame rate and keeps the duration. Set `slow_motion`
to `true` to keep the frame rate and multiply the duration instead. For example,
4× turns 5 seconds at 24 fps into 20 seconds at 24 fps. The last frame holds for
one source frame interval. The first audio track is aligned to the video, slowed
without changing pitch if needed, trimmed or padded to fit, and encoded as AAC.
Silent input stays silent.

`POST /api/jobs`:

```json
{"kind":"rife.interpolate","params":{"factor":4,"slow_motion":true},"inputs":{"video":[{"item":12}]}}
```

Use MP4/MOV or Matroska/WebM with a constant rate of 1–60 fps, at least two
frames, even dimensions, and no rotation tag. Limits: 256 MiB, 60 seconds,
1920 pixels per side and 2,073,600 pixels per frame. Output is limited to
3,600 frames and 3 billion pixels total. Trim the source or use 2× if needed.
The worker processes one frame pair at a time on CUDA or CPU.

## Install

From the repository root, with the speech image already built:

```sh
d=/path/to/rife
workers/rife/download.sh "$d"
deploy/build-worker.sh rife
```

Mount `$d` read-only at `/models`. The download needs curl and Python 3.
The image build installs the network from the author's pinned
[RIFE 4.26 archive](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e)
and the warp operation from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE/tree/bbfd2ea90910789a860ea3e2b32a240cd577b75e).
Only `flownet.pkl` goes in the model directory. Jobs need no network access.

## Tests

```sh
cd workers/rife
PYTHONPATH=../sdk python3 -m unittest -v
# Include real inference, video timing, silent input and audio pitch checks.
# Requires torch, numpy, av==18.0.0, ffmpeg and the downloaded weights.
code=$(mktemp -d)
./download.sh "$code" --code
PYTHONPATH=../sdk:$code RIFE_TEST_MODELS="$d" OMP_NUM_THREADS=4 python3 -m unittest -v
```
