# MMAudio

- `mmaudio.foley` (MMAudio · Foley): Describe a sound and supply one `video`. The worker uses the opening frames, ignores existing audio and shortens the output if the clip ends early. Use at least one second of video.
- `mmaudio.sound` (MMAudio · Sound): Describe a sound. Do not supply a video.

Both use form `mmaudio` and return `out/sound.wav` (44.1 kHz, mono, 16-bit PCM), not a video. `prompt` is required (1–500 characters). `duration` is 1–10 whole seconds (default 8). `seed` is 0–2147483647 or -1 for random (default). The worker reports the seed in `meta.seed`.

## Setup

From the repository root, with `localhost/lab-worker-speech:latest` built locally:

```sh
podman build -f workers/mmaudio/Containerfile -t localhost/lab-worker-mmaudio:latest workers
workers/mmaudio/download.sh "$PWD/models/mmaudio"
```

The download needs `uvx` and network access. It gets MMAudio large 44k v2, its VAE, Synchformer, CLIP and BigVGAN. Mount the destination at `/models:ro` and the job directory tree at `/lab/work:rw`. Give the container a CUDA GPU. The image reads local weights on the first job. It needs no network or shared Hub cache.

## Worker API

For job 1, put the input at `/lab/work/1/in/clip.mp4`. POST one of these JSON bodies to `/jobs` on the worker (default `127.0.0.1:8000`). Run one job at a time. Check `GET /jobs/1` or `GET /jobs/2` for the result.

```json
{"id":1,"kind":"mmaudio.foley","params":{"prompt":"Boots crunch on gravel","duration":5,"seed":42},"inputs":{"video":[{"file":"in/clip.mp4"}]}}
```

```json
{"id":2,"kind":"mmaudio.sound","params":{"prompt":"Rain on a tin roof","duration":4,"seed":42},"inputs":{}}
```

CPU tests and manifest (no model downloads):

```sh
cd workers/mmaudio
PYTHONPATH=../sdk python3 -m unittest discover
PYTHONPATH=../sdk python3 foley.py manifest
```
